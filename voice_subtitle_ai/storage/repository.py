import json
import re
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from ..core.config import DB_PATH, OUTPUT_DIR, resolve_unique_output_stem, sanitize_output_stem
from ..postprocess.glossary import (
    apply_exact_glossary_rules,
    apply_simple_glossary_postprocess,
    parse_glossary_entries,
    split_speaker_prefix,
)
from .db import init_db


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def format_ts_txt(seconds_val: float) -> str:
    total = max(0, int(round(seconds_val)))
    h = total // 3600
    m = (total % 3600) // 60
    s = total % 60
    return f"{h:02d}:{m:02d}:{s:02d}"


def format_ts_srt(seconds_val: float) -> str:
    total_ms = max(0, int(round(seconds_val * 1000)))
    h = total_ms // 3_600_000
    m = (total_ms % 3_600_000) // 60_000
    s = (total_ms % 60_000) // 1000
    ms = total_ms % 1000
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


class SubtitleRepository:
    """녹음·자막·배치 작업·FTS5 검색을 thread-safe하게 관리하는 저장소."""

    def __init__(self, db_path: Path = DB_PATH):
        self.db_path = Path(db_path)
        self._lock = threading.RLock()
        self.conn = init_db(self.db_path)

    def close(self):
        with self._lock:
            try:
                self.conn.close()
            except Exception:
                pass

    # ---------- Recordings ----------
    def list_recordings(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self.conn.execute(
                """
                SELECT r.*,
                       (SELECT COUNT(*) FROM segments s WHERE s.recording_id = r.id) AS segment_count
                FROM recordings r
                ORDER BY r.created_at DESC, r.id DESC
                """
            ).fetchall()
            out = []
            for row in rows:
                d = dict(row)
                try:
                    d["chapters"] = json.loads(d.get("chapters_json") or "[]")
                except Exception:
                    d["chapters"] = []
                out.append(d)
            return out

    def get_recording(self, recording_id: int) -> Optional[dict[str, Any]]:
        with self._lock:
            row = self.conn.execute("SELECT * FROM recordings WHERE id = ?", (recording_id,)).fetchone()
            if row is None:
                return None
            rec = dict(row)
            try:
                rec["chapters"] = json.loads(rec.get("chapters_json") or "[]")
            except Exception:
                rec["chapters"] = []
            segs = self.conn.execute(
                "SELECT * FROM segments WHERE recording_id = ? ORDER BY seq_index ASC",
                (recording_id,),
            ).fetchall()
            rec["segments"] = [dict(s) for s in segs]
            return rec

    def find_recording_by_source_filename(self, source_filename: str) -> Optional[int]:
        with self._lock:
            row = self.conn.execute(
                "SELECT id FROM recordings WHERE source_filename = ?",
                (source_filename,),
            ).fetchone()
            return int(row["id"]) if row else None

    def create_recording(
        self,
        title: str,
        source_filename: str,
        source_path: Optional[str],
        preview_path: Optional[str],
        audio_status: str,
        duration_sec: float,
        track_count: int,
        model_id: str,
        created_at: Optional[str] = None,
    ) -> int:
        ts = created_at or now_iso()
        with self._lock:
            cur = self.conn.execute(
                """
                INSERT INTO recordings (
                    title, source_filename, source_path, preview_path, audio_status,
                    duration_sec, track_count, model_id, summary_md, chapters_json,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, '', '[]', ?, ?)
                """,
                (
                    title,
                    source_filename,
                    source_path,
                    preview_path,
                    audio_status,
                    float(duration_sec or 0.0),
                    int(track_count or 1),
                    model_id,
                    ts,
                    ts,
                ),
            )
            self.conn.commit()
            return int(cur.lastrowid)

    def update_recording(self, recording_id: int, **fields) -> Optional[dict[str, Any]]:
        allowed = {
            "title",
            "source_path",
            "preview_path",
            "audio_status",
            "duration_sec",
            "track_count",
            "model_id",
            "summary_md",
            "chapters_json",
        }
        updates = {k: v for k, v in fields.items() if k in allowed}
        if "chapters" in fields:
            updates["chapters_json"] = json.dumps(fields["chapters"], ensure_ascii=False)
        if not updates:
            return self.get_recording(recording_id)
        updates["updated_at"] = now_iso()
        cols_sql = ", ".join(f"{k} = ?" for k in updates.keys())
        vals = list(updates.values()) + [recording_id]
        with self._lock:
            self.conn.execute(f"UPDATE recordings SET {cols_sql} WHERE id = ?", vals)
            self.conn.commit()
        return self.get_recording(recording_id)

    def delete_recording(self, recording_id: int) -> bool:
        with self._lock:
            row = self.conn.execute(
                "SELECT title, source_filename, preview_path FROM recordings WHERE id = ?",
                (recording_id,),
            ).fetchone()
            if row is None:
                return False
            title = str(row["title"] or "").strip()
            src_fn = str(row["source_filename"] or "").strip()
            p_path = row["preview_path"]
            self.conn.execute("DELETE FROM recordings WHERE id = ?", (recording_id,))
            self.conn.commit()
        if p_path:
            try:
                Path(p_path).unlink(missing_ok=True)
            except Exception:
                pass
        # output 폴더에 남아 있는 자막 파일(.txt/_raw.txt/.srt/_raw.srt)도 함께 삭제해 재마이그레이션 방지
        stems_to_purge: set[str] = set()
        if title:
            stems_to_purge.add(title)
            stems_to_purge.add(sanitize_output_stem(title))
        if src_fn:
            src_stem = Path(src_fn).stem
            if src_stem:
                stems_to_purge.add(src_stem)
                stems_to_purge.add(sanitize_output_stem(src_stem))
        for st in stems_to_purge:
            if not st:
                continue
            for suffix in (".txt", "_raw.txt", ".srt", "_raw.srt"):
                try:
                    (OUTPUT_DIR / f"{st}{suffix}").unlink(missing_ok=True)
                except Exception:
                    pass
        return True

    # ---------- Segments ----------
    def get_segments(self, recording_id: int) -> list[dict[str, Any]]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT * FROM segments WHERE recording_id = ? ORDER BY seq_index ASC",
                (recording_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def replace_recording_segments(self, recording_id: int, segments: list[dict[str, Any]]):
        with self._lock:
            self.conn.execute("DELETE FROM segments WHERE recording_id = ?", (recording_id,))
            self.conn.executemany(
                """
                INSERT INTO segments (
                    recording_id, seq_index, track_index, speaker_label,
                    start_sec, end_sec, raw_text, edited_text, edit_source, is_hallucination
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        recording_id,
                        int(s["seq_index"]),
                        int(s.get("track_index", 0)),
                        str(s.get("speaker_label", "")),
                        float(s["start_sec"]),
                        float(s["end_sec"]),
                        str(s["raw_text"]),
                        str(s["edited_text"]),
                        str(s.get("edit_source", "stt")),
                        int(s.get("is_hallucination", 0)),
                    )
                    for s in segments
                ],
            )
            self.conn.execute("UPDATE recordings SET updated_at = ? WHERE id = ?", (now_iso(), recording_id))
            self.conn.commit()

    def append_segments_checkpoint(self, recording_id: int, segments: list[dict[str, Any]]):
        """배치 청크 진행 중 세그먼트를 체크포인트 단위로 안전하게 추가/갱신한다."""
        if not segments:
            return
        with self._lock:
            for s in segments:
                self.conn.execute(
                    """
                    INSERT INTO segments (
                        recording_id, seq_index, track_index, speaker_label,
                        start_sec, end_sec, raw_text, edited_text, edit_source, is_hallucination
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(recording_id, seq_index) DO UPDATE SET
                        track_index = excluded.track_index,
                        speaker_label = excluded.speaker_label,
                        start_sec = excluded.start_sec,
                        end_sec = excluded.end_sec,
                        raw_text = excluded.raw_text,
                        edited_text = excluded.edited_text,
                        edit_source = excluded.edit_source,
                        is_hallucination = excluded.is_hallucination
                    """,
                    (
                        recording_id,
                        int(s["seq_index"]),
                        int(s.get("track_index", 0)),
                        str(s.get("speaker_label", "")),
                        float(s["start_sec"]),
                        float(s["end_sec"]),
                        str(s["raw_text"]),
                        str(s["edited_text"]),
                        str(s.get("edit_source", "stt")),
                        int(s.get("is_hallucination", 0)),
                    ),
                )
            self.conn.execute("UPDATE recordings SET updated_at = ? WHERE id = ?", (now_iso(), recording_id))
            self.conn.commit()

    def update_segment_text(
        self,
        segment_id: int,
        edited_text: str,
        edit_source: str = "manual",
    ) -> Optional[dict[str, Any]]:
        with self._lock:
            row = self.conn.execute("SELECT * FROM segments WHERE id = ?", (segment_id,)).fetchone()
            if row is None:
                return None
            old_seg = dict(row)
            self.conn.execute(
                "UPDATE segments SET edited_text = ?, edit_source = ?, is_hallucination = 0 WHERE id = ?",
                (edited_text, edit_source, segment_id),
            )
            self.conn.execute(
                "UPDATE recordings SET updated_at = ? WHERE id = ?",
                (now_iso(), old_seg["recording_id"]),
            )
            self.conn.commit()
            updated = self.conn.execute("SELECT * FROM segments WHERE id = ?", (segment_id,)).fetchone()
            res = dict(updated)
            res["previous_text"] = old_seg["edited_text"]
            return res

    def delete_segment(self, segment_id: int) -> bool:
        with self._lock:
            row = self.conn.execute("SELECT recording_id FROM segments WHERE id = ?", (segment_id,)).fetchone()
            if row is None:
                return False
            self.conn.execute("DELETE FROM segments WHERE id = ?", (segment_id,))
            self.conn.execute("UPDATE recordings SET updated_at = ? WHERE id = ?", (now_iso(), row["recording_id"]))
            self.conn.commit()
            return True

    def apply_bulk_segments_map(
        self,
        recording_id: int,
        seq_to_text: dict[int, str],
        edit_source: str = "external_ai",
    ) -> int:
        if not seq_to_text:
            return 0
        with self._lock:
            rows = self.conn.execute(
                "SELECT id, seq_index, speaker_label, edited_text FROM segments WHERE recording_id = ?",
                (recording_id,),
            ).fetchall()
            changed = 0
            for r in rows:
                seq_idx = int(r["seq_index"])
                if seq_idx not in seq_to_text:
                    continue
                new_body = str(seq_to_text[seq_idx]).strip()
                if not new_body:
                    continue
                speaker = str(r["speaker_label"] or "").strip()
                # speaker_label이 별도 칼럼에 있으면 edited_text에 중복 접두어를 넣지 않는다(이미 접두어 형태면 보존)
                if speaker and not new_body.startswith(f"[{speaker}]") and str(r["edited_text"]).startswith(f"[{speaker}] "):
                    new_val = f"[{speaker}] {new_body}"
                else:
                    new_val = new_body
                if new_val != r["edited_text"]:
                    self.conn.execute(
                        "UPDATE segments SET edited_text = ?, edit_source = ? WHERE id = ?",
                        (new_val, edit_source, int(r["id"])),
                    )
                    changed += 1
            self.conn.execute("UPDATE recordings SET updated_at = ? WHERE id = ?", (now_iso(), recording_id))
            self.conn.commit()
            return changed

    def count_word_occurrences(self, recording_id: int, word: str) -> int:
        w = str(word or "").strip()
        if not w:
            return 0
        with self._lock:
            row = self.conn.execute(
                "SELECT COUNT(*) AS cnt FROM segments WHERE recording_id = ? AND edited_text LIKE '%' || ? || '%'",
                (recording_id, w),
            ).fetchone()
            return int(row["cnt"] if row else 0)

    def apply_bulk_replacement(
        self,
        recording_id: int,
        wrong: str,
        right: str,
        edit_source: str = "glossary",
    ) -> int:
        w = str(wrong or "").strip()
        r_txt = str(right or "").strip()
        if not w or not r_txt or w == r_txt:
            return 0
        with self._lock:
            rows = self.conn.execute(
                "SELECT id, speaker_label, edited_text FROM segments WHERE recording_id = ? AND edited_text LIKE '%' || ? || '%'",
                (recording_id, w),
            ).fetchall()
            changed = 0
            for row in rows:
                orig = str(row["edited_text"])
                prefix, body = split_speaker_prefix(orig, bool(row["speaker_label"]))
                replaced = apply_exact_glossary_rules(body, [(w, r_txt)])
                new_full = f"{prefix}{replaced}"
                if new_full != orig:
                    self.conn.execute(
                        "UPDATE segments SET edited_text = ?, edit_source = ? WHERE id = ?",
                        (new_full, edit_source, int(row["id"])),
                    )
                    changed += 1
            if changed:
                self.conn.execute("UPDATE recordings SET updated_at = ? WHERE id = ?", (now_iso(), recording_id))
                self.conn.commit()
            return changed

    def merge_recording_sentences(self, recording_id: int) -> tuple[int, int]:
        """기존 녹음의 자막 세그먼트를 문장 단위로 재병합한다 (타임라인 시작 시점 유지)."""
        from ..stt.client import merge_segments_by_sentence

        segs = self.get_segments(recording_id)
        before_count = len(segs)
        if before_count <= 1:
            return before_count, before_count
        merged = merge_segments_by_sentence(segs)
        after_count = len(merged)
        if after_count < before_count:
            self.replace_recording_segments(recording_id, merged)
        return before_count, after_count

    def apply_glossary_rules_to_recording(self, recording_id: int, glossary_path: str) -> int:
        with self._lock:
            rows = self.conn.execute(
                "SELECT id, start_sec, end_sec, speaker_label, edited_text, is_hallucination "
                "FROM segments WHERE recording_id = ? ORDER BY seq_index ASC",
                (recording_id,),
            ).fetchall()
            if not rows:
                return 0

            has_speakers = any(bool(r["speaker_label"]) for r in rows)
            non_hallu = [r for r in rows if not int(r["is_hallucination"] or 0)]
            if not non_hallu:
                return 0

            tuples_in = [
                (float(r["start_sec"]), float(r["end_sec"]), str(r["edited_text"]))
                for r in non_hallu
            ]
            rec_meta = self.conn.execute(
                "SELECT title, source_filename FROM recordings WHERE id = ?",
                (recording_id,),
            ).fetchone()
            src_title = ""
            if rec_meta is not None:
                src_title = str(rec_meta["title"] or rec_meta["source_filename"] or "")
            tuples_out, _ = apply_simple_glossary_postprocess(
                tuples_in,
                glossary_path,
                is_multi_track=has_speakers,
                enable_phonetic=True,
                source_filename=src_title,
            )

            changed = 0
            for idx, row in enumerate(non_hallu):
                orig = str(row["edited_text"])
                new_full = str(tuples_out[idx][2])
                if new_full != orig:
                    self.conn.execute(
                        "UPDATE segments SET edited_text = ?, edit_source = 'glossary' WHERE id = ?",
                        (new_full, int(row["id"])),
                    )
                    changed += 1
            if changed:
                self.conn.execute("UPDATE recordings SET updated_at = ? WHERE id = ?", (now_iso(), recording_id))
                self.conn.commit()
            return changed

    # ---------- FTS5 Search ----------
    def search_segments(self, query: str, limit: int = 100) -> list[dict[str, Any]]:
        q = str(query or "").strip()
        if not q:
            return []
        with self._lock:
            if len(q) >= 3:
                escaped = '"' + q.replace('"', '""') + '"'
                sql = """
                    SELECT s.id, s.recording_id, r.title AS recording_title, r.audio_status,
                           s.seq_index, s.speaker_label, s.start_sec, s.end_sec,
                           s.edited_text,
                           snippet(segments_fts, 0, '<mark>', '</mark>', '...', 24) AS snippet_html
                    FROM segments_fts f
                    JOIN segments s ON s.id = f.rowid
                    JOIN recordings r ON r.id = s.recording_id
                    WHERE segments_fts MATCH ?
                    ORDER BY r.created_at DESC, s.start_sec ASC
                    LIMIT ?
                """
                rows = self.conn.execute(sql, (escaped, limit)).fetchall()
                return [dict(r) for r in rows]

            sql = """
                SELECT s.id, s.recording_id, r.title AS recording_title, r.audio_status,
                       s.seq_index, s.speaker_label, s.start_sec, s.end_sec,
                       s.edited_text
                FROM segments s
                JOIN recordings r ON r.id = s.recording_id
                WHERE s.edited_text LIKE '%' || ? || '%'
                ORDER BY r.created_at DESC, s.start_sec ASC
                LIMIT ?
            """
            rows = self.conn.execute(sql, (q, limit)).fetchall()
            out = []
            esc_q = re.escape(q)
            for r in rows:
                d = dict(r)
                txt = str(d["edited_text"])
                safe = txt.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
                d["snippet_html"] = re.sub(esc_q, lambda m: f"<mark>{m.group(0)}</mark>", safe, flags=re.IGNORECASE)
                out.append(d)
            return out

    # ---------- Export ----------
    def format_recording_export(self, recording_id: int, fmt: str = "srt", use_raw: bool = False) -> str:
        segs = self.get_segments(recording_id)
        if not segs:
            return "(인식된 음성이 없습니다)" if fmt == "txt" else ""
        lines: list[str] = []
        srt_blocks: list[str] = []
        col = "raw_text" if use_raw else "edited_text"
        for idx, s in enumerate(segs, start=1):
            text = str(s[col] or "").strip()
            speaker = str(s.get("speaker_label") or "").strip()
            if speaker and not text.startswith(f"[{speaker}] "):
                display_text = f"[{speaker}] {text}"
            else:
                display_text = text
            s_t = float(s["start_sec"])
            e_t = max(s_t + 0.2, float(s["end_sec"]))
            lines.append(f"[{format_ts_txt(s_t)}] {display_text}")
            srt_blocks.append(f"{idx}\n{format_ts_srt(s_t)} --> {format_ts_srt(e_t)}\n{display_text}\n")
        return "\n".join(lines) if fmt == "txt" else "\n".join(srt_blocks)

    def save_recording_to_output(self, recording_id: int, keep_raw: bool = True) -> dict[str, str]:
        rec = self.get_recording(recording_id)
        if not rec:
            raise KeyError("녹음을 찾을 수 없습니다.")
        stem = resolve_unique_output_stem(rec["title"], include_srt=True, include_raw=keep_raw)
        txt_path = OUTPUT_DIR / f"{stem}.txt"
        srt_path = OUTPUT_DIR / f"{stem}.srt"
        txt_path.write_text(self.format_recording_export(recording_id, "txt", use_raw=False), encoding="utf-8")
        srt_path.write_text(self.format_recording_export(recording_id, "srt", use_raw=False), encoding="utf-8")
        res = {"txtPath": str(txt_path), "srtPath": str(srt_path), "stem": stem}
        if keep_raw:
            r_txt = OUTPUT_DIR / f"{stem}_raw.txt"
            r_srt = OUTPUT_DIR / f"{stem}_raw.srt"
            r_txt.write_text(self.format_recording_export(recording_id, "txt", use_raw=True), encoding="utf-8")
            r_srt.write_text(self.format_recording_export(recording_id, "srt", use_raw=True), encoding="utf-8")
            res["rawTxtPath"] = str(r_txt)
            res["rawSrtPath"] = str(r_srt)
        return res

    # ---------- Jobs ----------
    def create_job(
        self,
        source_path: str,
        output_name: str = "",
        language: str = "ko",
        transcript_mode: str = "clean",
    ) -> dict[str, Any]:
        ts = now_iso()
        with self._lock:
            cur = self.conn.execute(
                """
                INSERT INTO jobs (
                    source_path, output_name, language, transcript_mode,
                    status, total_chunks, completed_chunks, stage_message, error_message,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, 'queued', 0, 0, '대기 중...', '', ?, ?)
                """,
                (source_path, output_name, language, transcript_mode, ts, ts),
            )
            self.conn.commit()
            return self.get_job(int(cur.lastrowid))

    def get_job(self, job_id: int) -> Optional[dict[str, Any]]:
        with self._lock:
            row = self.conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
            return dict(row) if row else None

    def list_jobs(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT * FROM jobs ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def update_job(self, job_id: int, **fields) -> Optional[dict[str, Any]]:
        allowed = {
            "recording_id",
            "status",
            "total_chunks",
            "completed_chunks",
            "stage_message",
            "error_message",
        }
        updates = {k: v for k, v in fields.items() if k in allowed}
        if not updates:
            return self.get_job(job_id)
        updates["updated_at"] = now_iso()
        cols = ", ".join(f"{k} = ?" for k in updates.keys())
        vals = list(updates.values()) + [job_id]
        with self._lock:
            self.conn.execute(f"UPDATE jobs SET {cols} WHERE id = ?", vals)
            self.conn.commit()
            return self.get_job(job_id)

    def delete_job(self, job_id: int) -> bool:
        with self._lock:
            row = self.conn.execute("SELECT status FROM jobs WHERE id = ?", (job_id,)).fetchone()
            if row is None:
                return True
            if str(row["status"]).lower() in ("queued", "running"):
                return False
            self.conn.execute("DELETE FROM jobs WHERE id = ?", (job_id,))
            self.conn.commit()
            return True

    def get_next_queued_job(self) -> Optional[dict[str, Any]]:
        with self._lock:
            row = self.conn.execute(
                "SELECT * FROM jobs WHERE status = 'queued' ORDER BY id ASC LIMIT 1"
            ).fetchone()
            return dict(row) if row else None

    def has_active_job_for_path(self, source_path: str) -> bool:
        with self._lock:
            row = self.conn.execute(
                "SELECT id FROM jobs WHERE source_path = ? AND status IN ('queued', 'running', 'completed') LIMIT 1",
                (source_path,),
            ).fetchone()
            return row is not None

    def reset_interrupted_jobs(self):
        """비정상 종료 시 running 상태로 남은 작업을 재시도 가능 상태(failed)로 정리한다."""
        with self._lock:
            self.conn.execute(
                "UPDATE jobs SET status = 'failed', stage_message = '이전 실행 중 중단됨 (재시도 가능)', "
                "error_message = '프로그램 종료로 작업이 중단되었습니다.', updated_at = ? "
                "WHERE status = 'running'",
                (now_iso(),),
            )
            self.conn.commit()
