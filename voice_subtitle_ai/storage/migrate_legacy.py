import re
from datetime import datetime
from pathlib import Path
from typing import Optional

from ..core.config import OUTPUT_DIR
from ..core.logger import app_logger
from ..postprocess.glossary import split_speaker_prefix
from .repository import SubtitleRepository


def _parse_srt_ts(ts_text: str) -> Optional[float]:
    m = re.match(r"^(\d+):(\d{2}):(\d{2})[,.](\d{1,3})$", ts_text.strip())
    if not m:
        return None
    h, mn, s, ms_str = m.groups()
    return int(h) * 3600 + int(mn) * 60 + int(s) + (int(ms_str.ljust(3, "0")) / 1000.0)


def parse_srt_to_segments(srt_text: str) -> list[tuple[float, float, str]]:
    clean = srt_text.lstrip("\ufeff").strip()
    if not clean:
        return []
    segments: list[tuple[float, float, str]] = []
    for block in re.split(r"\r?\n\s*\r?\n", clean):
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if not lines:
            continue
        ts_idx = next((i for i, ln in enumerate(lines[:2]) if "-->" in ln), None)
        if ts_idx is None:
            continue
        m = re.match(r"^(\d+:\d{2}:\d{2}[,.]\d{1,3})\s*-->\s*(\d+:\d{2}:\d{2}[,.]\d{1,3})", lines[ts_idx])
        if not m:
            continue
        s_t = _parse_srt_ts(m.group(1))
        e_t = _parse_srt_ts(m.group(2))
        if s_t is None or e_t is None:
            continue
        body = " ".join(lines[ts_idx + 1 :]).strip()
        if body:
            segments.append((s_t, max(s_t + 0.2, e_t), body))
    return segments


def parse_txt_to_segments(txt_text: str) -> list[tuple[float, float, str]]:
    clean = txt_text.lstrip("\ufeff")
    timed: list[tuple[float, str]] = []
    plain: list[str] = []
    for raw_ln in clean.splitlines():
        line = raw_ln.strip()
        if not line:
            continue
        m = re.match(r"^\[(\d+):(\d{2}):(\d{2})\]\s*(.+)$", line)
        if m:
            h, mn, s, body = m.groups()
            s_t = float(int(h) * 3600 + int(mn) * 60 + int(s))
            if body.strip():
                timed.append((s_t, body.strip()))
        else:
            plain.append(line)

    if timed:
        out: list[tuple[float, float, str]] = []
        for idx, (s_t, body) in enumerate(timed):
            e_t = timed[idx + 1][0] if (idx + 1 < len(timed) and timed[idx + 1][0] > s_t) else (s_t + 2.0)
            out.append((s_t, e_t, body))
        return out
    return [(0.0, 2.0, line) for line in plain]


def detect_has_speakers(segments: list[tuple[float, float, str]]) -> bool:
    return any(re.match(r"^\[[^\]]+\]\s+\S", t) for _, _, t in segments)


def migrate_legacy_outputs(repo: SubtitleRepository, output_dir: Path = OUTPUT_DIR) -> int:
    """output 폴더의 기존 .srt/.txt(_raw 포함) 자막을 중복 없이 SQLite DB로 마이그레이션한다."""
    if not output_dir.exists():
        return 0

    stems_map: dict[str, dict[str, Path]] = {}
    for p in sorted(output_dir.iterdir()):
        if not p.is_file() or p.name.startswith("."):
            continue
        ext = p.suffix.lower()
        if ext not in (".txt", ".srt"):
            continue
        stem = p.stem
        is_raw = stem.endswith("_raw")
        base_stem = stem[:-4] if is_raw else stem
        if not base_stem:
            continue
        entry = stems_map.setdefault(base_stem, {})
        key = ("raw_" if is_raw else "final_") + ext[1:]
        entry[key] = p

    imported = 0
    for base_stem, files in sorted(stems_map.items()):
        # _raw만 있고 본 파일이 없으면 _raw를 본 파일로 간주
        final_srt = files.get("final_srt")
        final_txt = files.get("final_txt")
        raw_srt = files.get("raw_srt")
        raw_txt = files.get("raw_txt")

        main_path = final_srt or final_txt or raw_srt or raw_txt
        if main_path is None:
            continue

        source_key = f"legacy:{base_stem}"
        if repo.find_recording_by_source_filename(source_key) is not None:
            continue

        try:
            if final_srt:
                final_segs = parse_srt_to_segments(final_srt.read_text(encoding="utf-8", errors="replace"))
            elif final_txt:
                final_segs = parse_txt_to_segments(final_txt.read_text(encoding="utf-8", errors="replace"))
            elif raw_srt:
                final_segs = parse_srt_to_segments(raw_srt.read_text(encoding="utf-8", errors="replace"))
            else:
                final_segs = parse_txt_to_segments(raw_txt.read_text(encoding="utf-8", errors="replace"))

            if not final_segs:
                continue

            raw_segs: list[tuple[float, float, str]] = []
            if raw_srt:
                raw_segs = parse_srt_to_segments(raw_srt.read_text(encoding="utf-8", errors="replace"))
            elif raw_txt:
                raw_segs = parse_txt_to_segments(raw_txt.read_text(encoding="utf-8", errors="replace"))

            is_multi = detect_has_speakers(final_segs)
            duration_sec = max((e for _, e, _ in final_segs), default=0.0)
            mtime_iso = datetime.fromtimestamp(main_path.stat().st_mtime).astimezone().isoformat(timespec="seconds")

            rec_id = repo.create_recording(
                title=base_stem,
                source_filename=source_key,
                source_path=str(main_path),
                preview_path=None,
                audio_status="missing",
                duration_sec=duration_sec,
                track_count=2 if is_multi else 1,
                model_id="legacy-import",
                created_at=mtime_iso,
            )

            db_segs = []
            raw_matches_len = len(raw_segs) == len(final_segs)
            speakers_seen: set[str] = set()
            for idx, (s_t, e_t, final_text) in enumerate(final_segs, start=1):
                prefix, _ = split_speaker_prefix(final_text, is_multi)
                sp_label = prefix.strip()[1:-1].strip() if prefix.strip().startswith("[") and "]" in prefix else ""
                if sp_label:
                    speakers_seen.add(sp_label)
                raw_text = raw_segs[idx - 1][2] if raw_matches_len else final_text
                db_segs.append(
                    {
                        "seq_index": idx,
                        "track_index": 0,
                        "speaker_label": sp_label,
                        "start_sec": s_t,
                        "end_sec": e_t,
                        "raw_text": raw_text,
                        "edited_text": final_text,
                        "edit_source": "stt" if raw_text == final_text else "legacy",
                        "is_hallucination": 0,
                    }
                )
            if speakers_seen:
                repo.update_recording(rec_id, track_count=len(speakers_seen))
            repo.replace_recording_segments(rec_id, db_segs)
            imported += 1
        except Exception as exc:
            app_logger.warning(f"기존 자막 마이그레이션 건너뜀({base_stem}): {exc}")

    if imported:
        app_logger.info(f"기존 output 자막 {imported}개를 SQLite DB로 마이그레이션했습니다.")
    return imported
