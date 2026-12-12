import argparse
import asyncio
import ctypes
import json
import os
import shutil
import socket
import sys
import threading
import time
import webbrowser
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("PYTHONUTF8", "1")

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, Response, UploadFile
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from voice_subtitle_ai.core.config import (
    MODEL_CATALOG,
    BASE_DIR,
    DATA_DIR,
    DB_PATH,
    DEFAULT_GLOSSARY_PATH,
    DEFAULT_POST_PROCESS_PROMPT,
    DEFAULT_PROMPT_PATH,
    DEFAULT_TITLE_PROMPT,
    DEFAULT_TITLE_PROMPT_PATH,
    OUTPUT_DIR,
    SETTINGS_PATH,
    SUPPORTED_EXTENSIONS,
    load_settings,
    read_text_file_safe,
    resolve_config_file_path,
    save_settings,
)
from voice_subtitle_ai.core.logger import app_logger
from voice_subtitle_ai.eval.datasets_loader import DATASET_SPECS, EVAL_CUSTOM_DIR, load_eval_state
from voice_subtitle_ai.eval.runner import AutoEvalRunner, LATEST_REPORT_JSON
from voice_subtitle_ai.postprocess.diff import compute_recording_diff, extract_word_pair_candidate
from voice_subtitle_ai.postprocess.external_ai import (
    build_export_chunks,
    build_retry_prompt,
    validate_and_parse_response,
)
from voice_subtitle_ai.postprocess.glossary import append_glossary_rule, apply_exact_glossary_rules, parse_glossary_entries, split_speaker_prefix
from voice_subtitle_ai.postprocess.ollama import (
    fetch_installed_ollama_models,
    generate_chapters_and_summary,
    postprocess_segments_with_ollama,
)
from voice_subtitle_ai.storage.migrate_legacy import migrate_legacy_outputs
from voice_subtitle_ai.storage.repository import SubtitleRepository
from voice_subtitle_ai.storage.retention import apply_audio_retention
from voice_subtitle_ai.stt.client import SttDaemonClient
from voice_subtitle_ai.workers.batch_queue import BatchQueueManager, EventBus
from voice_subtitle_ai.workers.watch_folder import MultiWatchFolderManager

UPLOAD_DIR = DATA_DIR / "uploads"
FRONTEND_DIST = BASE_DIR / "frontend" / "dist"


# ---------- Pydantic Schemas ----------
class EnqueuePathsRequest(BaseModel):
    paths: list[str] = Field(..., min_length=1)
    output_name: str = ""
    language: Optional[str] = None
    transcript_mode: Optional[str] = None


class RecordingUpdateRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=120)


class SegmentUpdateRequest(BaseModel):
    edited_text: str


class ExternalAiExportRequest(BaseModel):
    chunk_size: Optional[int] = None


class ExternalAiValidateRequest(BaseModel):
    expected_ids: list[int]
    response_text: str


class ExternalAiApplyRequest(BaseModel):
    parsed_map: dict[str, str]
    edit_source: str = "external_ai"


class GlossarySaveRequest(BaseModel):
    content: str


class GlossaryLearnRequest(BaseModel):
    wrong: str = Field(..., min_length=1)
    right: str = Field(..., min_length=1)
    kind: str = "exact"  # "exact" | "context"
    recording_id: Optional[int] = None


class GlossaryApplyWordRequest(BaseModel):
    wrong: str = Field(..., min_length=1)
    right: str = Field(..., min_length=1)


class PromptsSaveRequest(BaseModel):
    prompt_text: str
    title_prompt_text: str


class SwitchModelReq(BaseModel):
    model_id: str


class EvalRunRequest(BaseModel):
    datasets: list[str] = Field(default_factory=lambda: ["wildbench_creator", "ksponspeech_talk", "my_golden"])
    samples_per_dataset: int = Field(default=25, ge=5, le=200)
    auto_advance: bool = False
    auto_apply_safe: bool = False
    cache_only: bool = False


class EvalApplyCandidateItem(BaseModel):
    wrong: str
    right: str
    kind: str = "exact"


class EvalApplyCandidatesRequest(BaseModel):
    candidates: list[EvalApplyCandidateItem] = Field(..., min_length=1)


class VoiceSubtitleService:
    def __init__(self, db_path: Path = DB_PATH, settings_path: Path = SETTINGS_PATH):
        self.settings_path = settings_path
        self.settings_lock = threading.RLock()
        self.settings = load_settings(settings_path)
        self.repo = SubtitleRepository(db_path=db_path)
        self.stt_client = SttDaemonClient(self.settings["sttDaemonUrl"])
        self.event_bus = EventBus()
        self.batch_queue = BatchQueueManager(
            repo=self.repo,
            stt_client=self.stt_client,
            settings_getter=self.get_settings,
            event_bus=self.event_bus,
        )
        self.watcher = MultiWatchFolderManager(on_file_ready=self._on_watch_file_ready)
        self.eval_lock = threading.Lock()
        self.eval_running = False
        self.eval_status_msg = ""

    def get_settings(self) -> dict[str, Any]:
        with self.settings_lock:
            return dict(self.settings)

    def update_settings(self, patch: dict[str, Any]) -> dict[str, Any]:
        with self.settings_lock:
            merged = dict(self.settings)
            merged.update(patch)
            self.settings = save_settings(merged, settings_path=self.settings_path)
            self.stt_client.set_base_url(self.settings["sttDaemonUrl"])
            self.watcher.configure(self.settings["watchFolders"], self.settings["watchEnabled"])
            return dict(self.settings)

    def _on_watch_file_ready(self, path: Path):
        if self.repo.has_active_job_for_path(str(path)):
            return
        app_logger.info(f"감시 폴더 새 파일 감지 및 큐 등록: {path}")
        self.batch_queue.enqueue_file(path)

    def startup(self, start_daemon: bool = True, migrate_output: bool = True):
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        if migrate_output:
            migrate_legacy_outputs(self.repo, OUTPUT_DIR)
        apply_audio_retention(self.repo, self.get_settings())
        self.batch_queue.start()
        self.watcher.start(self.settings["watchFolders"], self.settings["watchEnabled"])
        if start_daemon:
            def _bg_connect():
                try:
                    self.stt_client.ensure_running(wait_ready_sec=90.0)
                    self.event_bus.publish("daemon_status", self.stt_client.health() or {"ready": False})
                except Exception as exc:
                    app_logger.warning(f"시작 시 공유 STT 데몬 자동 연결 지연: {exc}")
            threading.Thread(target=_bg_connect, daemon=True).start()

    def shutdown(self):
        self.watcher.stop()
        self.batch_queue.stop()
        self.stt_client.unregister()
        self.repo.close()


class _TabLifecycleTracker:
    """열린 웹페이지 탭을 추적해 모든 탭이 닫히면 유예 시간 후 앱을 자동 종료한다."""

    def __init__(self, grace_sec: float = 4.0):
        self.grace_sec = grace_sec
        self._lock = threading.Lock()
        self._active_tabs: set[str] = set()
        self._has_connected = False
        self._timer: Optional[threading.Timer] = None
        self._on_all_closed: Optional[Any] = None
        self._triggered = False

    def set_on_all_closed(self, callback):
        with self._lock:
            self._on_all_closed = callback

    def cancel(self):
        with self._lock:
            if self._timer is not None:
                self._timer.cancel()
                self._timer = None

    def register(self, tab_id: str):
        with self._lock:
            self._has_connected = True
            self._active_tabs.add(tab_id)
            if self._timer is not None:
                self._timer.cancel()
                self._timer = None

    def unregister(self, tab_id: str, reason: str = ""):
        with self._lock:
            self._active_tabs.discard(tab_id)
            if not self._has_connected or self._active_tabs or self._triggered or self._on_all_closed is None:
                return
            if self._timer is not None:
                self._timer.cancel()
            cb = self._on_all_closed

            def _fire():
                with self._lock:
                    if self._active_tabs or self._triggered:
                        return
                    self._triggered = True
                app_logger.info(f"모든 웹페이지 탭이 닫혀 VoiceSubtitleAI를 자동 종료합니다. (reason={reason})")
                try:
                    cb()
                except Exception as exc:
                    app_logger.warning(f"자동 종료 콜백 오류: {exc}")

            self._timer = threading.Timer(self.grace_sec, _fire)
            self._timer.daemon = True
            self._timer.start()


def create_app(
    db_path: Path = DB_PATH,
    settings_path: Path = SETTINGS_PATH,
    start_daemon: bool = True,
    migrate_output: bool = True,
) -> FastAPI:
    service = VoiceSubtitleService(db_path=db_path, settings_path=settings_path)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        service.startup(start_daemon=start_daemon, migrate_output=migrate_output)
        yield
        service.shutdown()

    api_app = FastAPI(title="VoiceSubtitleAI v2", lifespan=lifespan)
    api_app.state.service = service
    tab_tracker = _TabLifecycleTracker(grace_sec=4.0)
    api_app.state.tab_tracker = tab_tracker

    # ---------- Health & Events ----------
    @api_app.get("/api/health")
    def api_health():
        daemon_health = service.stt_client.health(timeout=1.0)
        return {
            "app": "VoiceSubtitleAI-v2",
            "ready": True,
            "daemon": daemon_health or {"ready": False, "status": "offline"},
            "modelCatalog": [
                {"id": k, "label": v["label"], "shortName": v["shortName"]} for k, v in MODEL_CATALOG.items()
            ],
        }

    @api_app.get("/api/events")
    async def api_events(request: Request, tab_id: Optional[str] = Query(default=None)):
        loop = asyncio.get_running_loop()
        q = service.event_bus.subscribe(loop)
        cid = (tab_id or f"sse-{time.time_ns()}").strip()
        tab_tracker.register(cid)

        async def _gen():
            try:
                yield "data: " + json.dumps({"type": "connected", "data": {"tabId": cid}}, ensure_ascii=False) + "\n\n"
                ticks = 0
                while True:
                    if await request.is_disconnected():
                        break
                    try:
                        msg = await asyncio.wait_for(q.get(), timeout=1.5)
                        yield "data: " + json.dumps(msg, ensure_ascii=False) + "\n\n"
                        ticks = 0
                    except asyncio.TimeoutError:
                        ticks += 1
                        if ticks >= 10:
                            yield ": keepalive\n\n"
                            ticks = 0
            except asyncio.CancelledError:
                pass
            finally:
                service.event_bus.unsubscribe(loop, q)
                tab_tracker.unregister(cid, reason="sse_closed")

        return StreamingResponse(
            _gen(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache, no-store", "X-Accel-Buffering": "no"},
        )

    @api_app.post("/api/tab-close")
    def api_tab_close(tab_id: Optional[str] = Query(default=None)):
        if tab_id:
            tab_tracker.unregister(tab_id.strip(), reason="tab_close_beacon")
        return Response(status_code=204)

    # ---------- Batch Queue / Jobs ----------
    @api_app.get("/api/jobs")
    def api_list_jobs():
        return {"jobs": service.repo.list_jobs()}


    @api_app.delete("/api/jobs/{job_id}")
    def api_delete_job(job_id: int):
        import sqlite3 as _sq
        repo = service.repo
        if hasattr(repo, 'delete_job'):
            ok = repo.delete_job(job_id)
            return {'ok': bool(ok), 'deleted': job_id}
        db_path = getattr(repo, 'db_path', None) or getattr(repo, '_db_path', None)
        if db_path is None:
            for _v in vars(repo).values():
                if isinstance(_v, (str, Path)) and str(_v).endswith('.db'):
                    db_path = _v
                    break
        if db_path is None:
            raise HTTPException(status_code=500, detail='DB 경로를 찾을 수 없습니다.')
        with _sq.connect(str(db_path)) as _conn:
            row = _conn.execute('SELECT status FROM jobs WHERE id = ?', (job_id,)).fetchone()
            if not row:
                return {'ok': True, 'deleted': job_id}
            if str(row[0]).lower() in ('queued', 'running'):
                raise HTTPException(status_code=400, detail='진행 중이거나 대기 중인 작업은 먼저 취소해 주세요.')
            for _tbl in ('job_checkpoints', 'batch_checkpoints'):
                try:
                    _conn.execute(f'DELETE FROM {_tbl} WHERE job_id = ?', (job_id,))
                except Exception:
                    pass
            _conn.execute('DELETE FROM jobs WHERE id = ?', (job_id,))
            _conn.commit()
        return {'ok': True, 'deleted': job_id}
    @api_app.post("/api/jobs")
    async def api_enqueue_jobs(request: Request):
        ct = request.headers.get("content-type", "").lower()
        cfg = service.get_settings()
        created_jobs = []
        if "multipart/form-data" in ct:
            form = await request.form()
            files = form.getlist("files")
            output_name = str(form.get("output_name") or "").strip()
            language = str(form.get("language") or cfg.get("language", "ko")).strip()
            t_mode = str(form.get("transcript_mode") or cfg.get("transcriptMode", "clean")).strip()
            if not files:
                raise HTTPException(status_code=400, detail="업로드할 파일이 없습니다.")
            for idx, item in enumerate(files):
                if not hasattr(item, "filename") or not item.filename:
                    continue
                orig_name = Path(item.filename).name
                ext = Path(orig_name).suffix.lower()
                if ext not in SUPPORTED_EXTENSIONS:
                    raise HTTPException(status_code=400, detail=f"지원하지 않는 확장자입니다: {ext}")
                dest = UPLOAD_DIR / f"{int(time.time() * 1000)}_{idx}_{orig_name}"
                dest.parent.mkdir(parents=True, exist_ok=True)
                with open(dest, "wb") as out_f:
                    shutil.copyfileobj(item.file, out_f)
                job_name = output_name if (output_name and len(files) == 1) else ""
                created_jobs.append(service.batch_queue.enqueue_file(dest, job_name, language, t_mode))
        else:
            body = await request.json()
            req = EnqueuePathsRequest(**body)
            for idx, p_str in enumerate(req.paths):
                p = Path(p_str.strip().strip('"'))
                if not p.exists() or not p.is_file():
                    raise HTTPException(status_code=404, detail=f"파일을 찾을 수 없습니다: {p}")
                if p.suffix.lower() not in SUPPORTED_EXTENSIONS:
                    raise HTTPException(status_code=400, detail=f"지원하지 않는 확장자입니다: {p.suffix}")
                job_name = req.output_name if (req.output_name and len(req.paths) == 1) else ""
                created_jobs.append(service.batch_queue.enqueue_file(p, job_name, req.language, req.transcript_mode))
        return {"jobs": created_jobs}

    @api_app.post("/api/jobs/{job_id}/cancel")
    def api_cancel_job(job_id: int):
        job = service.batch_queue.cancel_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="작업을 찾을 수 없습니다.")
        return job

    @api_app.post("/api/jobs/{job_id}/retry")
    def api_retry_job(job_id: int):
        job = service.batch_queue.retry_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="작업을 찾을 수 없습니다.")
        return job

    # ---------- Recordings & Segments ----------
    @api_app.get("/api/recordings")
    def api_list_recordings():
        return {"recordings": service.repo.list_recordings()}

    @api_app.get("/api/recordings/{recording_id}")
    def api_get_recording(recording_id: int):
        rec = service.repo.get_recording(recording_id)
        if not rec:
            raise HTTPException(status_code=404, detail="녹음을 찾을 수 없습니다.")
        return rec

    @api_app.patch("/api/recordings/{recording_id}")
    def api_update_recording(recording_id: int, req: RecordingUpdateRequest):
        rec = service.repo.update_recording(recording_id, title=req.title.strip())
        if not rec:
            raise HTTPException(status_code=404, detail="녹음을 찾을 수 없습니다.")
        return rec

    @api_app.delete("/api/recordings/{recording_id}")
    def api_delete_recording(recording_id: int):
        ok = service.repo.delete_recording(recording_id)
        if not ok:
            raise HTTPException(status_code=404, detail="녹음을 찾을 수 없습니다.")
        return {"deleted": True, "id": recording_id}

    @api_app.patch("/api/segments/{segment_id}")
    def api_update_segment(segment_id: int, req: SegmentUpdateRequest):
        updated = service.repo.update_segment_text(segment_id, req.edited_text.strip(), edit_source="manual")
        if not updated:
            raise HTTPException(status_code=404, detail="자막 줄을 찾을 수 없습니다.")
        prev_txt = updated.pop("previous_text", "")
        pair = extract_word_pair_candidate(prev_txt, updated["edited_text"])
        learn_candidate = None
        if pair:
            wrong_w, right_w = pair
            more_cnt = service.repo.count_word_occurrences(int(updated["recording_id"]), wrong_w)
            learn_candidate = {"wrong": wrong_w, "right": right_w, "remainingCount": more_cnt}
        return {"segment": updated, "learnCandidate": learn_candidate}

    @api_app.delete("/api/segments/{segment_id}")
    def api_delete_segment(segment_id: int):
        if not service.repo.delete_segment(segment_id):
            raise HTTPException(status_code=404, detail="자막 줄을 찾을 수 없습니다.")
        return {"deleted": True, "id": segment_id}

    @api_app.get("/api/recordings/{recording_id}/diff")
    def api_recording_diff(recording_id: int, only_changed: bool = Query(default=False)):
        rec = service.repo.get_recording(recording_id)
        if not rec:
            raise HTTPException(status_code=404, detail="녹음을 찾을 수 없습니다.")
        return compute_recording_diff(rec["segments"], only_changed=only_changed)

    @api_app.get("/api/recordings/{recording_id}/audio")
    def api_recording_audio(recording_id: int):
        rec = service.repo.get_recording(recording_id)
        if not rec:
            raise HTTPException(status_code=404, detail="녹음을 찾을 수 없습니다.")

        p_str = rec.get("preview_path")
        if p_str and Path(p_str).exists():
            return FileResponse(path=p_str, media_type="audio/mpeg")

        s_str = rec.get("source_path")
        if s_str and Path(s_str).exists():
            ext = Path(s_str).suffix.lower()
            mime_map = {".mp3": "audio/mpeg", ".wav": "audio/wav", ".m4a": "audio/mp4"}
            if ext in mime_map:
                return FileResponse(path=s_str, media_type=mime_map[ext])

        if rec.get("audio_status") != "missing":
            service.repo.update_recording(recording_id, audio_status="missing")
        raise HTTPException(status_code=404, detail="원본 또는 미리듣기 오디오 파일이 만료/삭제되었습니다.")

    @api_app.get("/api/recordings/{recording_id}/export")
    def api_export_recording(recording_id: int, format: str = Query(default="srt")):
        rec = service.repo.get_recording(recording_id)
        if not rec:
            raise HTTPException(status_code=404, detail="녹음을 찾을 수 없습니다.")
        fmt = "txt" if format.lower() == "txt" else "srt"
        content = service.repo.format_recording_export(recording_id, fmt=fmt)
        return PlainTextResponse(content=content)

    @api_app.post("/api/recordings/{recording_id}/export-to-output")
    def api_save_recording_to_output(recording_id: int):
        cfg = service.get_settings()
        try:
            return service.repo.save_recording_to_output(recording_id, keep_raw=bool(cfg.get("keepRawBackup", True)))
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    @api_app.post("/api/recordings/{recording_id}/merge-sentences")
    def api_merge_sentences(recording_id: int):
        rec = service.repo.get_recording(recording_id)
        if not rec:
            raise HTTPException(status_code=404, detail="녹음을 찾을 수 없습니다.")
        before_cnt, after_cnt = service.repo.merge_recording_sentences(recording_id)
        updated = service.repo.get_recording(recording_id)
        return {
            "beforeCount": before_cnt,
            "afterCount": after_cnt,
            "mergedCount": max(0, before_cnt - after_cnt),
            "recording": updated,
        }

    @api_app.post("/api/recordings/{recording_id}/simple-replace")
    def api_simple_replace(recording_id: int):
        cfg = service.get_settings()
        changed = service.repo.apply_glossary_rules_to_recording(recording_id, cfg["glossaryPath"])
        rec = service.repo.get_recording(recording_id)
        return {"changedCount": changed, "recording": rec}

    @api_app.post("/api/recordings/{recording_id}/ollama-postprocess")
    def api_ollama_postprocess(recording_id: int):
        rec = service.repo.get_recording(recording_id)
        if not rec:
            raise HTTPException(status_code=404, detail="녹음을 찾을 수 없습니다.")
        cfg = service.get_settings()
        sys_prompt = read_text_file_safe(cfg.get("promptPath"), DEFAULT_PROMPT_PATH, DEFAULT_POST_PROCESS_PROMPT)
        segs = rec["segments"]
        is_multi = any(bool(s.get("speaker_label")) for s in segs)
        tuples = [
            (
                s["start_sec"],
                s["end_sec"],
                f"[{s['speaker_label']}] {s['edited_text']}" if s.get("speaker_label") else s["edited_text"],
            )
            for s in segs
        ]
        updated_tuples, msg = postprocess_segments_with_ollama(
            tuples,
            ollama_url=cfg["ollamaUrl"],
            ollama_model=cfg["ollamaModel"],
            glossary_path=cfg["glossaryPath"],
            system_prompt=sys_prompt,
            is_multi_track=is_multi,
            unload_after=True,
        )
        seq_map = {}
        for idx, (_, _, new_txt) in enumerate(updated_tuples):
            sp = segs[idx].get("speaker_label") or ""
            prefix = f"[{sp}] " if sp else ""
            body = new_txt[len(prefix) :] if (prefix and new_txt.startswith(prefix)) else new_txt
            seq_map[int(segs[idx]["seq_index"])] = body
        changed = service.repo.apply_bulk_segments_map(recording_id, seq_map, edit_source="ollama")
        return {"message": msg, "changedCount": changed, "recording": service.repo.get_recording(recording_id)}

    @api_app.post("/api/recordings/{recording_id}/chapters-summary")
    def api_chapters_summary(recording_id: int):
        rec = service.repo.get_recording(recording_id)
        if not rec:
            raise HTTPException(status_code=404, detail="녹음을 찾을 수 없습니다.")
        cfg = service.get_settings()
        tuples = [(s["start_sec"], s["end_sec"], s["edited_text"]) for s in rec["segments"]]
        try:
            res = generate_chapters_and_summary(tuples, cfg["ollamaUrl"], cfg["ollamaModel"], keep_alive=0)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        updated = service.repo.update_recording(recording_id, summary_md=res["summary_md"], chapters=res["chapters"])
        return updated

    # ---------- Search (FTS5 trigram + LIKE) ----------
    @api_app.get("/api/search")
    def api_search(q: str = Query(default=""), limit: int = Query(default=100, ge=1, le=300)):
        results = service.repo.search_segments(q, limit=limit)
        return {"query": q, "results": results}

    # ---------- External AI Wizard (Method A) ----------
    @api_app.post("/api/recordings/{recording_id}/external-ai/export")
    def api_external_ai_export(recording_id: int, req: ExternalAiExportRequest):
        rec = service.repo.get_recording(recording_id)
        if not rec:
            raise HTTPException(status_code=404, detail="녹음을 찾을 수 없습니다.")
        cfg = service.get_settings()
        chunk_sz = req.chunk_size or int(cfg.get("externalAiChunkSize", 80))
        prompt_header = read_text_file_safe(cfg.get("promptPath"), DEFAULT_PROMPT_PATH, DEFAULT_POST_PROCESS_PROMPT)
        chunks = build_export_chunks(
            rec["segments"],
            prompt_header=prompt_header,
            glossary_path=cfg["glossaryPath"],
            chunk_size=chunk_sz,
        )
        return {
            "chunks": [
                {
                    "chunk_index": c.chunk_index,
                    "expected_ids": c.expected_ids,
                    "prompt_text": c.prompt_text,
                }
                for c in chunks
            ]
        }

    @api_app.post("/api/recordings/{recording_id}/external-ai/validate")
    def api_external_ai_validate(recording_id: int, req: ExternalAiValidateRequest):
        rec = service.repo.get_recording(recording_id)
        if not rec:
            raise HTTPException(status_code=404, detail="녹음을 찾을 수 없습니다.")
        orig_map = {int(s["seq_index"]): str(s["edited_text"]) for s in rec["segments"]}
        vr = validate_and_parse_response(req.response_text, req.expected_ids, orig_map)
        retry_prompt = build_retry_prompt(vr.missing_ids, orig_map) if not vr.ok else ""
        return {
            "ok": vr.ok,
            "parsed_map": {str(k): v for k, v in vr.parsed_map.items()},
            "missing_ids": vr.missing_ids,
            "extra_ids": vr.extra_ids,
            "duplicate_ids": vr.duplicate_ids,
            "bad_lines": [{"line": ln, "text": txt} for ln, txt in vr.bad_lines],
            "suspicious_ids": vr.suspicious_ids,
            "error_summary": vr.error_summary,
            "retry_prompt": retry_prompt,
            "original_slice": {str(i): orig_map.get(i, "") for i in req.expected_ids},
        }

    @api_app.post("/api/recordings/{recording_id}/external-ai/apply")
    def api_external_ai_apply(recording_id: int, req: ExternalAiApplyRequest):
        rec = service.repo.get_recording(recording_id)
        if not rec:
            raise HTTPException(status_code=404, detail="녹음을 찾을 수 없습니다.")
        int_map = {int(k): v for k, v in req.parsed_map.items()}
        changed = service.repo.apply_bulk_segments_map(recording_id, int_map, edit_source=req.edit_source)
        return {"changedCount": changed, "recording": service.repo.get_recording(recording_id)}

    # ---------- Glossary & Prompts ----------
    @api_app.get("/api/glossary")
    def api_get_glossary():
        cfg = service.get_settings()
        g_path = resolve_config_file_path(cfg.get("glossaryPath"), DEFAULT_GLOSSARY_PATH)
        content = g_path.read_text(encoding="utf-8") if g_path.exists() else ""
        exact, ctx, keep = parse_glossary_entries(str(g_path))
        return {
            "path": str(g_path),
            "content": content,
            "counts": {"exact": len(exact), "context": len(ctx), "keep": len(keep)},
        }

    @api_app.put("/api/glossary")
    def api_save_glossary(req: GlossarySaveRequest):
        cfg = service.get_settings()
        g_path = resolve_config_file_path(cfg.get("glossaryPath"), DEFAULT_GLOSSARY_PATH)
        g_path.parent.mkdir(parents=True, exist_ok=True)
        g_path.write_text(req.content.rstrip() + "\n", encoding="utf-8")
        exact, ctx, keep = parse_glossary_entries(str(g_path))
        return {"saved": True, "counts": {"exact": len(exact), "context": len(ctx), "keep": len(keep)}}

    @api_app.post("/api/glossary/learn")
    def api_learn_glossary(req: GlossaryLearnRequest):
        cfg = service.get_settings()
        ok, msg = append_glossary_rule(cfg["glossaryPath"], req.wrong, req.right, kind=req.kind)
        remaining = 0
        if req.recording_id is not None:
            remaining = service.repo.count_word_occurrences(req.recording_id, req.wrong)
        return {"added": ok, "message": msg, "remainingCount": remaining}

    @api_app.post("/api/recordings/{recording_id}/glossary-apply-word")
    def api_apply_word_to_recording(recording_id: int, req: GlossaryApplyWordRequest):
        changed = service.repo.apply_bulk_replacement(recording_id, req.wrong, req.right)
        return {"changedCount": changed, "recording": service.repo.get_recording(recording_id)}

    @api_app.get("/api/prompts")
    def api_get_prompts():
        cfg = service.get_settings()
        p_path = resolve_config_file_path(cfg.get("promptPath"), DEFAULT_PROMPT_PATH)
        tp_path = resolve_config_file_path(cfg.get("titlePromptPath"), DEFAULT_TITLE_PROMPT_PATH)
        return {
            "promptPath": str(p_path),
            "titlePromptPath": str(tp_path),
            "promptText": p_path.read_text(encoding="utf-8") if p_path.exists() else DEFAULT_POST_PROCESS_PROMPT,
            "titlePromptText": tp_path.read_text(encoding="utf-8") if tp_path.exists() else DEFAULT_TITLE_PROMPT,
        }

    @api_app.put("/api/prompts")
    def api_save_prompts(req: PromptsSaveRequest):
        cfg = service.get_settings()
        p_path = resolve_config_file_path(cfg.get("promptPath"), DEFAULT_PROMPT_PATH)
        tp_path = resolve_config_file_path(cfg.get("titlePromptPath"), DEFAULT_TITLE_PROMPT_PATH)
        p_path.write_text(req.prompt_text.rstrip() + "\n", encoding="utf-8")
        tp_path.write_text(req.title_prompt_text.rstrip() + "\n", encoding="utf-8")
        return {"saved": True}

    # ---------- Ollama & Settings ----------
    @api_app.get("/api/ollama/models")
    def api_ollama_models():
        cfg = service.get_settings()
        connected, models, msg = fetch_installed_ollama_models(cfg["ollamaUrl"])
        return {"connected": connected, "models": models, "message": msg}

    @api_app.get("/api/settings")
    def api_get_settings():
        return service.get_settings()

    @api_app.put("/api/settings")
    async def api_update_settings(request: Request):
        patch = await request.json()
        if not isinstance(patch, dict):
            raise HTTPException(status_code=400, detail="설정 본문은 JSON 객체여야 합니다.")
        updated = service.update_settings(patch)
        return updated

    @api_app.post("/api/daemon/switch-model")
    def api_switch_model(req: SwitchModelReq):
        if req.model_id not in MODEL_CATALOG:
            raise HTTPException(status_code=400, detail="지원하지 않는 STT 모델입니다.")
        try:
            res = service.stt_client.switch_model(req.model_id)
            service.update_settings({"selectedModel": req.model_id})
            return res
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    # ---------- Auto Evaluation & Custom Golden Sets ----------
    @api_app.get("/api/eval/latest")
    def api_eval_latest():
        report = None
        if LATEST_REPORT_JSON.exists():
            try:
                report = json.loads(LATEST_REPORT_JSON.read_text(encoding="utf-8"))
            except Exception:
                report = None
        state = load_eval_state()
        custom_sets = []
        if EVAL_CUSTOM_DIR.exists():
            for p in sorted(EVAL_CUSTOM_DIR.glob("*.json")):
                try:
                    obj = json.loads(p.read_text(encoding="utf-8"))
                    custom_sets.append(
                        {"file": p.name, "name": obj.get("name", p.stem), "count": len(obj.get("pairs") or [])}
                    )
                except Exception:
                    pass
        return {
            "running": service.eval_running,
            "statusMessage": service.eval_status_msg,
            "report": report,
            "offsets": state.get("offsets", {}),
            "datasetSpecs": {k: v["label"] for k, v in DATASET_SPECS.items()},
            "customSets": custom_sets,
        }

    @api_app.post("/api/eval/run")
    def api_eval_run(req: EvalRunRequest):
        with service.eval_lock:
            if service.eval_running:
                raise HTTPException(status_code=409, detail="이미 자동 평가가 진행 중입니다.")
            service.eval_running = True
            service.eval_status_msg = "평가 준비 중..."

        cfg = service.get_settings()

        def _worker():
            try:
                runner = AutoEvalRunner(stt_daemon_url=cfg["sttDaemonUrl"])

                def _on_prog(msg: str):
                    service.eval_status_msg = msg
                    service.event_bus.publish("eval_updated", {"running": True, "statusMessage": msg})

                rep = runner.run(
                    datasets=req.datasets,
                    samples_per_dataset=req.samples_per_dataset,
                    auto_advance=req.auto_advance,
                    auto_apply_safe=req.auto_apply_safe,
                    cache_only=req.cache_only,
                    glossary_path=cfg["glossaryPath"],
                    progress_cb=_on_prog,
                )
                service.eval_status_msg = "평가 완료"
                service.event_bus.publish("eval_updated", {"running": False, "statusMessage": "평가 완료", "report": rep})
            except Exception as exc:
                app_logger.error(f"자동 평가 실행 실패: {exc}", exc_info=True)
                service.eval_status_msg = f"평가 실패: {exc}"
                service.event_bus.publish("eval_updated", {"running": False, "statusMessage": service.eval_status_msg})
            finally:
                with service.eval_lock:
                    service.eval_running = False

        threading.Thread(target=_worker, daemon=True).start()
        return {"started": True}

    @api_app.post("/api/eval/apply-candidates")
    def api_eval_apply_candidates(req: EvalApplyCandidatesRequest):
        cfg = service.get_settings()
        g_path = resolve_config_file_path(cfg.get("glossaryPath"), DEFAULT_GLOSSARY_PATH)
        if g_path.exists():
            backup_path = g_path.parent / "data" / "eval_reports" / f"glossary_backup_{int(time.time())}.txt"
            backup_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(g_path, backup_path)

        applied = []
        for item in req.candidates:
            ok, msg = append_glossary_rule(str(g_path), item.wrong, item.right, kind=item.kind)
            if ok:
                applied.append({"wrong": item.wrong, "right": item.right})

        runner = AutoEvalRunner(stt_daemon_url=cfg["sttDaemonUrl"])
        prev_ds = ["wildbench_creator", "ksponspeech_talk", "my_golden"]
        prev_cnt = 25
        if LATEST_REPORT_JSON.exists():
            try:
                old_rep = json.loads(LATEST_REPORT_JSON.read_text(encoding="utf-8"))
                prev_ds = old_rep.get("datasets") or prev_ds
            except Exception:
                pass
        updated_report = runner.run(
            datasets=prev_ds,
            samples_per_dataset=prev_cnt,
            cache_only=True,
            glossary_path=str(g_path),
        )
        return {"appliedCount": len(applied), "applied": applied, "report": updated_report}

    @api_app.post("/api/recordings/{recording_id}/register-golden")
    def api_register_recording_golden(recording_id: int):
        rec = service.repo.get_recording(recording_id)
        if not rec:
            raise HTTPException(status_code=404, detail="녹음을 찾을 수 없습니다.")
        pairs = []
        for seg in rec.get("segments") or []:
            if int(seg.get("is_hallucination") or 0):
                continue
            raw_t = str(seg.get("raw_text") or "").strip()
            ref_t = str(seg.get("edited_text") or "").strip()
            if raw_t and ref_t:
                pairs.append({"id": str(seg["seq_index"]), "raw_stt": raw_t, "ref_text": ref_t})
        if not pairs:
            raise HTTPException(status_code=400, detail="등록할 자막 쌍이 없습니다.")
        EVAL_CUSTOM_DIR.mkdir(parents=True, exist_ok=True)
        out_path = EVAL_CUSTOM_DIR / f"rec_{recording_id}.json"
        out_path.write_text(
            json.dumps({"name": rec["title"], "recording_id": recording_id, "pairs": pairs}, ensure_ascii=False, indent=2)
            + "\n",
            encoding="utf-8",
        )
        return {"saved": True, "name": rec["title"], "count": len(pairs), "path": str(out_path)}

    # ---------- Static SPA Fallback ----------
    if FRONTEND_DIST.exists() and (FRONTEND_DIST / "index.html").exists():
        assets_dir = FRONTEND_DIST / "assets"
        if assets_dir.exists():
            api_app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

        @api_app.get("/{full_path:path}")
        def spa_fallback(full_path: str):
            target = FRONTEND_DIST / full_path
            if full_path and target.exists() and target.is_file():
                return FileResponse(str(target))
            return FileResponse(str(FRONTEND_DIST / "index.html"))

    return api_app


def _acquire_mutex(port: int):
    if os.name != "nt":
        return None
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    name = "Local\\VoiceSubtitleAI_V2_Mutex" if port == 7865 else f"Local\\VoiceSubtitleAI_V2_Mutex_{port}"
    handle = kernel32.CreateMutexW(None, False, name)
    if ctypes.get_last_error() == 183:
        if handle:
            kernel32.CloseHandle(handle)
        return False
    return handle


def _release_mutex(handle):
    if handle and os.name == "nt":
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        try:
            kernel32.ReleaseMutex(handle)
        except Exception:
            pass
        try:
            kernel32.CloseHandle(handle)
        except Exception:
            pass


def _create_tray_image():
    from PIL import Image, ImageDraw

    img = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle((6, 6, 58, 58), radius=14, fill=(37, 99, 235, 255))
    draw.rectangle((18, 22, 46, 28), fill=(255, 255, 255, 255))
    draw.rectangle((18, 34, 38, 40), fill=(255, 255, 255, 255))
    return img


def main():
    parser = argparse.ArgumentParser(description="VoiceSubtitleAI v2 FastAPI Server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=int(os.environ.get("VOICE_SUBTITLE_PORT", "7865")))
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    mutex_res = _acquire_mutex(args.port)
    if mutex_res is False:
        if not args.no_browser:
            webbrowser.open(f"http://{args.host}:{args.port}")
        app_logger.info("이미 실행 중인 VoiceSubtitleAI 창을 열었습니다.")
        return

    fastapi_app = create_app()
    uv_cfg = uvicorn.Config(fastapi_app, host=args.host, port=args.port, log_config=None, access_log=False)
    server = uvicorn.Server(uv_cfg)

    url = f"http://{args.host}:{args.port}"
    tray_icon = None

    if not args.headless:
        try:
            import pystray

            def _open_ui(_icon, _item):
                webbrowser.open(url)

            def _exit_app(_icon, _item):
                server.should_exit = True
                if tray_icon is not None:
                    try:
                        tray_icon.stop()
                    except Exception:
                        pass

            menu = pystray.Menu(
                pystray.MenuItem("화면 열기", _open_ui, default=True),
                pystray.MenuItem("종료", _exit_app),
            )
            tray_icon = pystray.Icon("VoiceSubtitleAI", _create_tray_image(), "VoiceSubtitleAI", menu)
            threading.Thread(target=tray_icon.run, daemon=True).start()
        except Exception as exc:
            app_logger.warning(f"트레이 아이콘 생성 건너뜀: {exc}")

    if not args.no_browser:
        def _auto_open():
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline:
                try:
                    with socket.create_connection((args.host, args.port), timeout=0.3):
                        webbrowser.open(url)
                        return
                except OSError:
                    time.sleep(0.2)

        threading.Thread(target=_auto_open, daemon=True).start()

    if not args.headless:
        def _auto_exit_on_tab_close():
            server.should_exit = True
            if tray_icon is not None:
                try:
                    tray_icon.stop()
                except Exception:
                    pass
            # 잔여 백그라운드 스레드/소켓이 uvicorn 종료를 막을 경우 대비한 안전 강제 종료
            def _force_exit_failsafe():
                time.sleep(5.0)
                os._exit(0)
            threading.Thread(target=_force_exit_failsafe, daemon=True).start()

        fastapi_app.state.tab_tracker.set_on_all_closed(_auto_exit_on_tab_close)

    try:
        server.run()
    finally:
        fastapi_app.state.tab_tracker.cancel()
        if tray_icon is not None:
            try:
                tray_icon.stop()
            except Exception:
                pass
        _release_mutex(mutex_res)


if __name__ == "__main__":
    main()
