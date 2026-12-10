import asyncio
import argparse
import ctypes
import json
import logging
import os
import sys
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("PYTHONUTF8", "1")

import torch
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stt_daemon.engine import SharedSttEngine, TranscribeJob, decode_audio_bytes, ensure_cuda_available
from stt_daemon.schemas import ClientRegRequest, DEFAULT_MODEL_ID, MODEL_CATALOG, SwitchModelRequest, get_batch_size_for_model

DAEMON_DIR = Path(__file__).resolve().parent
ROOT_DIR = DAEMON_DIR.parent
LOG_PATH = DAEMON_DIR / "stt_daemon.log"
PTT_CONFIG_PATH = ROOT_DIR / "voice_ptt" / "config.json"


class LogStream:
    """pythonw.exe 환경에서 stdout/stderr가 None일 때 라이브러리 로깅 크래시를 막는다."""

    def __init__(self, logger_obj: logging.Logger, level: int):
        self.logger_obj = logger_obj
        self.level = level
        self.encoding = "utf-8"
        self.buffer_text = ""

    def write(self, text: str):
        if not text:
            return 0
        self.buffer_text += text
        while "\n" in self.buffer_text:
            line, self.buffer_text = self.buffer_text.split("\n", 1)
            clean_line = line.rstrip("\r")
            if clean_line:
                self.logger_obj.log(self.level, clean_line)
        return len(text)

    def flush(self):
        clean_line = self.buffer_text.strip()
        if clean_line:
            self.logger_obj.log(self.level, clean_line)
        self.buffer_text = ""

    def isatty(self):
        return False


def setup_logging() -> logging.Logger:
    logger_obj = logging.getLogger("VoiceSTT.Daemon")
    logger_obj.setLevel(logging.INFO)
    logger_obj.handlers.clear()
    logger_obj.propagate = False

    formatter = logging.Formatter(
        fmt="%(asctime)s [%(levelname)s] [%(name)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    fh = logging.FileHandler(LOG_PATH, encoding="utf-8")
    fh.setFormatter(formatter)
    logger_obj.addHandler(fh)

    if sys.stdout is not None:
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(formatter)
        logger_obj.addHandler(sh)
    else:
        sys.stdout = LogStream(logger_obj, logging.INFO)

    if sys.stderr is not None:
        try:
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    else:
        sys.stderr = LogStream(logger_obj, logging.ERROR)

    return logger_obj


def read_initial_model_id() -> str:
    env_model = os.environ.get("STT_DAEMON_MODEL", "").strip()
    if env_model in MODEL_CATALOG:
        return env_model
    if PTT_CONFIG_PATH.exists():
        try:
            cfg = json.loads(PTT_CONFIG_PATH.read_text(encoding="utf-8"))
            m_id = str(cfg.get("model_id", "")).strip()
            if m_id in MODEL_CATALOG:
                return m_id
        except Exception:
            pass
    return DEFAULT_MODEL_ID


daemon_logger = setup_logging()
engine = SharedSttEngine(daemon_logger)

clients_lock = threading.Lock()
active_clients: dict[str, dict] = {}
idle_shutdown_timer: Optional[threading.Timer] = None
stay_resident = os.environ.get("STT_DAEMON_STAY_RESIDENT", "0") == "1"
uvicorn_server: Optional[uvicorn.Server] = None
shutdown_once_lock = threading.Lock()
is_shutting_down = False
mutex_handle = None


def acquire_daemon_mutex(port: int) -> bool:
    global mutex_handle
    if os.name != "nt":
        return True
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    mutex_name = "Local\\VoiceSTT_Daemon_Mutex" if port == 7866 else f"Local\\VoiceSTT_Daemon_Mutex_{port}"
    handle = kernel32.CreateMutexW(None, False, mutex_name)
    last_err = ctypes.get_last_error()
    if last_err == 183:
        if handle:
            kernel32.CloseHandle(handle)
        return False
    mutex_handle = handle
    return True


def release_daemon_mutex():
    global mutex_handle
    if mutex_handle and os.name == "nt":
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        try:
            kernel32.ReleaseMutex(mutex_handle)
        except Exception:
            pass
        try:
            kernel32.CloseHandle(mutex_handle)
        except Exception:
            pass
        mutex_handle = None


def _cancel_idle_shutdown_locked():
    global idle_shutdown_timer
    if idle_shutdown_timer is not None:
        try:
            idle_shutdown_timer.cancel()
        except Exception:
            pass
        idle_shutdown_timer = None


def _schedule_idle_shutdown_locked(delay_sec: float = 30.0):
    global idle_shutdown_timer
    _cancel_idle_shutdown_locked()
    if stay_resident or active_clients:
        return

    def _on_timeout():
        with clients_lock:
            if stay_resident or active_clients:
                return
        daemon_logger.info("활성 클라이언트가 모두 종료되어 공유 STT 데몬을 정리 종료합니다.")
        _trigger_shutdown()

    idle_shutdown_timer = threading.Timer(delay_sec, _on_timeout)
    idle_shutdown_timer.daemon = True
    idle_shutdown_timer.start()


def _perform_delayed_shutdown():
    time.sleep(0.15)
    daemon_logger.info("공유 STT 데몬 VRAM 해제 및 프로세스 종료 시작")
    if uvicorn_server is not None:
        uvicorn_server.should_exit = True
    time.sleep(0.25)
    engine.stop()
    release_daemon_mutex()
    for h in daemon_logger.handlers:
        try:
            h.flush()
        except Exception:
            pass
    os._exit(0)


def _trigger_shutdown():
    global is_shutting_down
    with shutdown_once_lock:
        if not is_shutting_down:
            is_shutting_down = True
            threading.Thread(target=_perform_delayed_shutdown, daemon=True).start()


@asynccontextmanager
async def lifespan_handler(app_obj: FastAPI):
    engine.start(read_initial_model_id())
    yield
    engine.stop()


app = FastAPI(title="Shared Local GPU STT Daemon", lifespan=lifespan_handler)


@app.get("/health")
def health_endpoint():
    with clients_lock:
        clients_snap = dict(active_clients)
    return engine.get_health_snapshot(clients_snap)


async def _handle_transcribe_request(request: Request, default_profile: str, default_align: bool):
    with clients_lock:
        _cancel_idle_shutdown_locked()

    if engine.status == "loading":
        raise HTTPException(status_code=503, detail=engine.loading_message or "GPU 모델을 불러오는 중입니다.")
    if engine.status == "error" or engine.model is None:
        raise HTTPException(status_code=503, detail=engine.error_message or "GPU 모델이 준비되지 않았습니다.")

    qp = request.query_params
    profile = (qp.get("profile") or default_profile).strip().lower()
    if profile not in ("ptt", "subtitle"):
        raise HTTPException(status_code=400, detail="profile은 'ptt' 또는 'subtitle'이어야 합니다.")

    language = (qp.get("language") or "ko").strip()
    transcript_mode = (qp.get("transcript_mode") or "clean").strip()
    if transcript_mode not in ("clean", "verbatim"):
        transcript_mode = "clean"

    align_raw = qp.get("return_alignment")
    if align_raw is None:
        return_alignment = default_align if profile == "subtitle" else False
    else:
        return_alignment = align_raw.strip().lower() in ("1", "true", "yes") and profile == "subtitle"

    audio_format = qp.get("format", "")
    content_type = request.headers.get("content-type", "")

    if "multipart/form-data" in content_type.lower():
        form_data = await request.form()
        upload_obj = form_data.get("file")
        if upload_obj is None:
            raise HTTPException(status_code=400, detail="멀티파트 요청에 'file' 필드가 없습니다.")
        raw_bytes = await upload_obj.read()
        effective_ct = getattr(upload_obj, "content_type", "") or content_type
    else:
        raw_bytes = await request.body()
        effective_ct = content_type

    try:
        waveform_np, _ = decode_audio_bytes(raw_bytes, content_type=effective_ct, audio_format=audio_format)
    except ValueError as val_exc:
        raise HTTPException(status_code=400, detail=str(val_exc)) from val_exc

    job = TranscribeJob(
        profile=profile,
        waveform=waveform_np,
        language=language,
        transcript_mode=transcript_mode,
        return_alignment=return_alignment,
    )
    try:
        result = engine.submit(job)
        return JSONResponse(content=result)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/v1/transcribe")
async def transcribe_v1_endpoint(request: Request):
    return await _handle_transcribe_request(request, default_profile="subtitle", default_align=True)


@app.post("/v1/transcribe-batch")
async def transcribe_batch_v1_endpoint(request: Request):
    with clients_lock:
        _cancel_idle_shutdown_locked()

    if engine.status == "loading":
        raise HTTPException(status_code=503, detail=engine.loading_message or "GPU 모델을 불러오는 중입니다.")
    if engine.status == "error" or engine.model is None:
        raise HTTPException(status_code=503, detail=engine.error_message or "GPU 모델이 준비되지 않았습니다.")

    qp = request.query_params
    profile = (qp.get("profile") or "subtitle").strip().lower()
    if profile != "subtitle":
        raise HTTPException(status_code=400, detail="배치 추론은 profile='subtitle'만 지원합니다.")

    language = (qp.get("language") or "ko").strip()
    transcript_mode = (qp.get("transcript_mode") or "clean").strip()
    if transcript_mode not in ("clean", "verbatim"):
        transcript_mode = "clean"

    align_raw = qp.get("return_alignment")
    return_alignment = True if align_raw is None else (align_raw.strip().lower() in ("1", "true", "yes"))
    audio_format = (qp.get("format") or "pcm16").strip()
    content_type = request.headers.get("content-type", "")

    if "multipart/form-data" not in content_type.lower():
        raise HTTPException(status_code=400, detail="배치 추론은 multipart/form-data 형식이어야 합니다.")

    form_data = await request.form()
    upload_list = form_data.getlist("files")
    if not upload_list:
        raise HTTPException(status_code=400, detail="멀티파트 요청에 'files' 필드가 비어 있습니다.")

    decoded_waveforms = []
    for upload_obj in upload_list:
        raw_bytes = await upload_obj.read()
        effective_ct = getattr(upload_obj, "content_type", "") or ""
        try:
            waveform_np, _ = decode_audio_bytes(raw_bytes, content_type=effective_ct, audio_format=audio_format)
        except ValueError as val_exc:
            raise HTTPException(status_code=400, detail=str(val_exc)) from val_exc
        decoded_waveforms.append(waveform_np)

    # VoicePTT(priority=0)가 미니배치 1회 완료 직후 즉시 끼어들 수 있도록 model batchSize 단위로 큐에 분할 제출
    active_id = engine.loaded_model_id or engine.target_model_id
    max_batch = max(1, get_batch_size_for_model(active_id))
    all_items = []
    total_audio_sec = 0.0
    total_elapsed = 0.0
    final_model_id = active_id

    for start_idx in range(0, len(decoded_waveforms), max_batch):
        slice_wavs = decoded_waveforms[start_idx : start_idx + max_batch]
        job = TranscribeJob(
            profile="subtitle",
            waveforms=slice_wavs,
            language=language,
            transcript_mode=transcript_mode,
            return_alignment=return_alignment,
        )
        try:
            res = engine.submit(job, timeout=300.0)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        all_items.extend(res.get("items") or [])
        total_audio_sec += float(res.get("audio_sec") or 0.0)
        total_elapsed += float(res.get("elapsed_sec") or 0.0)
        if res.get("modelId"):
            final_model_id = str(res["modelId"])

    return JSONResponse(
        content={
            "items": all_items,
            "modelId": final_model_id,
            "audio_sec": round(total_audio_sec, 3),
            "elapsed_sec": round(total_elapsed, 3),
        }
    )


@app.post("/transcribe")
async def transcribe_legacy_endpoint(request: Request):
    return await _handle_transcribe_request(request, default_profile="ptt", default_align=False)


@app.post("/v1/admin/reload-vocab")
def reload_vocab_endpoint():
    hot_cnt, rep_cnt = engine.reload_ptt_vocab()
    return {"status": "ok", "hotwordsCount": hot_cnt, "replacementsCount": rep_cnt}


@app.post("/v1/admin/switch-model")
def switch_model_endpoint(req: SwitchModelRequest):
    if req.model_id not in MODEL_CATALOG:
        raise HTTPException(status_code=400, detail=f"지원하지 않는 모델입니다: {req.model_id}")
    try:
        engine.load_model(req.model_id)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return {
        "status": "ok",
        "modelId": engine.loaded_model_id,
        "batchSize": get_batch_size_for_model(engine.loaded_model_id),
    }


@app.post("/reload-config")
async def legacy_reload_config_endpoint(request: Request):
    """기존 VoicePTT 설정 저장 및 리로드 요청과 호환되는 엔드포인트."""
    target_model_id = read_initial_model_id()
    body_bytes = await request.body()
    if body_bytes.strip():
        try:
            patch_data = json.loads(body_bytes.decode("utf-8"))
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"설정 JSON 오류: {exc}") from exc
        if not isinstance(patch_data, dict):
            raise HTTPException(status_code=400, detail="설정 본문은 JSON 객체여야 합니다.")
        if PTT_CONFIG_PATH.exists():
            try:
                cur_cfg = json.loads(PTT_CONFIG_PATH.read_text(encoding="utf-8"))
            except Exception:
                cur_cfg = {}
        else:
            cur_cfg = {}
        cur_cfg.update(patch_data)
        PTT_CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
        PTT_CONFIG_PATH.write_text(json.dumps(cur_cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        if str(cur_cfg.get("model_id", "")).strip() in MODEL_CATALOG:
            target_model_id = str(cur_cfg["model_id"]).strip()

    hot_cnt, rep_cnt = engine.reload_ptt_vocab()
    if target_model_id != engine.loaded_model_id:
        try:
            engine.load_model(target_model_id)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    return {
        "status": "ok",
        "modelId": engine.loaded_model_id,
        "batchSize": get_batch_size_for_model(engine.loaded_model_id),
        "hotwordsCount": hot_cnt,
        "replacementsCount": rep_cnt,
    }


@app.post("/v1/clients/register")
def register_client_endpoint(req: ClientRegRequest):
    with clients_lock:
        _cancel_idle_shutdown_locked()
        active_clients[req.client_id] = {"pid": req.pid, "registered_at": time.time()}
        names = list(active_clients.keys())
    daemon_logger.info(f"클라이언트 등록: {req.client_id} (활성={names})")
    return {"status": "ok", "activeClients": names}


@app.post("/v1/clients/unregister")
def unregister_client_endpoint(req: ClientRegRequest):
    with clients_lock:
        active_clients.pop(req.client_id, None)
        names = list(active_clients.keys())
        if not active_clients and not stay_resident:
            _schedule_idle_shutdown_locked(30.0)
    daemon_logger.info(f"클라이언트 해제: {req.client_id} (남은 활성={names})")
    return {"status": "ok", "activeClients": names}


@app.post("/shutdown")
def shutdown_endpoint(request: Request):
    force = request.query_params.get("force", "false").strip().lower() in ("1", "true", "yes")
    with clients_lock:
        remaining = list(active_clients.keys())
    if remaining and not force:
        daemon_logger.info(f"활성 클라이언트({remaining})가 있어 /shutdown 요청을 무시합니다.")
        return {"status": "ignored", "activeClients": remaining}
    _trigger_shutdown()
    return {"status": "shutting_down", "pid": os.getpid()}


def main():
    global uvicorn_server, stay_resident
    parser = argparse.ArgumentParser(description="Shared Local GPU STT Daemon")
    parser.add_argument("--host", default=os.environ.get("STT_DAEMON_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("STT_DAEMON_PORT", "7866")))
    parser.add_argument("--stay-resident", action="store_true")
    args = parser.parse_args()

    if args.stay_resident:
        stay_resident = True

    if not acquire_daemon_mutex(args.port):
        daemon_logger.info(f"포트 {args.port}용 공유 STT 데몬이 이미 실행 중이어서 종료합니다.")
        return

    try:
        detected_gpu = ensure_cuda_available()
        daemon_logger.info(f"CUDA GPU 확인 완료: {detected_gpu}")
    except RuntimeError as exc:
        daemon_logger.error(str(exc))
        release_daemon_mutex()
        sys.exit(1)

    daemon_logger.info(f"공유 STT 데몬 시작: http://{args.host}:{args.port}")
    uv_cfg = uvicorn.Config(
        app,
        host=args.host,
        port=args.port,
        log_config=None,
        access_log=False,
    )
    uvicorn_server = uvicorn.Server(uv_cfg)
    try:
        uvicorn_server.run()
    finally:
        release_daemon_mutex()


if __name__ == "__main__":
    main()
