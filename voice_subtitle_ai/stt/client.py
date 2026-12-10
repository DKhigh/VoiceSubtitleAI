import threading
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import requests

from ..core.config import BASE_DIR, DEFAULT_STT_DAEMON_URL
from ..core.logger import app_logger

DAEMON_SCRIPT = BASE_DIR / "stt_daemon" / "main.py"



# [VLLM_FASTPATH_ROUTING]
import os as _vllm_os
from voice_subtitle_ai.stt.vllm_client import VllmSttClient as _VllmSttClient
_VLLM_SINGLETON: _VllmSttClient | None = None

def _get_vllm_client_if_ready() -> _VllmSttClient | None:
    global _VLLM_SINGLETON
    mode = _vllm_os.environ.get('STT_BACKEND', 'auto').strip().lower()
    if mode == 'daemon':
        return None
    if _VLLM_SINGLETON is None:
        _VLLM_SINGLETON = _VllmSttClient()
    if mode == 'vllm' or _VLLM_SINGLETON.is_available():
        return _VLLM_SINGLETON
    return None

def _waveform_to_pcm16_bytes(waveform_np: np.ndarray) -> bytes:
    """16kHz float32 파형을 경량 raw PCM16 바이트로 변환한다."""
    if waveform_np is None or waveform_np.size == 0:
        return b"\x00" * 32
    arr = np.ascontiguousarray(waveform_np, dtype=np.float32)
    return (np.clip(arr, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()


def build_segments_from_words(
    word_items: list[dict[str, Any]],
    fallback_segments: list[tuple[float, float, str]],
) -> list[tuple[float, float, str]]:
    """단어 단위 타임스탬프를 문장·구간 단위 자막 블록으로 묶는다."""
    if not word_items:
        return fallback_segments

    segments: list[tuple[float, float, str]] = []
    current_words: list[str] = []
    seg_start: Optional[float] = None
    prev_end: Optional[float] = None

    for item in word_items:
        word_text = str(item.get("text", "")).strip()
        ts_pair = item.get("timestamp")
        if not word_text or not ts_pair or len(ts_pair) != 2:
            continue

        w_start = float(ts_pair[0])
        w_end = max(w_start + 0.05, float(ts_pair[1]))

        if seg_start is None:
            seg_start = w_start
            current_words = [word_text]
            prev_end = w_end
        else:
            gap_sec = w_start - float(prev_end)
            current_joined = " ".join(current_words)
            seg_dur = w_end - seg_start
            should_split = gap_sec >= 0.8 or len(current_joined) >= 35 or seg_dur >= 6.0
            if should_split:
                segments.append((seg_start, float(prev_end), current_joined))
                seg_start = w_start
                current_words = [word_text]
                prev_end = w_end
            else:
                current_words.append(word_text)
                prev_end = w_end

        if word_text.endswith((".", "?", "!")):
            segments.append((seg_start, float(prev_end), " ".join(current_words)))
            seg_start = None
            current_words = []
            prev_end = None

    if current_words and seg_start is not None and prev_end is not None:
        segments.append((seg_start, prev_end, " ".join(current_words)))

    return segments if segments else fallback_segments


class SttDaemonClient:
    """공유 GPU STT 데몬(127.0.0.1:7866)과 통신하는 클라이언트."""

    def __init__(self, base_url: str = DEFAULT_STT_DAEMON_URL, client_id: str = "voice_subtitle_ai"):
        self.base_url = str(base_url or DEFAULT_STT_DAEMON_URL).rstrip("/")
        self.client_id = client_id
        self._session_tls = threading.local()

    @property
    def session(self) -> requests.Session:
        sess = getattr(self._session_tls, 'session', None)
        if sess is None:
            sess = requests.Session()
            self._session_tls.session = sess
        return sess

    def set_base_url(self, base_url: str):
        self.base_url = str(base_url or DEFAULT_STT_DAEMON_URL).rstrip("/")

    def health(self, timeout: float = 1.5) -> Optional[dict[str, Any]]:
        _vllm = _get_vllm_client_if_ready()
        if _vllm is not None:
            return {'status': 'ok', 'backend': 'vllm', 'batchSize': _vllm.max_concurrency, 'activeModel': _vllm.served_model_name}
        try:
            resp = self.session.get(f"{self.base_url}/health", timeout=timeout)
            if resp.status_code == 200:
                return resp.json()
        except Exception:
            pass
        return None

    def ensure_running(self, wait_ready_sec: float = 120.0) -> dict[str, Any]:
        _vh = _vllm_health_if_ready()
        if _vh is not None:
            return _vh
        h = self.health()
        if h is None:
            if not DAEMON_SCRIPT.exists():
                raise RuntimeError(f"공유 STT 데몬 스크립트를 찾을 수 없습니다: {DAEMON_SCRIPT}")
            creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            app_logger.info("공유 STT 데몬이 실행 중이지 않아 백그라운드로 시작합니다.")
            subprocess.Popen(
                [sys.executable, str(DAEMON_SCRIPT)],
                cwd=str(BASE_DIR),
                creationflags=creation_flags,
            )

        deadline = time.monotonic() + wait_ready_sec
        last_err = ""
        while time.monotonic() < deadline:
            h = self.health(timeout=2.0)
            if h is not None:
                if h.get("ready"):
                    self.register()
                    return h
                if h.get("status") == "error":
                    last_err = str(h.get("errorMessage") or "GPU 모델 로드 오류")
                    raise RuntimeError(last_err)
            time.sleep(0.35)
        raise RuntimeError(last_err or "공유 STT 데몬 준비 대기 시간이 초과되었습니다.")

    def register(self) -> bool:
        try:
            resp = self.session.post(
                f"{self.base_url}/v1/clients/register",
                json={"client_id": self.client_id, "pid": os.getpid()},
                timeout=2.0,
            )
            return resp.status_code == 200
        except Exception:
            return False

    def unregister(self) -> bool:
        try:
            resp = self.session.post(
                f"{self.base_url}/v1/clients/unregister",
                json={"client_id": self.client_id, "pid": os.getpid()},
                timeout=2.0,
            )
            return resp.status_code == 200
        except Exception:
            return False

    def switch_model(self, model_id: str, timeout: float = 180.0) -> dict[str, Any]:
        self.ensure_running(wait_ready_sec=60.0)
        resp = self.session.post(
            f"{self.base_url}/v1/admin/switch-model",
            json={"model_id": model_id},
            timeout=timeout,
        )
        if resp.status_code != 200:
            raise RuntimeError(resp.text or f"모델 변경 실패 (HTTP {resp.status_code})")
        return resp.json()

    def transcribe_chunk(
        self,
        waveform_np: np.ndarray,
        language: str = "ko",
        transcript_mode: str = "clean",
        return_alignment: bool = True,
        timeout: float = 120.0,
    ) -> dict[str, Any]:
        pcm_bytes = _waveform_to_pcm16_bytes(waveform_np)

        params = {
            "profile": "subtitle",
            "language": language,
            "transcript_mode": transcript_mode,
            "format": "pcm16",
            "return_alignment": "true" if return_alignment else "false",
        }

        for attempt in range(2):
            try:
                resp = self.session.post(
                    f"{self.base_url}/v1/transcribe",
                    params=params,
                    data=pcm_bytes,
                    headers={"Content-Type": "application/octet-stream"},
                    timeout=timeout,
                )
                if resp.status_code == 503 and attempt == 0:
                    self.ensure_running(wait_ready_sec=90.0)
                    continue
                if resp.status_code != 200:
                    detail = ""
                    try:
                        detail = resp.json().get("detail", "")
                    except Exception:
                        detail = resp.text
                    raise RuntimeError(detail or f"STT 데몬 오류 (HTTP {resp.status_code})")
                return resp.json()
            except (requests.ConnectionError, requests.Timeout):
                if attempt == 0:
                    app_logger.warning("STT 데몬 연결 끊김 감지 — 자동 재기동 후 재시도합니다.")
                    self.ensure_running(wait_ready_sec=90.0)
                    continue
                raise
        raise RuntimeError("STT 데몬 추론 요청에 실패했습니다.")

    def transcribe_batch(
        self,
        waveforms: list[np.ndarray],
        language: str = "ko",
        transcript_mode: str = "clean",
        return_alignment: bool = True,
        timeout: float = 180.0,
    ) -> dict[str, Any]:
        _vllm = _get_vllm_client_if_ready()
        if _vllm is not None:
            _vllm_items = _vllm.transcribe_batch(waveforms, language=language, word_timestamps=True)  # [VLLM_DICT_RETURN_FIX]
            return {
                'status': 'ok',
                'ok': True,
                'backend': 'vllm',
                'model': getattr(_vllm, 'served_model_name', 'cohere'),
                'results': _vllm_items,
                'items': _vllm_items,
                'texts': [x.get('text', '') if isinstance(x, dict) else str(x) for x in _vllm_items],
            }
        if not waveforms:
            return {"items": [], "audio_sec": 0.0, "elapsed_sec": 0.0}

        params = {
            "profile": "subtitle",
            "language": language,
            "transcript_mode": transcript_mode,
            "format": "pcm16",
            "return_alignment": "true" if return_alignment else "false",
        }
        files = [
            ("files", (f"chunk_{i}.pcm", _waveform_to_pcm16_bytes(w), "application/octet-stream"))
            for i, w in enumerate(waveforms)
        ]

        for attempt in range(2):
            try:
                resp = self.session.post(
                    f"{self.base_url}/v1/transcribe-batch",
                    params=params,
                    files=files,
                    timeout=timeout,
                )
                if resp.status_code == 503 and attempt == 0:
                    self.ensure_running(wait_ready_sec=90.0)
                    continue
                if resp.status_code != 200:
                    detail = ""
                    try:
                        detail = resp.json().get("detail", "")
                    except Exception:
                        detail = resp.text
                    raise RuntimeError(detail or f"STT 데몬 배치 오류 (HTTP {resp.status_code})")
                return resp.json()
            except (requests.ConnectionError, requests.Timeout):
                if attempt == 0:
                    app_logger.warning("STT 데몬 연결 끊김 감지 — 자동 재기동 후 배치 재시도합니다.")
                    self.ensure_running(wait_ready_sec=90.0)
                    continue
                raise
        raise RuntimeError("STT 데몬 배치 추론 요청에 실패했습니다.")


# [VLLM_ENSURE_RUNNING_BYPASS]
def _vllm_health_if_ready(timeout: float = 1.5):
    import os as _os
    import urllib.request as _ur
    url = (_os.environ.get("VLLM_STT_URL") or "http://127.0.0.1:8000").rstrip("/") + "/health"
    try:
        with _ur.urlopen(url, timeout=timeout) as _resp:
            if _resp.status == 200:
                return {
                    "status": "ok",
                    "ready": True,
                    "backend": "vllm",
                    "device": "cuda",
                    "batchSize": int(_os.environ.get("VLLM_CONCURRENCY") or 16),
                    "activeModel": _os.environ.get("VLLM_SERVED_MODEL") or "cohere",
                    "model": _os.environ.get("VLLM_SERVED_MODEL") or "cohere",
                }
    except Exception:
        return None
    return None
