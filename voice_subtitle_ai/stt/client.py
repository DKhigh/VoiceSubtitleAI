"""vLLM 전용 STT 클라이언트 (구버전 로컬 PyTorch stt_daemon 폴백 완전 제거)."""

from __future__ import annotations

import os
from typing import Any, Optional

import numpy as np

from ..core.config import DEFAULT_STT_DAEMON_URL
from ..core.logger import app_logger
from .vllm_client import VllmSttClient

_VLLM_SINGLETON: Optional[VllmSttClient] = None


def _get_vllm_client() -> VllmSttClient:
    global _VLLM_SINGLETON
    if _VLLM_SINGLETON is None:
        _VLLM_SINGLETON = VllmSttClient()
    return _VLLM_SINGLETON


def _vllm_offline_error(base_url: str) -> RuntimeError:
    return RuntimeError(
        f"vLLM 서버({base_url})에 연결할 수 없습니다. "
        "Docker Desktop과 vLLM 컨테이너(cohere-asr-vllm) 상태를 확인한 뒤 실행.bat으로 다시 시작해 주세요."
    )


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
    """vLLM(Cohere Transcribe 2.0) 전용 STT 클라이언트. 구버전 데몬 폴백을 허용하지 않는다."""

    def __init__(self, base_url: str = DEFAULT_STT_DAEMON_URL, client_id: str = "voice_subtitle_ai"):
        self.base_url = str(os.environ.get("VLLM_STT_URL") or "http://127.0.0.1:8000").rstrip("/")
        self.client_id = client_id

    def set_base_url(self, base_url: str):
        # 구버전 포트(7866) 설정값이 들어와도 vLLM 엔드포인트(8000)를 유지한다.
        url = str(base_url or "").strip().rstrip("/")
        if url and ":7866" not in url:
            self.base_url = url
            _get_vllm_client().base_url = url

    def health(self, timeout: float = 1.5) -> Optional[dict[str, Any]]:
        vllm = _get_vllm_client()
        if vllm.is_available(cache_ttl_sec=2.0):
            return {
                "status": "ok",
                "ready": True,
                "backend": "vllm",
                "device": "cuda",
                "batchSize": vllm.max_concurrency,
                "activeModel": vllm.served_model_name,
                "modelId": "CohereLabs/cohere-transcribe-2.0-vllm",
                "model": vllm.served_model_name,
            }
        return None

    def ensure_running(self, wait_ready_sec: float = 120.0) -> dict[str, Any]:
        h = self.health()
        if h is not None:
            return h
        vllm = _get_vllm_client()
        err = _vllm_offline_error(vllm.base_url)
        app_logger.error(str(err))
        raise err

    def register(self) -> bool:
        return self.health() is not None

    def unregister(self) -> bool:
        return True

    def switch_model(self, model_id: str, timeout: float = 180.0) -> dict[str, Any]:
        raise RuntimeError(
            "vLLM 전용 모드에서는 런타임 모델 핫스왑 대신 vllm_server/start_vllm.ps1 -Model 2b|nano 로 컨테이너를 재시작해 주세요."
        )

    def transcribe_chunk(
        self,
        waveform_np: np.ndarray,
        language: str = "ko",
        transcript_mode: str = "clean",
        return_alignment: bool = True,
        timeout: float = 120.0,
    ) -> dict[str, Any]:
        vllm = _get_vllm_client()
        if not vllm.is_available(cache_ttl_sec=2.0):
            raise _vllm_offline_error(vllm.base_url)
        return vllm.transcribe_one(waveform_np, language=language, word_timestamps=bool(return_alignment))

    def transcribe_batch(
        self,
        waveforms: list[np.ndarray],
        language: str = "ko",
        transcript_mode: str = "clean",
        return_alignment: bool = True,
        timeout: float = 180.0,
    ) -> dict[str, Any]:
        vllm = _get_vllm_client()
        if not vllm.is_available(cache_ttl_sec=2.0):
            raise _vllm_offline_error(vllm.base_url)
        vllm_items = vllm.transcribe_batch(
            waveforms,
            language=language,
            word_timestamps=bool(return_alignment),
        )
        return {
            "status": "ok",
            "ok": True,
            "backend": "vllm",
            "model": vllm.served_model_name,
            "results": vllm_items,
            "items": vllm_items,
            "texts": [x.get("text", "") if isinstance(x, dict) else str(x) for x in vllm_items],
        }
