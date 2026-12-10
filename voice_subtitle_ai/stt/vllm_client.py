"""OpenAI-compatible vLLM Cohere Transcribe 2.0 high-concurrency client."""

from __future__ import annotations

import io
import logging
import os
import threading
import time
import wave
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Optional

import numpy as np
import requests

logger = logging.getLogger(__name__)


def waveform_to_wav_bytes(waveform: np.ndarray, sample_rate: int = 16000) -> bytes:
    """Convert float32 [-1, 1] or int16 mono numpy array to in-memory 16kHz PCM16 WAV."""
    arr = np.asarray(waveform)
    if arr.ndim > 1:
        arr = arr.mean(axis=-1)
    if arr.dtype != np.int16:
        arr = np.clip(arr, -1.0, 1.0)
        arr = (arr * 32767.0).astype(np.int16)

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(arr.tobytes())
    return buf.getvalue()


class VllmSttClient:
    """Concurrent HTTP client for CohereLabs/cohere-transcribe-2.0-vllm."""

    def __init__(
        self,
        base_url: Optional[str] = None,
        served_model_name: str = "cohere",
        max_concurrency: Optional[int] = None,
        timeout_sec: float = 120.0,
    ) -> None:
        self.base_url = (
            base_url
            or os.environ.get("VLLM_STT_URL")
            or "http://127.0.0.1:8000"
        ).rstrip("/")
        self.served_model_name = os.environ.get("VLLM_SERVED_MODEL", served_model_name)
        self.max_concurrency = int(
            max_concurrency
            or os.environ.get("VLLM_CONCURRENCY")
            or 16
        )
        self.timeout_sec = timeout_sec
        self._tls = threading.local()
        self._health_cache_ts: float = 0.0
        self._health_cache_ok: bool = False

    @property
    def session(self) -> requests.Session:
        sess = getattr(self._tls, "session", None)
        if sess is None:
            sess = requests.Session()
            adapter = requests.adapters.HTTPAdapter(
                pool_connections=max(16, self.max_concurrency),
                pool_maxsize=max(32, self.max_concurrency * 2),
                max_retries=1,
            )
            sess.mount("http://", adapter)
            sess.mount("https://", adapter)
            self._tls.session = sess
        return sess

    def is_available(self, cache_ttl_sec: float = 5.0) -> bool:
        now = time.monotonic()
        if now - self._health_cache_ts < cache_ttl_sec:
            return self._health_cache_ok
        try:
            r = self.session.get(f"{self.base_url}/health", timeout=1.5)
            ok = r.status_code == 200
        except Exception:
            ok = False
        self._health_cache_ts = now
        self._health_cache_ok = ok
        return ok

    def transcribe_one(
        self,
        waveform: np.ndarray,
        language: str = "ko",
        word_timestamps: bool = True,
        sample_rate: int = 16000,
    ) -> dict[str, Any]:
        wav_bytes = waveform_to_wav_bytes(waveform, sample_rate=sample_rate)
        data: list[tuple[str, str]] = [
            ("model", self.served_model_name),
        ]
        if language and language.lower() != "auto":
            data.append(("language", language))
        if word_timestamps:
            data.append(("response_format", "verbose_json"))
            data.append(("timestamp_granularities[]", "word"))
        else:
            data.append(("response_format", "json"))

        files = {"file": ("chunk.wav", wav_bytes, "audio/wav")}
        resp = self.session.post(
            f"{self.base_url}/v1/audio/transcriptions",
            data=data,
            files=files,
            timeout=self.timeout_sec,
        )
        resp.raise_for_status()
        payload = resp.json()
        text = (payload.get("text") or "").strip()
        raw_words = payload.get("words") or []
        words = []
        for w in raw_words:
            if not isinstance(w, dict):
                continue
            token = str(w.get("word") or w.get("text") or "").strip()
            if not token:
                continue
            words.append(
                {
                    "text": token,
                    "word": token,
                    "start": float(w.get("start", 0.0)),
                    "end": float(w.get("end", 0.0)),
                }
            )
        return {
            "text": text,
            "words": words,
            "language": payload.get("language") or language or "ko",
            "backend": "vllm",
        }

    def transcribe_batch(
        self,
        waveforms: list[np.ndarray],
        language: str = "ko",
        word_timestamps: bool = True,
        sample_rate: int = 16000,
    ) -> list[dict[str, Any]]:
        """Dispatch all chunks concurrently to saturate vLLM Continuous Batching."""
        if not waveforms:
            return []

        t0 = time.perf_counter()
        total_audio_sec = sum(float(np.asarray(w).shape[0]) for w in waveforms) / float(sample_rate)
        workers = min(self.max_concurrency, len(waveforms))
        results: list[Optional[dict[str, Any]]] = [None] * len(waveforms)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            fut_map = {
                pool.submit(
                    self.transcribe_one,
                    wf,
                    language,
                    word_timestamps,
                    sample_rate,
                ): idx
                for idx, wf in enumerate(waveforms)
            }
            for fut in as_completed(fut_map):
                idx = fut_map[fut]
                results[idx] = fut.result()

        elapsed = max(1e-6, time.perf_counter() - t0)
        xrt = total_audio_sec / elapsed
        logger.info(
            "[vLLM-PERF] chunks=%d audio=%.1fs elapsed=%.2fs speed=%.1fx concurrency=%d",
            len(waveforms),
            total_audio_sec,
            elapsed,
            xrt,
            workers,
        )
        if total_audio_sec >= 60.0 and xrt < 60.0:
            logger.warning(
                "[PERF WARNING] vLLM 처리 속도 저하 감지: %.1fx (기대치 >= 60x, concurrency=%d)",
                xrt,
                workers,
            )
        return [r for r in results if r is not None]
