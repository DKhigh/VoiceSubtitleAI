"""vLLM 전용 STT 클라이언트 (구버전 로컬 PyTorch stt_daemon 폴백 완전 제거)."""

from __future__ import annotations

import os
import re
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


_CLOSING_WRAPPER_CHARS = "\"'”’)]}」』>"
_ABBREV_RE = re.compile(r"^(?:Mr|Mrs|Ms|Dr|Prof|Jr|Sr|St|vs|etc|e\.g|i\.e)\.$", re.IGNORECASE)
_DECIMAL_OR_INDEX_RE = re.compile(r"^(?:\d+\.\d+|\d+\.)$")

# 마침표 없이 끝나는 한국어 구어체 종결 어미 (명사 '중요/필요/개요' 등 오인 방지)
_KOREAN_TERMINAL_ENDINGS = (
    "습니다", "입니다", "합니다", "됩니다", "겠습니다", "었습니다", "았습니다", "였습니다",
    "했어요", "됐어요", "였어요", "았어요", "었어요", "겠어요", "거든요", "잖아요",
    "더라고요", "더라구요", "는데요", "네요", "군요", "까요", "나요", "세요", "셔요",
    "해요", "돼요", "봐요", "줘요", "와요", "가요", "에요", "예요", "고요", "구요",
    "래요", "대요", "재요", "죠", "니다", "답니다", "랍니다",
    "한다", "된다", "있다", "없다", "이다", "였다", "했다", "됐다", "같다", "싶다",
    "겠다", "었다", "았다", "는다",
)


def _strip_closing_wrappers(token: str) -> str:
    return (token or "").strip().rstrip(_CLOSING_WRAPPER_CHARS)


def _is_sentence_end_token(token: str) -> bool:
    """토큰이 실제 문장 종결 부호(. ? ! …)로 끝나는지 판별한다."""
    cleaned = _strip_closing_wrappers(token)
    if not cleaned:
        return False
    if cleaned.endswith(("?", "!", "…")):
        return True
    if cleaned.endswith("."):
        if _DECIMAL_OR_INDEX_RE.match(cleaned) or _ABBREV_RE.match(cleaned):
            return False
        return True
    return False


def _is_korean_terminal_ending(text: str) -> bool:
    """마침표가 생략된 한국어 구어 문장이 종결 어미로 끝났는지 판별한다."""
    cleaned = _strip_closing_wrappers(text).rstrip(".,?!…~ ")
    if not cleaned:
        return False
    last_word = cleaned.split()[-1]
    if len(last_word) < 2:
        return False
    return any(last_word.endswith(ending) for ending in _KOREAN_TERMINAL_ENDINGS)


def _is_sentence_complete(text: str) -> bool:
    cleaned = (text or "").strip()
    if not cleaned:
        return False
    last_token = cleaned.split()[-1]
    return _is_sentence_end_token(last_token) or _is_korean_terminal_ending(cleaned)


def build_segments_from_words(
    word_items: list[dict[str, Any]],
    fallback_segments: list[tuple[float, float, str]],
) -> list[tuple[float, float, str]]:
    """단어 타임스탬프를 문장 단위 자막으로 묶는다 (타임라인 정확도 유지, 문장 중간 강제 개행 최소화)."""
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
            prev_word = current_words[-1]
            seg_dur = w_end - seg_start

            # 1) 긴 침묵(1.8초+)은 화제/문장 전환으로 분리
            long_pause = gap_sec >= 1.8
            # 2) 문장부호가 없는 긴 발화는 자연스러운 절/어미 경계(쉼표·종결어미·0.6초 호흡)에서 우선 분리
            soft_break = (
                (len(current_joined) >= 85 or seg_dur >= 14.0)
                and (
                    prev_word.endswith(",")
                    or _is_korean_terminal_ending(prev_word)
                    or gap_sec >= 0.6
                )
            )
            # 3) 극단적 무휴지 연속 발화 안전 상한선 (타임라인 가독성 보호)
            hard_cap = len(current_joined) >= 150 or seg_dur >= 22.0

            if long_pause or soft_break or hard_cap:
                segments.append((seg_start, float(prev_end), current_joined))
                seg_start = w_start
                current_words = [word_text]
                prev_end = w_end
            else:
                current_words.append(word_text)
                prev_end = w_end

        if _is_sentence_end_token(word_text):
            segments.append((seg_start, float(prev_end), " ".join(current_words)))
            seg_start = None
            current_words = []
            prev_end = None

    if current_words and seg_start is not None and prev_end is not None:
        segments.append((seg_start, prev_end, " ".join(current_words)))

    return segments if segments else fallback_segments


def merge_segments_by_sentence(
    segments: list[dict[str, Any]],
    max_gap_sec: float = 1.8,
    max_chars: int = 150,
    max_duration_sec: float = 22.0,
) -> list[dict[str, Any]]:
    """문장이 끝나지 않은 채 끊긴 인접 자막 세그먼트를 문장 단위로 병합한다 (시작 타임라인 유지)."""
    if not segments:
        return []

    merged: list[dict[str, Any]] = []
    for raw_seg in segments:
        seg = dict(raw_seg)
        if not merged:
            merged.append(seg)
            continue

        prev = merged[-1]
        same_stream = (
            int(prev.get("track_index", 0)) == int(seg.get("track_index", 0))
            and str(prev.get("speaker_label") or "") == str(seg.get("speaker_label") or "")
        )
        no_hallu = not int(prev.get("is_hallucination", 0)) and not int(seg.get("is_hallucination", 0))
        prev_edited = str(prev.get("edited_text") or "").strip()
        next_edited = str(seg.get("edited_text") or "").strip()
        gap_sec = float(seg.get("start_sec", 0.0)) - float(prev.get("end_sec", 0.0))
        combined_len = len(prev_edited) + 1 + len(next_edited)
        combined_dur = float(seg.get("end_sec", 0.0)) - float(prev.get("start_sec", 0.0))

        should_merge = (
            same_stream
            and no_hallu
            and bool(prev_edited)
            and bool(next_edited)
            and not _is_sentence_complete(prev_edited)
            and gap_sec <= max_gap_sec
            and combined_len <= max_chars
            and combined_dur <= max_duration_sec
        )

        if should_merge:
            prev["end_sec"] = round(max(float(prev["end_sec"]), float(seg["end_sec"])), 3)
            prev_raw = str(prev.get("raw_text") or prev_edited).strip()
            next_raw = str(seg.get("raw_text") or next_edited).strip()
            prev["raw_text"] = f"{prev_raw} {next_raw}".strip()
            prev["edited_text"] = f"{prev_edited} {next_edited}".strip()
            if prev.get("edit_source") == "stt" and seg.get("edit_source") != "stt":
                prev["edit_source"] = seg.get("edit_source")
        else:
            merged.append(seg)

    for idx, seg in enumerate(merged, start=1):
        seg["seq_index"] = idx
    return merged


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
