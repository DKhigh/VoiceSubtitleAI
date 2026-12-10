import io
import json
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from math import gcd
from pathlib import Path
from typing import Any, Optional

import numpy as np
import requests
import soundfile as sf
from scipy.signal import resample_poly

from ..core.config import DATA_DIR, OUTPUT_DIR
from ..core.logger import app_logger

EVAL_CACHE_DIR = DATA_DIR / "eval_cache"
EVAL_CUSTOM_DIR = DATA_DIR / "eval_custom"
EVAL_REPORTS_DIR = DATA_DIR / "eval_reports"
EVAL_STATE_PATH = EVAL_CACHE_DIR / "eval_state.json"
STT_CACHE_PATH = EVAL_CACHE_DIR / "stt_cache.json"

HF_VIEWER_ROWS_URL = "https://datasets-server.huggingface.co/rows"

WILDBENCH_TARGET_DOMAINS = {
    "tech_gaming_and_health",
    "creator_vlog",
    "entertainment_commentary",
    "audio_hardware_review",
    "podcast_interview",
    "conversational_2spk",
}

DATASET_SPECS = {
    "wildbench_creator": {
        "label": "실전 게임·유튜브·IT (Wildbench)",
        "kind": "hf_audio",
        "hf_dataset": "minpeter/koasr-wildbench",
        "hf_config": "wildbench_v1",
        "hf_split": "test",
        "total_approx": 127,
    },
    "ksponspeech_talk": {
        "label": "일상 구어체·발음 흘림 (KsponSpeech)",
        "kind": "hf_audio",
        "hf_dataset": "jubang0219/KsponSpeech",
        "hf_config": "default",
        "hf_split": "eval_clean",
        "total_approx": 3000,
    },
    "my_golden": {
        "label": "내 게임·밈 정답 기준셋",
        "kind": "local_golden",
        "total_approx": 528,
    },
}


@dataclass
class EvalSample:
    dataset_key: str
    sample_id: str
    group_key: str
    domain_tag: str
    ref_text: str
    audio_path: Optional[Path] = None
    cached_raw_stt: Optional[str] = None


def ensure_eval_dirs():
    EVAL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    EVAL_CUSTOM_DIR.mkdir(parents=True, exist_ok=True)
    EVAL_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (EVAL_REPORTS_DIR / "history").mkdir(parents=True, exist_ok=True)


def load_eval_state() -> dict[str, Any]:
    ensure_eval_dirs()
    if EVAL_STATE_PATH.exists():
        try:
            data = json.loads(EVAL_STATE_PATH.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except Exception:
            pass
    return {"offsets": {"wildbench_creator": 0, "ksponspeech_talk": 0}}


def save_eval_state(state: dict[str, Any]):
    ensure_eval_dirs()
    EVAL_STATE_PATH.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


class SttResultCache:
    """공개 오디오 STT 원문 결과를 모델·샘플별로 캐시해 후처리 재평가를 0.1초 내에 끝낸다."""

    def __init__(self, cache_path: Path = STT_CACHE_PATH):
        self.cache_path = cache_path
        self._data: dict[str, str] = {}
        self._dirty = False
        if self.cache_path.exists():
            try:
                loaded = json.loads(self.cache_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    self._data = {str(k): str(v) for k, v in loaded.items()}
            except Exception:
                self._data = {}

    def make_key(self, dataset_key: str, sample_id: str, model_id: str) -> str:
        return f"{dataset_key}:{sample_id}:{model_id}"

    def get(self, dataset_key: str, sample_id: str, model_id: str) -> Optional[str]:
        return self._data.get(self.make_key(dataset_key, sample_id, model_id))

    def set(self, dataset_key: str, sample_id: str, model_id: str, text: str):
        self._data[self.make_key(dataset_key, sample_id, model_id)] = str(text or "")
        self._dirty = True

    def save(self):
        if not self._dirty:
            return
        ensure_eval_dirs()
        self.cache_path.write_text(json.dumps(self._data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        self._dirty = False


def decode_audio_to_16k(audio_path: Path) -> np.ndarray:
    """캐시된 오디오 파일을 16kHz 모노 float32 numpy 배열로 디코딩한다."""
    try:
        wav_np, sr = sf.read(str(audio_path), dtype="float32")
    except Exception:
        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            raise
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_wav:
            tmp_p = Path(tmp_wav.name)
        try:
            subprocess.run(
                [ffmpeg_bin, "-y", "-loglevel", "error", "-i", str(audio_path), "-ac", "1", "-ar", "16000", str(tmp_p)],
                check=True,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            wav_np, sr = sf.read(str(tmp_p), dtype="float32")
        finally:
            tmp_p.unlink(missing_ok=True)

    if wav_np.ndim > 1:
        wav_np = wav_np.mean(axis=1)
    wav_np = np.ascontiguousarray(wav_np, dtype=np.float32)
    if int(sr) != 16000 and wav_np.size > 0:
        g = gcd(int(sr), 16000)
        wav_np = resample_poly(wav_np, 16000 // g, int(sr) // g).astype(np.float32)
    return wav_np


def _download_audio_file(url: str, dest_path: Path) -> Path:
    if dest_path.exists() and dest_path.stat().st_size > 128:
        return dest_path
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        try:
            resp = requests.get(url, timeout=30)
            resp.raise_for_status()
            dest_path.write_bytes(resp.content)
            return dest_path
        except Exception as exc:
            if attempt == 2:
                raise RuntimeError(f"오디오 다운로드 실패({url}): {exc}") from exc
            time.sleep(0.8 * (attempt + 1))
    return dest_path


def _hf_get_rows(dataset: str, config: str, split: str, offset: int, length: int) -> dict[str, Any]:
    for attempt in range(3):
        try:
            r = requests.get(
                HF_VIEWER_ROWS_URL,
                params={"dataset": dataset, "config": config, "split": split, "offset": offset, "length": length},
                timeout=25,
            )
            r.raise_for_status()
            return r.json()
        except Exception as exc:
            if attempt == 2:
                raise RuntimeError(f"Hugging Face 데이터 조회 실패({dataset}): {exc}") from exc
            time.sleep(1.0 * (attempt + 1))
    return {}


def _ensure_wildbench_index() -> list[dict[str, Any]]:
    """minpeter/koasr-wildbench 중 비속음·비열화 한국어 게임·유튜브·대화 클립만 필터해 캐시한다."""
    ensure_eval_dirs()
    idx_path = EVAL_CACHE_DIR / "wildbench_creator_index_v2.json"
    if idx_path.exists():
        try:
            cached = json.loads(idx_path.read_text(encoding="utf-8"))
            if isinstance(cached, list) and len(cached) >= 30:
                return cached
        except Exception:
            pass

    all_filtered: list[dict[str, Any]] = []
    for off in (0, 100, 200):
        payload = _hf_get_rows("minpeter/koasr-wildbench", "wildbench_v1", "test", off, 100)
        for item in payload.get("rows") or []:
            row = item.get("row") or {}
            dom = str(row.get("domain") or "").strip()
            if dom not in WILDBENCH_TARGET_DOMAINS:
                continue
            if str(row.get("degradations_json") or "").strip():
                continue
            ref_txt = str(row.get("text") or "").strip()
            if not ref_txt or (ref_txt.startswith("(") and ref_txt.endswith(")")):
                continue
            audio_list = row.get("audio") or []
            src_url = audio_list[0].get("src") if (isinstance(audio_list, list) and audio_list) else ""
            if not src_url:
                continue
            all_filtered.append(
                {
                    "row_idx": int(item.get("row_idx", 0)),
                    "id": str(row.get("id") or f"wb_{item.get('row_idx', 0)}"),
                    "domain": dom,
                    "source_group": str(row.get("source_group") or row.get("id") or dom),
                    "ref_text": ref_txt,
                    "audio_url": src_url,
                    "ext": ".flac" if "flac" in str(audio_list[0].get("type", "")).lower() else ".wav",
                }
            )
    idx_path.write_text(json.dumps(all_filtered, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return all_filtered


def fetch_wildbench_creator(count: int = 25, offset: int = 0, download_audio: bool = True) -> list[EvalSample]:
    idx_items = _ensure_wildbench_index()
    if not idx_items:
        return []
    total = len(idx_items)
    start = offset % total
    chosen = [idx_items[(start + i) % total] for i in range(min(count, total))]

    audio_dir = EVAL_CACHE_DIR / "wildbench_creator"
    samples: list[EvalSample] = []
    for item in chosen:
        sample_id = item["id"]
        audio_p = audio_dir / f"{sample_id}{item.get('ext', '.wav')}"
        if download_audio:
            try:
                _download_audio_file(item["audio_url"], audio_p)
            except Exception as exc:
                app_logger.warning(f"Wildbench 오디오 다운로드 건너뜀({sample_id}): {exc}")
                continue
        samples.append(
            EvalSample(
                dataset_key="wildbench_creator",
                sample_id=sample_id,
                group_key=f"wb:{item['source_group']}",
                domain_tag=item["domain"],
                ref_text=item["ref_text"],
                audio_path=audio_p if audio_p.exists() else None,
            )
        )
    return samples


def fetch_ksponspeech_talk(count: int = 25, offset: int = 0, download_audio: bool = True) -> list[EvalSample]:
    ensure_eval_dirs()
    index_cache_path = EVAL_CACHE_DIR / "ksponspeech_talk_rows.json"
    cached_rows: dict[str, dict[str, Any]] = {}
    if index_cache_path.exists():
        try:
            loaded = json.loads(index_cache_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                cached_rows = loaded
        except Exception:
            cached_rows = {}

    start = max(0, int(offset)) % 3000
    needed_indices = [(start + i) % 3000 for i in range(min(count, 200))]
    missing = [idx for idx in needed_indices if str(idx) not in cached_rows]

    if missing:
        # 연속 구간 단위로 묶어 최소화해 API 호출
        chunk_start = missing[0]
        fetch_len = min(100, max(count, missing[-1] - chunk_start + 1)) if missing[-1] >= chunk_start else 100
        payload = _hf_get_rows("jubang0219/KsponSpeech", "default", "eval_clean", chunk_start, fetch_len)
        for item in payload.get("rows") or []:
            r_idx = str(item.get("row_idx", ""))
            row = item.get("row") or {}
            ref_txt = str(row.get("orthographic_transcription") or row.get("transcription") or "").strip()
            audio_list = row.get("audio") or []
            src_url = audio_list[0].get("src") if (isinstance(audio_list, list) and audio_list) else ""
            if r_idx and ref_txt and src_url:
                cached_rows[r_idx] = {"ref_text": ref_txt, "audio_url": src_url}
        index_cache_path.write_text(json.dumps(cached_rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    audio_dir = EVAL_CACHE_DIR / "ksponspeech_talk"
    samples: list[EvalSample] = []
    for idx in needed_indices:
        meta = cached_rows.get(str(idx))
        if not meta:
            continue
        sample_id = f"kspon_{idx}"
        audio_p = audio_dir / f"{sample_id}.wav"
        if download_audio:
            try:
                _download_audio_file(meta["audio_url"], audio_p)
            except Exception as exc:
                app_logger.warning(f"KsponSpeech 오디오 다운로드 건너뜀({sample_id}): {exc}")
                continue
        samples.append(
            EvalSample(
                dataset_key="ksponspeech_talk",
                sample_id=sample_id,
                group_key=f"kspon:{idx}",
                domain_tag="spontaneous_colloquial",
                ref_text=meta["ref_text"],
                audio_path=audio_p if audio_p.exists() else None,
            )
        )
    return samples


def _parse_timed_lines(path: Path) -> list[tuple[int, str]]:
    rows: list[tuple[int, str]] = []
    if not path.exists():
        return rows
    for ln in path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^\[(\d+):(\d{2}):(\d{2})\]\s*(.+)$", ln.strip())
        if m:
            h, mn, s, body = m.groups()
            sec = int(h) * 3600 + int(mn) * 60 + int(s)
            clean_body = body.strip()
            if clean_body:
                rows.append((sec, clean_body))
    return rows


def load_my_golden_samples() -> list[EvalSample]:
    """사용자 등록 골든 JSON(및 미등록 시 기본 녹음1 쌍)을 로드한다."""
    ensure_eval_dirs()
    samples: list[EvalSample] = []

    custom_jsons = sorted(EVAL_CUSTOM_DIR.glob("*.json"))
    for json_p in custom_jsons:
        try:
            obj = json.loads(json_p.read_text(encoding="utf-8"))
            grp_name = str(obj.get("name") or json_p.stem)
            for idx, pair in enumerate(obj.get("pairs") or [], start=1):
                raw_t = str(pair.get("raw_stt") or "").strip()
                ref_t = str(pair.get("ref_text") or "").strip()
                if raw_t and ref_t:
                    samples.append(
                        EvalSample(
                            dataset_key="my_golden",
                            sample_id=f"{json_p.stem}_{idx}",
                            group_key=f"golden:{json_p.stem}",
                            domain_tag=grp_name,
                            ref_text=ref_t,
                            cached_raw_stt=raw_t,
                        )
                    )
        except Exception as exc:
            app_logger.warning(f"사용자 골든셋 읽기 실패({json_p}): {exc}")

    if not samples:
        raw_path = OUTPUT_DIR / "녹음1_raw.txt"
        ref_path = OUTPUT_DIR / "3.txt"
        if raw_path.exists() and ref_path.exists():
            raw_rows = _parse_timed_lines(raw_path)
            ref_rows = _parse_timed_lines(ref_path)
            ref_by_sec: dict[int, list[str]] = {}
            for sec, txt in ref_rows:
                ref_by_sec.setdefault(sec, []).append(txt)
            for idx, (sec, raw_body) in enumerate(raw_rows, start=1):
                cands = ref_by_sec.get(sec)
                if cands:
                    ref_body = cands.pop(0)
                    samples.append(
                        EvalSample(
                            dataset_key="my_golden",
                            sample_id=f"rec1_{idx}",
                            group_key="golden:rec1",
                            domain_tag="helldivers2_ai_meme",
                            ref_text=ref_body,
                            cached_raw_stt=raw_body,
                        )
                    )
    return samples


def fetch_dataset_samples(
    dataset_key: str,
    count: int = 25,
    offset: int = 0,
    download_audio: bool = True,
) -> list[EvalSample]:
    if dataset_key == "wildbench_creator":
        return fetch_wildbench_creator(count=count, offset=offset, download_audio=download_audio)
    if dataset_key == "ksponspeech_talk":
        return fetch_ksponspeech_talk(count=count, offset=offset, download_audio=download_audio)
    if dataset_key == "my_golden":
        return load_my_golden_samples()
    return []
