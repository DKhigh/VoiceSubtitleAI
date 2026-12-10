import gc
import io
import itertools
import queue
import threading
import time
from dataclasses import dataclass, field
from math import gcd
from typing import Any, Optional

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, BitsAndBytesConfig

from .profile_ptt import PttVocabManager
from .schemas import DEFAULT_MODEL_ID, MODEL_CATALOG, get_batch_size_for_model, get_model_info



# [BSOD_SAFE_LIMITS_APPLIED]
import os as _bsod_os
import time as _bsod_time
def _apply_bsod_safety_limits() -> None:
    try:
        import torch as _bsod_torch
        _bsod_torch.set_num_threads(min(4, _bsod_os.cpu_count() or 4))
        if _bsod_torch.cuda.is_available():
            _bsod_torch.cuda.set_per_process_memory_fraction(0.80, 0)
    except Exception:
        pass
_apply_bsod_safety_limits()

def ensure_cuda_available() -> str:
    if not torch.cuda.is_available():
        raise RuntimeError(
            "NVIDIA CUDA GPU를 사용할 수 없습니다. 그래픽 드라이버와 PyTorch CUDA 환경을 확인해 주세요."
        )
    return torch.cuda.get_device_name(0)


def decode_audio_bytes(raw_bytes: bytes, content_type: str = "", audio_format: str = "") -> tuple[np.ndarray, int]:
    """메모리 바이트(WAV 또는 PCM)를 16kHz 모노 float32 numpy 배열로 디코딩한다."""
    if not raw_bytes:
        raise ValueError("전송된 오디오 데이터가 비어 있습니다.")

    lower_ct = (content_type or "").lower()
    lower_fmt = (audio_format or "").lower()
    is_wav = raw_bytes[:4] == b"RIFF" or "wav" in lower_ct or lower_fmt == "wav"

    if is_wav:
        try:
            waveform_np, sample_rate = sf.read(io.BytesIO(raw_bytes), dtype="float32")
        except Exception as exc:
            raise ValueError(f"WAV 오디오를 해석하지 못했습니다. (원인: {exc})") from exc
    elif lower_fmt in ("pcmf32", "f32", "float32") or "f32" in lower_ct:
        if len(raw_bytes) % 4 != 0:
            raise ValueError("PCM float32 바이트 길이가 4바이트 배수가 아닙니다.")
        waveform_np = np.frombuffer(raw_bytes, dtype="<f4").astype(np.float32, copy=True)
        sample_rate = 16000
    else:
        if len(raw_bytes) % 2 != 0:
            raise ValueError("PCM16 바이트 길이가 2바이트 배수가 아닙니다.")
        pcm_int16 = np.frombuffer(raw_bytes, dtype="<i2")
        waveform_np = (pcm_int16.astype(np.float32) / 32768.0).copy()
        sample_rate = 16000

    if waveform_np.ndim > 1:
        waveform_np = waveform_np.mean(axis=1)
    if waveform_np.size == 0:
        raise ValueError("오디오에 음성 샘플이 들어 있지 않습니다.")

    target_sr = 16000
    if int(sample_rate) != target_sr:
        factor_gcd = gcd(int(sample_rate), target_sr)
        waveform_np = resample_poly(
            waveform_np, target_sr // factor_gcd, int(sample_rate) // factor_gcd
        ).astype(np.float32)

    return np.ascontiguousarray(waveform_np, dtype=np.float32), target_sr


@dataclass
class TranscribeJob:
    profile: str            # "ptt" | "subtitle"
    waveform: Optional[np.ndarray] = None         # 단일 16kHz float32 mono (메모리 전용)
    waveforms: Optional[list[np.ndarray]] = None  # 미니배치 16kHz float32 mono (subtitle 전용)
    language: str = "ko"    # "ko" | "auto" | ...
    transcript_mode: str = "clean"    # "clean" | "verbatim"
    return_alignment: bool = True     # ptt=False, subtitle=True
    done_event: threading.Event = field(default_factory=threading.Event)
    result: Optional[dict[str, Any]] = None
    error: Optional[Exception] = None


class SharedSttEngine:
    """단일 GPU 워커 스레드와 PriorityQueue로 VoicePTT/VoiceSubtitleAI를 동시 처리한다."""

    def __init__(self, logger):
        self.logger = logger
        self._pq: queue.PriorityQueue[tuple[int, int, Optional[TranscribeJob]]] = queue.PriorityQueue()
        self._seq = itertools.count()
        self._pending_lock = threading.Lock()
        self.ptt_pending = 0
        self.subtitle_pending = 0

        self._model_lock = threading.Lock()
        self._stop_evt = threading.Event()
        self.model = None
        self.processor = None
        self.loaded_model_id: Optional[str] = None
        self.target_model_id: str = DEFAULT_MODEL_ID
        self.gpu_name = ""
        self.model_dtype_str = ""
        self.status = "loading"
        self.loading_message = "공유 STT 서버를 준비하고 있습니다..."
        self.error_message = ""
        self.last_unload_vram_allocated_mb: Optional[float] = None
        self.last_unload_vram_reserved_mb: Optional[float] = None
        self._subtitle_req_counter = 0

        self.ptt_vocab = PttVocabManager(logger)
        self._worker = threading.Thread(target=self._gpu_worker_loop, name="SharedSttGpuWorker", daemon=True)

    def start(self, initial_model_id: str):
        self.target_model_id = initial_model_id if initial_model_id in MODEL_CATALOG else DEFAULT_MODEL_ID
        if not self._worker.is_alive():
            self._worker.start()

        def _boot_loader():
            try:
                self.load_model(self.target_model_id)
            except Exception as exc:
                self.logger.error(f"초기 모델 로드 실패: {exc}")

        threading.Thread(target=_boot_loader, name="InitialModelLoader", daemon=True).start()

    def stop(self):
        self._stop_evt.set()
        self._pq.put((-1, next(self._seq), None))
        if self._worker.is_alive():
            self._worker.join(timeout=2.0)
        with self._model_lock:
            self._unload_locked()

    def _unload_locked(self):
        prev_id = self.loaded_model_id
        prev_model = self.model
        prev_proc = self.processor
        self.model = None
        self.processor = None
        self.loaded_model_id = None
        self.model_dtype_str = ""
        self.ptt_vocab.clear_bias()

        del prev_model
        del prev_proc
        gc.collect()

        if torch.cuda.is_available():
            try:
                torch.cuda.synchronize()
            except Exception:
                pass
            try:
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
            except Exception:
                pass
            try:
                self.last_unload_vram_allocated_mb = round(torch.cuda.memory_allocated() / (1024 * 1024), 2)
                self.last_unload_vram_reserved_mb = round(torch.cuda.memory_reserved() / (1024 * 1024), 2)
            except Exception:
                pass
        if prev_id:
            self.logger.info(f"모델 VRAM 해제 완료: {prev_id}")

    def load_model(self, target_model_id: str):
        detected_gpu = ensure_cuda_available()
        clean_id = target_model_id if target_model_id in MODEL_CATALOG else DEFAULT_MODEL_ID
        info = get_model_info(clean_id)
        short_name = info["shortName"]
        repo_id = info["repoId"]
        quant_mode = info.get("quantization")

        self.target_model_id = clean_id
        with self._model_lock:
            if self.model is not None and self.processor is not None and self.loaded_model_id == clean_id:
                self.status = "ready"
                self.loading_message = "준비 완료"
                self.error_message = ""
                self.gpu_name = detected_gpu
                return

            if self.model is not None or self.processor is not None:
                self.status = "loading"
                self.loading_message = f"기존 모델을 비우고 {short_name} 모델을 불러오는 중..."
                self._unload_locked()
            else:
                self.status = "loading"
                self.loading_message = f"{short_name} 모델을 GPU에 불러오는 중..."

            self.error_message = ""
            self.gpu_name = detected_gpu
            t0 = time.perf_counter()
            self.logger.info(f"GPU 모델 로드 시작: {clean_id} (원본={repo_id}, 양자화={quant_mode or '없음'})")

            try:
                proc_obj = AutoProcessor.from_pretrained(repo_id)
                if quant_mode == "4bit":
                    qcfg = BitsAndBytesConfig(
                        load_in_4bit=True,
                        bnb_4bit_quant_type="nf4",
                        bnb_4bit_compute_dtype=torch.bfloat16,
                        bnb_4bit_use_double_quant=True,
                    )
                    model_obj = AutoModelForSpeechSeq2Seq.from_pretrained(
                        repo_id,
                        quantization_config=qcfg,
                        device_map={"": 0},
                        dtype=torch.bfloat16,
                        use_kernels=False,
                    ).eval()
                else:
                    model_obj = AutoModelForSpeechSeq2Seq.from_pretrained(
                        repo_id,
                        dtype="auto",
                        use_kernels=False,
                    ).to("cuda").eval()
            except Exception as exc:
                self._unload_locked()
                self.status = "error"
                self.error_message = f"모델({short_name}) 로드 실패: {exc}"
                self.loading_message = self.error_message
                self.logger.error(self.error_message)
                raise RuntimeError(self.error_message) from exc

            self.processor = proc_obj
            self.model = model_obj
            self.loaded_model_id = clean_id
            self.model_dtype_str = "bfloat16 (4-bit NF4)" if quant_mode == "4bit" else str(model_obj.dtype)
            self.ptt_vocab.refresh_bias(self.processor)
            self.status = "ready"
            self.loading_message = "준비 완료"
            self.error_message = ""

            elapsed = time.perf_counter() - t0
            alloc_mb = torch.cuda.memory_allocated() / (1024 * 1024)
            res_mb = torch.cuda.memory_reserved() / (1024 * 1024)
            self.logger.info(
                f"GPU 모델 로드 완료 ({elapsed:.2f}초): {clean_id}, dtype={self.model_dtype_str}, "
                f"VRAM={alloc_mb:.1f}MB (예약={res_mb:.1f}MB)"
            )

    def reload_ptt_vocab(self) -> tuple[int, int]:
        self.ptt_vocab.reload()
        with self._model_lock:
            if self.processor is not None:
                self.ptt_vocab.refresh_bias(self.processor)
        return self.ptt_vocab.counts()

    def submit(self, job: TranscribeJob, timeout: float = 180.0) -> dict[str, Any]:
        ensure_cuda_available()
        if self.status == "loading":
            raise RuntimeError(self.loading_message or "GPU 모델을 불러오는 중입니다.")
        if self.status != "ready" or self.model is None:
            raise RuntimeError(self.error_message or "GPU 모델이 준비되지 않았습니다.")

        prio = 0 if job.profile == "ptt" else 10
        with self._pending_lock:
            if job.profile == "ptt":
                self.ptt_pending += 1
            else:
                self.subtitle_pending += 1

        self._pq.put((prio, next(self._seq), job))
        if not job.done_event.wait(timeout=timeout):
            raise TimeoutError("STT 추론 대기 시간이 초과되었습니다.")
        if job.error is not None:
            raise job.error
        return job.result or {}

    def _gpu_worker_loop(self):
        while not self._stop_evt.is_set():
            prio, _, job = self._pq.get()
            if self._stop_evt.is_set() or prio < 0 or job is None:
                self._pq.task_done()
                break
            try:
                job.result = self._run_once(job)
            except Exception as exc:
                job.error = exc
            finally:
                with self._pending_lock:
                    if job.profile == "ptt":
                        self.ptt_pending = max(0, self.ptt_pending - 1)
                    else:
                        self.subtitle_pending = max(0, self.subtitle_pending - 1)
                job.done_event.set()
                self._pq.task_done()

    def _infer_sub_batch_locked(
        self,
        batch_arrays: list[np.ndarray],
        target_lang: Optional[str],
        transcript_mode: str,
        return_alignment: bool,
        profile: str,
    ) -> list[dict[str, Any]]:
        """이미 로드된 모델 락 내부에서 배치 추론을 수행하고 OOM 시 반분할 재시도한다."""
        if not batch_arrays:
            return []

        inputs_on_dev = None
        outputs = None
        seq_tensor = None
        try:
            inputs = self.processor.apply_transcription_request(
                batch_arrays,
                language=target_lang,
                transcript_mode=transcript_mode,
            )
            audio_chunk_index = inputs.get("audio_chunk_index")
            inputs_on_dev = inputs.to(self.model.device, dtype=self.model.dtype)

            max_dur = max((arr.shape[0] / 16000.0 for arr in batch_arrays), default=1.0)
            gen_kwargs: dict[str, Any] = {
                "return_alignment_logits": bool(return_alignment and profile == "subtitle"),
                "max_new_tokens": max(64, min(320, int(max_dur * 12) + 32)),
            }
            if profile == "ptt" and self.ptt_vocab.sequence_bias:
                gen_kwargs["sequence_bias"] = self.ptt_vocab.sequence_bias

            with torch.inference_mode():
                outputs = self.model.generate(**inputs_on_dev, **gen_kwargs)

            seq_tensor = outputs.sequences if hasattr(outputs, "sequences") else outputs
            decoded_rows = self.processor.decode(seq_tensor, skip_special_tokens=True)
            decoded_row_list = [decoded_rows] if isinstance(decoded_rows, str) else [str(x) for x in decoded_rows]

            if audio_chunk_index is not None:
                decoded_audio = self.processor.decode(
                    seq_tensor,
                    skip_special_tokens=True,
                    audio_chunk_index=audio_chunk_index,
                )
                decoded_audio_list = (
                    [decoded_audio] if isinstance(decoded_audio, str) else [str(x) for x in decoded_audio]
                )
            else:
                decoded_audio_list = decoded_row_list

            items: list[dict[str, Any]] = []
            for idx in range(len(batch_arrays)):
                txt = decoded_audio_list[idx].strip() if idx < len(decoded_audio_list) else ""
                items.append({"text": txt, "words": []})

            if profile == "subtitle" and return_alignment and any(t.strip() for t in decoded_row_list):
                try:
                    aligned = self.processor.align_word_timestamps(
                        decoded_row_list,
                        outputs.alignment_logits,
                        inputs_on_dev["attention_mask"],
                        language=target_lang,
                        audio_chunk_index=audio_chunk_index,
                    )
                    ts_items = aligned if isinstance(aligned, list) else [aligned]
                    for local_idx in range(min(len(ts_items), len(items))):
                        ts_obj = ts_items[local_idx]
                        chunk_words: list[dict[str, Any]] = []
                        for w in ts_obj.get("chunks", []):
                            w_ts = w.get("timestamp")
                            w_text = str(w.get("text", "")).strip()
                            if w_text and w_ts and len(w_ts) == 2:
                                chunk_words.append(
                                    {
                                        "text": w_text,
                                        "start": float(w_ts[0]),
                                        "end": float(w_ts[1]),
                                    }
                                )
                        items[local_idx]["words"] = chunk_words
                except Exception as align_exc:
                    self.logger.warning(f"타임스탬프 정렬 건너뜀: {align_exc}")

            return items
        except torch.OutOfMemoryError as oom_exc:
            del inputs_on_dev, outputs, seq_tensor
            torch.cuda.empty_cache()
            if len(batch_arrays) > 1:
                mid = max(1, len(batch_arrays) // 2)
                self.logger.warning(
                    f"GPU 메모리 부족(batch={len(batch_arrays)}) 감지 — {mid}+{len(batch_arrays) - mid}로 분할 재시도합니다."
                )
                first_half = self._infer_sub_batch_locked(
                    batch_arrays[:mid], target_lang, transcript_mode, return_alignment, profile
                )
                second_half = self._infer_sub_batch_locked(
                    batch_arrays[mid:], target_lang, transcript_mode, return_alignment, profile
                )
                return first_half + second_half
            self.logger.error(f"GPU 메모리 부족 오류: {oom_exc}")
            raise RuntimeError("GPU 메모리(VRAM)가 부족해 음성 인식에 실패했습니다.") from oom_exc
        finally:
            try:
                del inputs_on_dev, outputs, seq_tensor
            except Exception:
                pass

    def _run_once(self, job: TranscribeJob) -> dict[str, Any]:
        active_id = self.loaded_model_id or self.target_model_id
        batch_size = max(1, get_batch_size_for_model(active_id))

        # 미니배치 추론 경로 (subtitle 전용)
        if job.waveforms is not None:
            if job.profile != "subtitle":
                raise ValueError("미니배치 추론은 subtitle 프로파일에서만 사용할 수 있습니다.")
            raw_waveforms = list(job.waveforms)
            total_audio_sec = sum(float(w.shape[0]) / 16000.0 for w in raw_waveforms)
            if not raw_waveforms:
                return {
                    "items": [],
                    "modelId": active_id,
                    "audio_sec": 0.0,
                    "elapsed_sec": 0.0,
                }

            result_items: list[dict[str, Any]] = [{"text": "", "words": []} for _ in raw_waveforms]
            valid_entries: list[tuple[int, np.ndarray]] = [
                (idx, w) for idx, w in enumerate(raw_waveforms) if w is not None and w.shape[0] >= 160
            ]
            if not valid_entries:
                return {
                    "items": result_items,
                    "modelId": active_id,
                    "audio_sec": round(total_audio_sec, 3),
                    "elapsed_sec": 0.0,
                }

            t0 = time.perf_counter()
            with self._model_lock:
                if self.model is None or self.processor is None or self.status != "ready":
                    raise RuntimeError("GPU 모델이 준비되지 않았습니다.")

                active_id = self.loaded_model_id or self.target_model_id
                batch_size = max(1, get_batch_size_for_model(active_id))
                target_lang = None if job.language == "auto" else job.language

                for start_idx in range(0, len(valid_entries), batch_size):
                    sub_entries = valid_entries[start_idx : start_idx + batch_size]
                    sub_arrays = [arr for _, arr in sub_entries]
                    sub_results = self._infer_sub_batch_locked(
                        sub_arrays,
                        target_lang=target_lang,
                        transcript_mode=job.transcript_mode,
                        return_alignment=bool(job.return_alignment),
                        profile="subtitle",
                    )
                    for (orig_idx, _), item_res in zip(sub_entries, sub_results):
                        result_items[orig_idx] = item_res

                self._subtitle_req_counter += 1
                if self._subtitle_req_counter % 4 == 0 and torch.cuda.is_available():
                    torch.cuda.empty_cache()

            elapsed = time.perf_counter() - t0
            total_words = sum(len(item.get("words") or []) for item in result_items)
            self.logger.info(
                f"추론 완료: profile=subtitle-batch, 청크={len(raw_waveforms)}, "
                f"길이={total_audio_sec:.2f}초, 소요={elapsed:.3f}초, 단어={total_words}, 모델={active_id}"
            )
            return {
                "items": result_items,
                "modelId": active_id,
                "audio_sec": round(total_audio_sec, 3),
                "elapsed_sec": round(elapsed, 3),
            }

        # 단일 파형 추론 경로 (ptt 및 단일 subtitle 호환)
        if job.waveform is None:
            raise ValueError("waveform 또는 waveforms가 필요합니다.")

        audio_sec = float(job.waveform.shape[0]) / 16000.0
        if job.waveform.shape[0] < 160:
            if job.profile == "ptt":
                return {
                    "text": "",
                    "rawText": "",
                    "modelId": active_id,
                    "language": job.language,
                    "transcriptMode": job.transcript_mode,
                    "chunksCount": 0,
                    "batchSize": batch_size,
                    "audioSec": round(audio_sec, 3),
                    "elapsedSec": 0.0,
                    "audio_sec": round(audio_sec, 3),
                    "elapsed_sec": 0.0,
                }
            return {
                "text": "",
                "words": [],
                "modelId": active_id,
                "audio_sec": round(audio_sec, 3),
                "elapsed_sec": 0.0,
            }

        t0 = time.perf_counter()
        texts: list[str] = []
        words: list[dict[str, Any]] = []

        with self._model_lock:
            if self.model is None or self.processor is None or self.status != "ready":
                raise RuntimeError("GPU 모델이 준비되지 않았습니다.")

            active_id = self.loaded_model_id or self.target_model_id
            batch_size = max(1, get_batch_size_for_model(active_id))
            target_lang = None if job.language == "auto" else job.language

            if job.profile == "ptt" and audio_sec > 29.0:
                chunks = [
                    c.numpy()
                    for c in self.processor.feature_extractor._split_audio_chunks_energy(
                        torch.from_numpy(job.waveform)
                    )
                ]
            else:
                chunks = [job.waveform]

            total_chunks = len(chunks)
            for start_idx in range(0, total_chunks, batch_size):
                end_idx = min(start_idx + batch_size, total_chunks)
                batch_arrays = chunks[start_idx:end_idx]
                sub_results = self._infer_sub_batch_locked(
                    batch_arrays,
                    target_lang=target_lang,
                    transcript_mode=job.transcript_mode,
                    return_alignment=bool(job.return_alignment and job.profile == "subtitle"),
                    profile=job.profile,
                )
                for item_res in sub_results:
                    clean_item = str(item_res.get("text") or "").strip()
                    if clean_item:
                        texts.append(clean_item)
                    if job.profile == "subtitle" and item_res.get("words"):
                        words.extend(item_res["words"])

            if job.profile == "subtitle":
                self._subtitle_req_counter += 1
                if self._subtitle_req_counter % 4 == 0 and torch.cuda.is_available():
                    torch.cuda.empty_cache()

        raw_text = " ".join(texts).strip()
        elapsed = time.perf_counter() - t0

        if job.profile == "ptt":
            final_text = self.ptt_vocab.apply_replacements(raw_text).strip()
            # 프라이버시 규칙: PTT 인식 텍스트 및 오디오 내용은 로그/디스크/DB에 절대 기록하지 않음
            self.logger.info(
                f"추론 완료: profile=ptt, 길이={audio_sec:.2f}초, 소요={elapsed:.3f}초, "
                f"청크={total_chunks}, 글자수={len(final_text)}, 모델={active_id}"
            )
            return {
                "text": final_text,
                "rawText": raw_text,
                "modelId": active_id,
                "language": job.language,
                "transcriptMode": job.transcript_mode,
                "chunksCount": total_chunks,
                "batchSize": batch_size,
                "audioSec": round(audio_sec, 3),
                "elapsedSec": round(elapsed, 3),
                "audio_sec": round(audio_sec, 3),
                "elapsed_sec": round(elapsed, 3),
            }

        self.logger.info(
            f"추론 완료: profile=subtitle, 길이={audio_sec:.2f}초, 소요={elapsed:.3f}초, "
            f"단어={len(words)}, 모델={active_id}"
        )
        return {
            "text": raw_text,
            "words": words,
            "modelId": active_id,
            "audio_sec": round(audio_sec, 3),
            "elapsed_sec": round(elapsed, 3),
        }

    def get_health_snapshot(self, active_clients: dict[str, dict]) -> dict[str, Any]:
        alloc_mb = 0.0
        res_mb = 0.0
        if torch.cuda.is_available():
            try:
                alloc_mb = round(torch.cuda.memory_allocated() / (1024 * 1024), 2)
                res_mb = round(torch.cuda.memory_reserved() / (1024 * 1024), 2)
            except Exception:
                pass

        active_id = self.loaded_model_id or self.target_model_id
        hot_cnt, rep_cnt = self.ptt_vocab.counts()
        with self._pending_lock:
            ptt_q = self.ptt_pending
            sub_q = self.subtitle_pending

        return {
            "daemonVersion": "shared-v1",
            "status": self.status,
            "ready": self.status == "ready" and self.model is not None,
            "loadingMessage": self.loading_message,
            "errorMessage": self.error_message,
            "pid": os.getpid() if "os" in globals() else 0,
            "modelId": self.loaded_model_id,
            "targetModelId": self.target_model_id,
            "dtype": self.model_dtype_str,
            "device": "cuda",
            "gpuName": self.gpu_name,
            "batchSize": get_batch_size_for_model(active_id),
            "vramAllocatedMb": alloc_mb,
            "vramReservedMb": res_mb,
            "lastUnloadVramAllocatedMb": self.last_unload_vram_allocated_mb,
            "lastUnloadVramReservedMb": self.last_unload_vram_reserved_mb,
            "hotwordsCount": hot_cnt,
            "replacementsCount": rep_cnt,
            "pttPending": ptt_q,
            "subtitlePending": sub_q,
            "activeClients": list(active_clients.keys()),
        }


import os  # ensure os is bound for getpid
