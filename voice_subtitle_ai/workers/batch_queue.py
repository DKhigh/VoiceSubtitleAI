import asyncio
import json
import shutil
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Optional

import soundfile as sf

from ..audio.extractor import build_preview_mp3, extract_wav_16k, probe_audio_tracks, probe_media_duration
from ..audio.hallucination import filter_hallucination
from ..audio.vad import CpuVadSplitter, VadChunk
from ..core.config import AUDIO_CACHE_DIR, DEFAULT_MODEL_ID, DEFAULT_POST_PROCESS_PROMPT, DEFAULT_PROMPT_PATH, DEFAULT_TITLE_PROMPT, DEFAULT_TITLE_PROMPT_PATH, read_text_file_safe, sanitize_output_stem
from ..core.logger import app_logger
from ..postprocess.glossary import apply_simple_glossary_postprocess
from ..postprocess.ollama import generate_title_with_ollama, postprocess_segments_with_ollama
from ..storage.repository import SubtitleRepository
from ..stt.client import SttDaemonClient, build_segments_from_words, merge_segments_by_sentence


def _fmt_elapsed_short(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    m, s = divmod(sec, 60)
    return f"{m:02d}:{s:02d}"


class EventBus:
    """FastAPI SSE 클라이언트들에게 실시간 작업/데몬 이벤트를 브로드캐스트한다."""

    def __init__(self):
        self._lock = threading.Lock()
        self._subscribers: set[tuple[asyncio.AbstractEventLoop, asyncio.Queue]] = set()

    def subscribe(self, loop: asyncio.AbstractEventLoop) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=200)
        with self._lock:
            self._subscribers.add((loop, q))
        return q

    def unsubscribe(self, loop: asyncio.AbstractEventLoop, q: asyncio.Queue):
        with self._lock:
            self._subscribers.discard((loop, q))

    def publish(self, event_type: str, payload: dict[str, Any]):
        msg = {"type": event_type, "data": payload}
        with self._lock:
            subs = list(self._subscribers)
        for loop, q in subs:
            try:
                loop.call_soon_threadsafe(self._safe_put, q, msg)
            except Exception:
                pass

    @staticmethod
    def _safe_put(q: asyncio.Queue, msg: dict[str, Any]):
        if q.full():
            try:
                q.get_nowait()
            except Exception:
                pass
        try:
            q.put_nowait(msg)
        except Exception:
            pass


class BatchQueueManager:
    """SQLite jobs 테이블을 기반으로 다중 파일 변환을 순차 처리하는 백그라운드 큐."""

    def __init__(
        self,
        repo: SubtitleRepository,
        stt_client: SttDaemonClient,
        settings_getter,
        event_bus: EventBus,
    ):
        self.repo = repo
        self.stt_client = stt_client
        self.settings_getter = settings_getter
        self.event_bus = event_bus

        self._wakeup = threading.Event()
        self._stop = threading.Event()
        self._cancel_lock = threading.Lock()
        self._cancelled_job_ids: set[int] = set()
        self._current_cancel_evt: Optional[threading.Event] = None
        self._current_job_id: Optional[int] = None
        self._vad_splitter: Optional[CpuVadSplitter] = None
        self._worker = threading.Thread(target=self._worker_loop, name="BatchQueueWorker", daemon=True)

    def start(self):
        self.repo.reset_interrupted_jobs()
        if not self._worker.is_alive():
            self._worker.start()

    def stop(self):
        self._stop.set()
        with self._cancel_lock:
            if self._current_cancel_evt is not None:
                self._current_cancel_evt.set()
        self._wakeup.set()
        if self._worker.is_alive():
            self._worker.join(timeout=3.0)

    def enqueue_file(
        self,
        source_path: str | Path,
        output_name: str = "",
        language: Optional[str] = None,
        transcript_mode: Optional[str] = None,
    ) -> dict[str, Any]:
        cfg = self.settings_getter()
        job = self.repo.create_job(
            source_path=str(source_path),
            output_name=str(output_name or "").strip(),
            language=language or cfg.get("language", "ko"),
            transcript_mode=transcript_mode or cfg.get("transcriptMode", "clean"),
        )
        self.event_bus.publish("job_updated", job)
        self._wakeup.set()
        return job

    def cancel_job(self, job_id: int) -> Optional[dict[str, Any]]:
        with self._cancel_lock:
            self._cancelled_job_ids.add(job_id)
            if self._current_job_id == job_id and self._current_cancel_evt is not None:
                self._current_cancel_evt.set()
        job = self.repo.get_job(job_id)
        if job and job["status"] == "queued":
            job = self.repo.update_job(job_id, status="cancelled", stage_message="사용자가 취소했습니다.")
            self.event_bus.publish("job_updated", job)
        return job

    def retry_job(self, job_id: int) -> Optional[dict[str, Any]]:
        job = self.repo.get_job(job_id)
        if not job:
            return None
        with self._cancel_lock:
            self._cancelled_job_ids.discard(job_id)
        updated = self.repo.update_job(
            job_id,
            status="queued",
            completed_chunks=0,
            total_chunks=0,
            stage_message="재시도 대기 중...",
            error_message="",
        )
        self.event_bus.publish("job_updated", updated)
        self._wakeup.set()
        return updated

    def _get_vad(self) -> CpuVadSplitter:
        if self._vad_splitter is None:
            app_logger.info("CPU Silero VAD 모델 초기화 중...")
            self._vad_splitter = CpuVadSplitter()
        return self._vad_splitter

    def _is_cancelled(self, job_id: int) -> bool:
        with self._cancel_lock:
            return self._stop.is_set() or (job_id in self._cancelled_job_ids)

    def _worker_loop(self):
        while not self._stop.is_set():
            job = self.repo.get_next_queued_job()
            if job is None:
                self._wakeup.wait(timeout=1.5)
                self._wakeup.clear()
                continue

            job_id = int(job["id"])
            if self._is_cancelled(job_id):
                updated = self.repo.update_job(job_id, status="cancelled", stage_message="취소됨")
                self.event_bus.publish("job_updated", updated)
                continue

            cancel_evt = threading.Event()
            with self._cancel_lock:
                self._current_job_id = job_id
                self._current_cancel_evt = cancel_evt

            try:
                self._process_job(job, cancel_evt)
            except InterruptedError:
                updated = self.repo.update_job(job_id, status="cancelled", stage_message="사용자가 중단했습니다.")
                self.event_bus.publish("job_updated", updated)
            except Exception as exc:
                app_logger.error(f"배치 작업 #{job_id} 실패: {exc}", exc_info=True)
                updated = self.repo.update_job(
                    job_id,
                    status="failed",
                    stage_message="변환 실패",
                    error_message=str(exc),
                )
                self.event_bus.publish("job_updated", updated)
            finally:
                with self._cancel_lock:
                    self._current_job_id = None
                    self._current_cancel_evt = None
                    self._cancelled_job_ids.discard(job_id)

    def _process_job(self, job: dict[str, Any], cancel_evt: threading.Event):
        job_id = int(job["id"])
        src_path = Path(job["source_path"])
        if not src_path.exists():
            raise RuntimeError(f"원본 파일을 찾을 수 없습니다: {src_path}")

        cfg = self.settings_getter()
        base_title = sanitize_output_stem(job.get("output_name") or src_path.stem, fallback_stem=src_path.stem)

        def _update(status: str = "running", stage: str = "", **extra):
            u = self.repo.update_job(job_id, status=status, stage_message=stage, **extra)
            self.event_bus.publish("job_updated", u)
            return u

        _update("running", "트랙 분석 및 오디오 추출 중...")
        tracks = probe_audio_tracks(src_path)
        duration_sec = probe_media_duration(src_path)
        is_multi = len(tracks) > 1

        rec_id = job.get("recording_id")
        if rec_id is None:
            rec_id = self.repo.create_recording(
                title=base_title,
                source_filename=src_path.name,
                source_path=str(src_path),
                preview_path=None,
                audio_status="available",
                duration_sec=duration_sec,
                track_count=len(tracks),
                model_id=cfg.get("selectedModel", DEFAULT_MODEL_ID),
            )
            _update("running", "트랙 분석 중...", recording_id=rec_id)

        _t_job0 = time.perf_counter()
        app_logger.info(
            f"[JOB #{job_id}] START file={src_path.name} duration={duration_sec:.1f}s tracks={len(tracks)} "
            f"simpleReplace={bool(cfg.get('simpleReplaceEnabled', True))} "
            f"ollamaPP={bool(cfg.get('postProcessEnabled', False))} "
            f"autoTitle={bool(cfg.get('autoTitleEnabled', False))}"
        )
        with tempfile.TemporaryDirectory(prefix=f"vsub_job_{job_id}_") as tmp_dir:
            _t_ffmpeg0 = time.perf_counter()
            tmp_path = Path(tmp_dir)
            extracted_wavs: list[tuple[int, str, Path]] = []

            total_tracks = max(1, len(tracks))
            _last_ff_emit = [0.0, -1, 0]
            for track_pos, t_info in enumerate(tracks, start=1):
                if self._is_cancelled(job_id):
                    raise InterruptedError()
                _update(
                    "running",
                    f"오디오 추출 중... ({track_pos}/{total_tracks} 트랙 · 0%)",
                    completed_chunks=int((track_pos - 1) * 100 / total_tracks),
                    total_chunks=100,
                )
                t_idx = int(t_info["audioIndex"])
                sp_label = str(t_info.get("label") or (f"트랙 {t_idx + 1}" if is_multi else ""))
                wav_out = tmp_path / f"track_{t_idx}.wav"

                def _on_ffmpeg_progress(local_pct: float, _t_pos: int = track_pos):
                    overall = int(min(100.0, max(0.0, (((_t_pos - 1) + (float(local_pct) / 100.0)) / total_tracks) * 100.0)))
                    now_t = time.perf_counter()
                    if overall == 100 or (overall - _last_ff_emit[1] >= 3 and (now_t - _last_ff_emit[0]) >= 0.4):
                        _last_ff_emit[0] = now_t
                        _last_ff_emit[1] = overall
                        el = _fmt_elapsed_short(now_t - _t_ffmpeg0)
                        _update(
                            "running",
                            f"오디오 추출 중... ({overall}% · 경과 {el})",
                            completed_chunks=overall,
                            total_chunks=100,
                        )
                    if overall >= _last_ff_emit[2] + 50 and overall < 100:
                        _last_ff_emit[2] = overall
                        app_logger.info(f"[JOB #{job_id}] FFMPEG_WAV_PROGRESS {overall}% ({now_t - _t_ffmpeg0:.1f}s)")

                extract_wav_16k(
                    src_path,
                    wav_out,
                    audio_stream_index=(t_idx if is_multi else None),
                    cancel_event=cancel_evt,
                    duration_sec=duration_sec,
                    progress_callback=_on_ffmpeg_progress,
                )
                extracted_wavs.append((t_idx, sp_label, wav_out))

            _dt_ffmpeg = time.perf_counter() - _t_ffmpeg0
            app_logger.info(f"[JOB #{job_id}] FFMPEG_WAV done in {_dt_ffmpeg:.2f}s (tracks={len(extracted_wavs)})")
            _t_prev0 = time.perf_counter()
            _update("running", "미리듣기 오디오(MP3) 생성 중... (0%)", completed_chunks=0, total_chunks=100)
            _last_prev_emit = [0.0, -1, 0]

            def _on_preview_progress(local_pct: float):
                overall = int(min(100.0, max(0.0, float(local_pct))))
                now_t = time.perf_counter()
                if overall == 100 or (overall - _last_prev_emit[1] >= 3 and (now_t - _last_prev_emit[0]) >= 0.4):
                    _last_prev_emit[0] = now_t
                    _last_prev_emit[1] = overall
                    el = _fmt_elapsed_short(now_t - _t_prev0)
                    _update(
                        "running",
                        f"미리듣기 오디오(MP3) 생성 중... ({overall}% · 경과 {el})",
                        completed_chunks=overall,
                        total_chunks=100,
                    )
                if overall >= _last_prev_emit[2] + 50 and overall < 100:
                    _last_prev_emit[2] = overall
                    app_logger.info(f"[JOB #{job_id}] PREVIEW_MP3_PROGRESS {overall}% ({now_t - _t_prev0:.1f}s)")

            # 미리듣기 경량 MP3 생성 (멀티트랙 또는 keep_preview 정책 대응)
            preview_dest = AUDIO_CACHE_DIR / f"{rec_id}.mp3"
            has_preview = build_preview_mp3(
                [w for _, _, w in extracted_wavs],
                preview_dest,
                cancel_event=cancel_evt,
                duration_sec=duration_sec,
                progress_callback=_on_preview_progress,
            )
            if has_preview:
                self.repo.update_recording(rec_id, preview_path=str(preview_dest), audio_status="available")

            _dt_prev = time.perf_counter() - _t_prev0
            app_logger.info(f"[JOB #{job_id}] PREVIEW_MP3 done in {_dt_prev:.2f}s (ok={has_preview})")
            _t_vad0 = time.perf_counter()
            _update("running", "CPU Silero VAD 음성 구간 분할 중... (0%)", completed_chunks=0, total_chunks=100)
            vad = self._get_vad()
            all_vad_tasks: list[tuple[int, str, VadChunk]] = []
            num_wavs = max(1, len(extracted_wavs))
            _last_vad_emit = [0.0, -1, 0]
            for wav_idx, (t_idx, sp_label, wav_p) in enumerate(extracted_wavs):
                if self._is_cancelled(job_id):
                    raise InterruptedError()
                wav_np, _ = sf.read(str(wav_p), dtype="float32")
                if wav_np.ndim > 1:
                    wav_np = wav_np.mean(axis=1)
                if duration_sec <= 0 and wav_np.size > 0:
                    duration_sec = round(wav_np.size / 16000.0, 2)
                    self.repo.update_recording(rec_id, duration_sec=duration_sec)

                def _on_vad_progress(local_pct: float, _w_idx: int = wav_idx):
                    overall = int(min(100.0, max(0.0, ((_w_idx + (float(local_pct) / 100.0)) / num_wavs) * 100.0)))
                    now_t = time.perf_counter()
                    if overall == 100 or (overall - _last_vad_emit[1] >= 2 and (now_t - _last_vad_emit[0]) >= 0.35):
                        _last_vad_emit[0] = now_t
                        _last_vad_emit[1] = overall
                        el = _fmt_elapsed_short(now_t - _t_vad0)
                        _update(
                            "running",
                            f"CPU Silero VAD 음성 구간 분할 중... ({overall}% · 경과 {el})",
                            completed_chunks=overall,
                            total_chunks=100,
                        )
                    if overall >= _last_vad_emit[2] + 25 and overall < 100:
                        _last_vad_emit[2] = overall
                        app_logger.info(f"[JOB #{job_id}] SILERO_VAD_PROGRESS {overall}% ({now_t - _t_vad0:.1f}s)")

                chunks = vad.split(wav_np, progress_callback=_on_vad_progress)
                for c in chunks:
                    all_vad_tasks.append((t_idx, sp_label, c))

            total_chunks = len(all_vad_tasks)
            _dt_vad = time.perf_counter() - _t_vad0
            app_logger.info(f"[JOB #{job_id}] SILERO_VAD done in {_dt_vad:.2f}s (chunks={total_chunks}, duration={duration_sec:.1f}s)")
            _update("running", f"공유 STT 데몬 연결 중... (총 {total_chunks}개 발화 구간)", total_chunks=total_chunks, completed_chunks=0)

            self.stt_client.set_base_url(cfg.get("sttDaemonUrl"))
            health = self.stt_client.ensure_running(wait_ready_sec=120.0)
            active_model = str(health.get("modelId") or cfg.get("selectedModel") or DEFAULT_MODEL_ID)
            batch_size = max(1, int(health.get("batchSize") or 8))
            self.repo.update_recording(rec_id, model_id=active_model)
            _stt_backend = str(health.get("backend") or "daemon")
            app_logger.info(f"[JOB #{job_id}] STT_START backend={_stt_backend} model={active_model} batch_size={batch_size} chunks={total_chunks}")
            _t_stt0 = time.perf_counter()

            glossary_path = str(cfg.get("glossaryPath") or "")
            simple_enabled = bool(cfg.get("simpleReplaceEnabled", True))

            collected_segments: list[dict[str, Any]] = []
            seq_counter = 0

            # 길이 정렬(Length Bucketing): 비슷한 길이끼리 묶어 제로 패딩 연산 낭비를 최소화
            indexed_tasks = list(enumerate(all_vad_tasks))
            indexed_tasks.sort(key=lambda entry: entry[1][2].waveform.shape[0])

            req_lang = str(job.get("language") or "ko")
            req_mode = str(job.get("transcript_mode") or "clean")

            for batch_start in range(0, total_chunks, batch_size):
                if self._is_cancelled(job_id):
                    raise InterruptedError()

                batch_slice = indexed_tasks[batch_start : min(batch_start + batch_size, total_chunks)]
                batch_waveforms = [task[2].waveform for _, task in batch_slice]

                res = self.stt_client.transcribe_batch(
                    batch_waveforms,
                    language=req_lang,
                    transcript_mode=req_mode,
                    return_alignment=True,
                )
                res_items = res.get("items") or []

                checkpoint_batch: list[dict[str, Any]] = []
                for local_idx, (_, (t_idx, sp_label, v_chunk)) in enumerate(batch_slice):
                    item = res_items[local_idx] if local_idx < len(res_items) else {}
                    chunk_text = str(item.get("text") or "").strip()
                    word_items = []
                    for w in (item.get("words") or []):
                        wt = str(w.get("text") or "").strip()
                        if wt:
                            word_items.append(
                                {
                                    "text": wt,
                                    "timestamp": (
                                        float(w["start"]) + v_chunk.start_sec,
                                        float(w["end"]) + v_chunk.start_sec,
                                    ),
                                }
                            )

                    fallback = [(v_chunk.start_sec, v_chunk.end_sec, chunk_text)] if chunk_text else []
                    built = build_segments_from_words(word_items, fallback)

                    for s_t, e_t, seg_text in built:
                        is_hallu, cleaned_txt = filter_hallucination(seg_text)
                        raw_body = cleaned_txt if cleaned_txt else seg_text
                        if not raw_body.strip():
                            continue
                        seq_counter += 1
                        seg_row = {
                            "seq_index": seq_counter,
                            "track_index": t_idx,
                            "speaker_label": sp_label if is_multi else "",
                            "start_sec": round(s_t, 3),
                            "end_sec": round(max(s_t + 0.2, e_t), 3),
                            "raw_text": raw_body,
                            "edited_text": raw_body,
                            "edit_source": "stt",
                            "is_hallucination": 1 if is_hallu else 0,
                        }
                        collected_segments.append(seg_row)
                        checkpoint_batch.append(seg_row)

                done_count = min(batch_start + len(batch_slice), total_chunks)
                if checkpoint_batch:
                    self.repo.append_segments_checkpoint(rec_id, checkpoint_batch)
                _stt_el = max(0.01, time.perf_counter() - _t_stt0)
                _eta_txt = ""
                if 0 < done_count < total_chunks:
                    _eta_sec = (_stt_el / done_count) * (total_chunks - done_count)
                    _eta_txt = f" · 남은 약 {_fmt_elapsed_short(_eta_sec)}"
                _update(
                    "running",
                    f"음성 인식 중... ({done_count}/{total_chunks} · 경과 {_fmt_elapsed_short(_stt_el)}{_eta_txt})",
                    completed_chunks=done_count,
                )
                if done_count == total_chunks or (batch_start // batch_size) % 3 == 0:
                    _el = max(1e-3, time.perf_counter() - _t_stt0)
                    app_logger.info(f"[JOB #{job_id}] STT_PROGRESS {done_count}/{total_chunks} ({_el:.1f}s elapsed)")

            _dt_stt = max(1e-3, time.perf_counter() - _t_stt0)
            _stt_xrt = (duration_sec / _dt_stt) if duration_sec > 0 else 0.0
            app_logger.info(f"[JOB #{job_id}] STT_DONE in {_dt_stt:.2f}s (speed={_stt_xrt:.1f}x RT, segments={len(collected_segments)})")
            _t_post0 = time.perf_counter()
            _update("running", "문장 정리 및 용어집 후처리 중...", completed_chunks=total_chunks, total_chunks=max(1, total_chunks))
            # 멀티트랙인 경우 시간순으로 정렬 후, VAD 청크 경계 등에서 끊긴 미완성 문장 병합
            collected_segments.sort(key=lambda s: (s["start_sec"], s["end_sec"], s["track_index"]))
            collected_segments = merge_segments_by_sentence(collected_segments)

            # 5계층 결정론적 전처리 (전체 자막 기반 도메인 자동 감지 + 연음/정규식/음운 퍼지 매칭)
            if simple_enabled and collected_segments:
                non_hallu_indices = [i for i, s in enumerate(collected_segments) if not s["is_hallucination"]]
                if non_hallu_indices:
                    tuple_in = [
                        (
                            collected_segments[i]["start_sec"],
                            collected_segments[i]["end_sec"],
                            collected_segments[i]["edited_text"],
                        )
                        for i in non_hallu_indices
                    ]
                    tuple_out, _ = apply_simple_glossary_postprocess(
                        tuple_in,
                        glossary_path,
                        is_multi_track=False,
                        enable_phonetic=True,
                        source_filename=(base_title or src_path.name),
                    )
                    for out_idx, seg_pos in enumerate(non_hallu_indices):
                        new_body = tuple_out[out_idx][2]
                        if new_body != collected_segments[seg_pos]["edited_text"]:
                            collected_segments[seg_pos]["edited_text"] = new_body
                            collected_segments[seg_pos]["edit_source"] = "glossary"

            # 선택적 로컬 Ollama 후처리 (기본값 Off)
            if bool(cfg.get("postProcessEnabled", False)) and collected_segments:
                _update("running", "로컬 Ollama 후처리 중...")
                sys_prompt = read_text_file_safe(cfg.get("promptPath"), DEFAULT_PROMPT_PATH, DEFAULT_POST_PROCESS_PROMPT)
                tuple_segs = [
                    (
                        s["start_sec"],
                        s["end_sec"],
                        f"[{s['speaker_label']}] {s['edited_text']}" if s["speaker_label"] else s["edited_text"],
                    )
                    for s in collected_segments
                ]
                pp_segs, pp_msg = postprocess_segments_with_ollama(
                    tuple_segs,
                    ollama_url=cfg.get("ollamaUrl"),
                    ollama_model=cfg.get("ollamaModel"),
                    glossary_path=glossary_path,
                    system_prompt=sys_prompt,
                    is_multi_track=is_multi,
                    unload_after=not bool(cfg.get("autoTitleEnabled", False)),
                )
                app_logger.info(f"작업 #{job_id}: {pp_msg}")
                for idx, (_, _, new_txt) in enumerate(pp_segs):
                    sp = collected_segments[idx]["speaker_label"]
                    prefix = f"[{sp}] " if sp else ""
                    clean_body = new_txt[len(prefix) :] if (prefix and new_txt.startswith(prefix)) else new_txt
                    if clean_body != collected_segments[idx]["edited_text"]:
                        collected_segments[idx]["edited_text"] = clean_body
                        collected_segments[idx]["edit_source"] = "ollama"

            if collected_segments:
                self.repo.replace_recording_segments(rec_id, collected_segments)

            # 선택적 AI 제목 자동 생성 + 무-LLM 자동 제목 폴백
            final_title = base_title
            if not str(job.get("output_name") or "").strip() and collected_segments:
                ai_title = ""
                if bool(cfg.get("autoTitleEnabled", False)):
                    _update("running", "AI 제목 생성 중...")
                    title_prompt = read_text_file_safe(cfg.get("titlePromptPath"), DEFAULT_TITLE_PROMPT_PATH, DEFAULT_TITLE_PROMPT)
                    ai_title = generate_title_with_ollama(
                        [(s["start_sec"], s["end_sec"], s["edited_text"]) for s in collected_segments],
                        ollama_url=cfg.get("ollamaUrl"),
                        ollama_model=cfg.get("ollamaModel"),
                        title_prompt_text=title_prompt,
                        keep_alive=0,
                    )
                if not ai_title:
                    try:
                        from ..postprocess.smart_postprocess import probe_media_title, suggest_output_title
                        full_text_for_title = "\n".join(str(s["edited_text"]) for s in collected_segments if not s.get("is_hallucination"))
                        media_title = probe_media_title(src_path)
                        ai_title = suggest_output_title(src_path.name, full_text_for_title, media_title=media_title)
                    except Exception:
                        ai_title = ""
                if ai_title and ai_title != final_title:
                    final_title = ai_title
                    self.repo.update_recording(rec_id, title=final_title)

            self.repo.save_recording_to_output(rec_id, keep_raw=bool(cfg.get("keepRawBackup", True)))
            _dt_post = time.perf_counter() - _t_post0
            _dt_total = time.perf_counter() - _t_job0
            app_logger.info(
                f"[JOB #{job_id}] JOB_DONE total={_dt_total:.2f}s "
                f"(FFmpeg={_dt_ffmpeg:.1f}s | Preview={_dt_prev:.1f}s | VAD={_dt_vad:.1f}s | "
                f"STT={_dt_stt:.1f}s [{_stt_xrt:.1f}x] | Post={_dt_post:.1f}s)"
            )
            done_job = _update("completed", f"변환 완료 ({len(collected_segments)}개 자막)", completed_chunks=total_chunks)
            rec_obj = self.repo.get_recording(rec_id)
            self.event_bus.publish("recording_created", {"recording": rec_obj, "job": done_job})
