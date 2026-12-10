from dataclasses import dataclass
from typing import Callable, Optional
import numpy as np
import torch
from silero_vad import get_speech_timestamps, load_silero_vad


@dataclass
class VadChunk:
    start_sec: float
    end_sec: float
    waveform: np.ndarray


class CpuVadSplitter:
    """CPU ONNX Silero VAD로 실제 발화 구간만 최대 28초 단위로 분할한다 (VRAM 사용량 0)."""

    def __init__(
        self,
        max_chunk_sec: float = 28.0,
        min_split_sec: float = 22.0,
        merge_gap_sec: float = 2.0,
        pad_ms: int = 150,
        min_chunk_sec: float = 0.3,
    ):
        self.model = load_silero_vad(onnx=True)
        self.sr = 16000
        self.max_chunk_sec = max_chunk_sec
        self.min_split_sec = min_split_sec
        self.merge_gap_sec = merge_gap_sec
        self.pad_ms = pad_ms
        self.min_chunk_sec = min_chunk_sec

    def split(
        self,
        wav: np.ndarray,
        progress_callback: Optional[Callable[[float], None]] = None,
    ) -> list[VadChunk]:
        if wav is None or wav.size == 0:
            return []
        mono = np.ascontiguousarray(wav, dtype=np.float32)
        if mono.ndim > 1:
            mono = mono.mean(axis=1)

        vad_kwargs = dict(
            sampling_rate=self.sr,
            threshold=0.45,
            min_speech_duration_ms=250,
            min_silence_duration_ms=350,
            speech_pad_ms=self.pad_ms,
            return_seconds=False,
        )
        tensor = torch.from_numpy(mono)
        if progress_callback is not None:
            try:
                stamps = get_speech_timestamps(
                    tensor,
                    self.model,
                    progress_tracking_callback=progress_callback,
                    **vad_kwargs,
                )
            except TypeError:
                stamps = get_speech_timestamps(tensor, self.model, **vad_kwargs)
                progress_callback(100.0)
        else:
            stamps = get_speech_timestamps(tensor, self.model, **vad_kwargs)
        if not stamps:
            return []

        max_s = int(self.max_chunk_sec * self.sr)
        gap_s = int(self.merge_gap_sec * self.sr)
        merged: list[tuple[int, int]] = []
        cs = max(0, int(stamps[0]["start"]))
        ce = min(mono.size, int(stamps[0]["end"]))
        for st in stamps[1:]:
            st_s = max(0, int(st["start"]))
            st_e = min(mono.size, int(st["end"]))
            if (st_s - ce) <= gap_s and (st_e - cs) <= max_s:
                ce = max(ce, st_e)
            else:
                if ce > cs:
                    merged.append((cs, ce))
                cs, ce = st_s, st_e
        if ce > cs:
            merged.append((cs, ce))

        chunks: list[VadChunk] = []
        min_split = int(self.min_split_sec * self.sr)
        min_chunk_samples = int(self.min_chunk_sec * self.sr)
        for s_idx, e_idx in merged:
            cur = s_idx
            while (e_idx - cur) > max_s:
                search_start = min(e_idx, cur + min_split)
                search_end = min(e_idx, cur + max_s)
                cut = self._lowest_rms_point(mono, search_start, search_end)
                if cut <= cur:
                    cut = search_end
                if (cut - cur) >= min_chunk_samples:
                    chunks.append(
                        VadChunk(
                            start_sec=round(cur / self.sr, 3),
                            end_sec=round(cut / self.sr, 3),
                            waveform=mono[cur:cut].copy(),
                        )
                    )
                cur = cut
            if (e_idx - cur) >= min_chunk_samples:
                chunks.append(
                    VadChunk(
                        start_sec=round(cur / self.sr, 3),
                        end_sec=round(e_idx / self.sr, 3),
                        waveform=mono[cur:e_idx].copy(),
                    )
                )
        return chunks

    def _lowest_rms_point(self, wav: np.ndarray, start: int, end: int) -> int:
        win = 1600  # 100ms
        if end - start <= win:
            return end
        best_pos = end
        best_rms = float("inf")
        for pos in range(start, end - win + 1, 400):
            seg = wav[pos : pos + win]
            rms = float(np.mean(seg * seg))
            if rms < best_rms:
                best_rms = rms
                best_pos = pos + win // 2
        return best_pos
