r"""
vLLM Cohere Transcribe 2.0 성능 벤치마크 및 회귀 게이트
실행:
    .venv\Scripts\python.exe scripts/bench_vllm.py --chunks 32 --chunk-sec 25 --concurrency 16
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from voice_subtitle_ai.stt.vllm_client import VllmSttClient  # noqa: E402


def make_synthetic_speech_like_audio(sec: float, sr: int = 16000) -> np.ndarray:
    """Generate low-amplitude modulated speech-band signal for repeatable throughput tests."""
    t = np.linspace(0.0, sec, int(sec * sr), endpoint=False, dtype=np.float32)
    sig = 0.08 * np.sin(2.0 * np.pi * 220.0 * t) * (0.5 + 0.5 * np.sin(2.0 * np.pi * 3.0 * t))
    return sig.astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description="vLLM STT throughput & SLO benchmark")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--chunks", type=int, default=32)
    parser.add_argument("--chunk-sec", type=float, default=25.0)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--min-xrt", type=float, default=100.0, help="SLO 최소 실시간 배속")
    parser.add_argument("--no-timestamps", action="store_true")
    args = parser.parse_args()

    client = VllmSttClient(base_url=args.url, max_concurrency=args.concurrency)
    if not client.is_available(cache_ttl_sec=0.0):
        print(f"[ERROR] vLLM 서버에 연결할 수 없습니다: {args.url}/health")
        sys.exit(2)

    warm = make_synthetic_speech_like_audio(3.0)
    client.transcribe_one(warm, language="ko", word_timestamps=not args.no_timestamps)

    waveforms = [make_synthetic_speech_like_audio(args.chunk_sec) for _ in range(args.chunks)]
    total_audio_sec = args.chunks * args.chunk_sec

    t0 = time.perf_counter()
    results = client.transcribe_batch(
        waveforms,
        language="ko",
        word_timestamps=not args.no_timestamps,
    )
    elapsed = max(1e-6, time.perf_counter() - t0)
    xrt = total_audio_sec / elapsed
    proj_2h30m_sec = 9000.0 / xrt

    print(f"vLLM Endpoint       : {args.url}")
    print(f"Chunks / Audio      : {len(results)} chunks ({total_audio_sec:.1f}s)")
    print(f"Concurrency         : {args.concurrency}")
    print(f"Elapsed             : {elapsed:.2f}s")
    print(f"Throughput (xRT)    : {xrt:.1f}x real-time")
    print(f"2h 30m (9000s) 예상 : {proj_2h30m_sec:.1f}초 ({proj_2h30m_sec / 60.0:.2f}분)")

    if xrt < args.min_xrt:
        print(f"[PERF FAIL] 실측 {xrt:.1f}x < 목표 {args.min_xrt:.1f}x")
        sys.exit(1)
    print(f"[PERF PASS] 실측 {xrt:.1f}x >= 목표 {args.min_xrt:.1f}x")


if __name__ == "__main__":
    main()
