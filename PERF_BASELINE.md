# VoiceSubtitleAI 성능 기준선 및 AI 코드 리뷰 규칙 (PERF_BASELINE)

## 1. 타깃 하드웨어 및 성능 SLO
- **하드웨어**: Windows 11 / Intel Core Ultra 7 255H / 40GB RAM / **NVIDIA RTX 5070 Laptop GPU (8GB VRAM, Blackwell)**
- **주 추론 엔진 (방향성 A)**: WSL2/Docker `vllm/vllm-openai:cohere-asr-v2` (`CohereLabs/cohere-transcribe-2.0-vllm`)
- **성능 목표 (SLO)**:
  - **vLLM 2B (BF16)**: `>= 150x` 실시간 배속 (2시간 30분 = 9,000초 오디오 **60초 이내**)
  - **vLLM Nano (450M)**: `>= 300x` 실시간 배속 (2시간 30분 오디오 **30초 이내**)
  - **로컬 Python 데몬 폴백 (`stt_daemon`)**: `>= 20x` (안전 배치 2 기준, BSOD 0건)

## 2. 금지 안티패턴 체크리스트 (AI 리뷰 필수 감사 항목)
1. **직렬 1청크 HTTP 전송 금지**: 대량 청크를 `for` 루프로 1개씩 순차 전송하지 말고 `VllmSttClient.transcribe_batch()` 동시성(`concurrency=16`)을 사용할 것.
2. **8GB VRAM 초과 / WDDM 스필 금지**:
   - vLLM은 `--gpu-memory-utilization 0.80` 이하, `--max-num-seqs 32` (2B) 이하 유지.
   - Python 데몬은 `torch.cuda.set_per_process_memory_fraction(0.80, 0)` 및 단일 배치 총 오디오 45초 캡 유지.
3. **`async def` 내부 동기 블로킹 금지**: FastAPI `async def` 엔드포인트에서 동기 추론/I/O 호출 시 반드시 `await asyncio.to_thread(...)` 사용.
4. **멀티스레드 `requests.Session()` 공유 금지**: 반드시 `threading.local()` 스레드별 세션 사용.
5. **루프 매 스텝 `torch.cuda.empty_cache()` 금지**: CUDA 동기화 스톨 유발.

## 3. 단일 실행 및 검증 명령
```powershell
cd D:\VoiceSubtitleAI; .venv\Scripts\python.exe apply_vllm_overhaul.py
```
