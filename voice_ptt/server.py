import gc
import io
import os
import sys
import threading
import time
from contextlib import asynccontextmanager
from math import gcd

# 윈도우 환경 경고 억제 및 UTF-8 출력을 먼저 강제함
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("PYTHONUTF8", "1")

import numpy as np
import soundfile as sf
import torch
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from scipy.signal import resample_poly
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, BitsAndBytesConfig

from config_manager import (
    applyReplacements,
    getBatchSizeForModel,
    getDefaultVocab,
    getModelInfo,
    loadConfig,
    loadVocab,
    modelCatalog,
    saveConfig,
    setupLogging,
)

serverLogger = setupLogging("VoicePTT.Server")

# 전역 모델·서버 상태를 스레드 간 안전하게 공유함
modelLock = threading.Lock()
loadedModel = None
loadedProcessor = None
loadedModelId = None
cachedSequenceBias = None
gpuName = ""
modelDtypeStr = ""
serverStatus = "loading"
loadingMessage = "서버를 준비하고 있어요..."
errorMessage = ""
lastUnloadVramAllocatedMb = None
lastUnloadVramReservedMb = None
def loadVocabSafe():
    # 비공개 단어 사전을 안전하게 불러오며, 문법 오류가 있어도 서버가 멈추지 않도록 기본값을 반환함
    try:
        return loadVocab()
    except Exception as exc:
        serverLogger.error(f"비공개 단어 사전 로드 실패(기본 빈 사전 사용): {exc}")
        return getDefaultVocab()


currentConfig = loadConfig()
currentVocab = loadVocabSafe()
uvicornServer = None
shutdownOnceLock = threading.Lock()
isShuttingDown = False


def ensureCudaAvailable():
    # GPU 전용 모드이므로 CUDA 사용 가능 여부를 확인하고, 없으면 CPU 전환 없이 즉시 오류를 냄
    if not torch.cuda.is_available():
        errText = (
            "NVIDIA CUDA GPU를 사용할 수 없어요. GPU 전용 모드이므로 CPU로 전환하지 않고 종료해요. "
            "그래픽 드라이버와 PyTorch CUDA 환경을 확인해 주세요."
        )
        serverLogger.error(errText)
        raise RuntimeError(errText)
    return torch.cuda.get_device_name(0)


def unloadModelLocked():
    # 기존 모델과 프로세서 참조를 완전히 지우고 GPU VRAM을 즉시 회수함 (modelLock 내부 호출 전용)
    global loadedModel, loadedProcessor, loadedModelId, cachedSequenceBias
    global modelDtypeStr, lastUnloadVramAllocatedMb, lastUnloadVramReservedMb

    prevId = loadedModelId
    prevModel = loadedModel
    prevProcessor = loadedProcessor
    loadedModel = None
    loadedProcessor = None
    loadedModelId = None
    cachedSequenceBias = None
    modelDtypeStr = ""

    del prevModel
    del prevProcessor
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
            allocMb = round(torch.cuda.memory_allocated() / (1024 * 1024), 2)
            resMb = round(torch.cuda.memory_reserved() / (1024 * 1024), 2)
            lastUnloadVramAllocatedMb = allocMb
            lastUnloadVramReservedMb = resMb
            if prevId:
                serverLogger.info(
                    f"기존 모델 VRAM 해제 완료: {prevId} (남은 할당={allocMb:.2f}MB, 예약={resMb:.2f}MB)"
                )
        except Exception:
            pass
    elif prevId:
        serverLogger.info(f"기존 모델 참조 해제 완료: {prevId}")


def buildSequenceBias(processorObj, hotwordsMap):
    # 핫워드 사전을 Cohere ASR 토크나이저 기반 sequence_bias 목록으로 변환함
    if processorObj is None or not isinstance(hotwordsMap, dict) or not hotwordsMap:
        return None

    tok = getattr(processorObj, "tokenizer", None)
    if tok is None:
        return None

    spaceTokenId = tok.convert_tokens_to_ids("\u2581")
    if not isinstance(spaceTokenId, int) or spaceTokenId < 0:
        spaceIds = tok.encode(" ", add_special_tokens=False)
        spaceTokenId = int(spaceIds[0]) if spaceIds and len(set(spaceIds)) == 1 else None
    biasMap = {}

    def mergeBias(seqTuple, biasVal):
        prevVal = biasMap.get(seqTuple)
        if prevVal is None or abs(biasVal) > abs(prevVal):
            biasMap[seqTuple] = float(biasVal)

    for rawWord, rawWeight in hotwordsMap.items():
        word = str(rawWord).strip()
        try:
            weight = float(rawWeight)
        except (TypeError, ValueError):
            continue
        if not word or weight != weight or abs(weight) < 1e-6:
            continue

        rawIds = [int(tid) for tid in tok.encode(word, add_special_tokens=False)]
        pureIds = list(rawIds)
        if spaceTokenId is not None:
            while pureIds and pureIds[0] == spaceTokenId:
                pureIds.pop(0)
        if not pureIds:
            continue

        if len(pureIds) == 1:
            mergeBias((pureIds[0],), round(weight, 4))
        else:
            if spaceTokenId is not None:
                mergeBias((spaceTokenId, pureIds[0]), round(weight * 0.5, 4))
            for prefixLen in range(2, len(pureIds) + 1):
                mergeBias(tuple(pureIds[:prefixLen]), round(weight, 4))

    if not biasMap:
        return None
    return [[list(seqTuple), float(val)] for seqTuple, val in biasMap.items()]


def refreshSequenceBiasLocked():
    # 현재 로드된 프로세서와 비공개 단어 사전으로 캐시된 sequence_bias를 갱신함 (modelLock 내부 호출 전용)
    global cachedSequenceBias
    hotwordsMap = currentVocab.get("hotwords", {})
    cachedSequenceBias = buildSequenceBias(loadedProcessor, hotwordsMap)
    seqCount = len(cachedSequenceBias) if cachedSequenceBias else 0
    serverLogger.info(
        f"핫워드 가중치 갱신 완료: 단어 {len(hotwordsMap)}개, 시퀀스 {seqCount}개"
    )


def loadModel(targetModelId):
    # 선택한 모델을 GPU(cuda, bfloat16)에 상주시키며, 다른 모델이 있으면 먼저 VRAM에서 비움
    global loadedModel, loadedProcessor, loadedModelId
    global gpuName, modelDtypeStr, serverStatus, loadingMessage, errorMessage

    detectedGpu = ensureCudaAvailable()
    cleanModelId = targetModelId if targetModelId in modelCatalog else currentConfig["model_id"]
    modelInfo = getModelInfo(cleanModelId)
    shortName = modelInfo["shortName"]
    repoId = modelInfo["repoId"]
    quantMode = modelInfo.get("quantization")

    with modelLock:
        if loadedModel is not None and loadedProcessor is not None and loadedModelId == cleanModelId:
            serverStatus = "ready"
            loadingMessage = "준비 완료"
            errorMessage = ""
            gpuName = detectedGpu
            return loadedModel, loadedProcessor

        if loadedModel is not None or loadedProcessor is not None:
            serverStatus = "loading"
            loadingMessage = f"기존 모델을 비우고 {shortName} 모델을 불러오는 중이에요..."
            unloadModelLocked()
        else:
            serverStatus = "loading"
            loadingMessage = f"{shortName} 모델을 GPU에 불러오는 중이에요..."

        errorMessage = ""
        gpuName = detectedGpu
        loadStart = time.perf_counter()
        serverLogger.info(
            f"GPU 모델 로드 시작: {cleanModelId} (원본={repoId}, 양자화={quantMode or '없음'}), 장치=cuda ({detectedGpu})"
        )

        try:
            procObj = AutoProcessor.from_pretrained(repoId)
            if quantMode == "4bit":
                # Windows에서 triton 미설치로 liger-kernels 오류가 나지 않도록 use_kernels=False를 지정함
                quantCfg = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.bfloat16,
                    bnb_4bit_use_double_quant=True,
                )
                modelObj = AutoModelForSpeechSeq2Seq.from_pretrained(
                    repoId,
                    quantization_config=quantCfg,
                    device_map={"": 0},
                    dtype=torch.bfloat16,
                    use_kernels=False,
                ).eval()
            else:
                modelObj = (
                    AutoModelForSpeechSeq2Seq.from_pretrained(repoId, dtype="auto")
                    .to("cuda")
                    .eval()
                )
        except Exception as exc:
            unloadModelLocked()
            serverStatus = "error"
            errorMessage = (
                f"모델({shortName})을 GPU에 불러오지 못했어요. "
                f"로컬 Hugging Face 캐시와 GPU VRAM 여유 공간을 확인해 주세요. (원인: {exc})"
            )
            loadingMessage = errorMessage
            serverLogger.error(errorMessage)
            raise RuntimeError(errorMessage) from exc

        loadedProcessor = procObj
        loadedModel = modelObj
        loadedModelId = cleanModelId
        modelDtypeStr = "bfloat16 (4-bit NF4)" if quantMode == "4bit" else str(modelObj.dtype)
        refreshSequenceBiasLocked()
        serverStatus = "ready"
        loadingMessage = "준비 완료"
        errorMessage = ""

        elapsedSec = time.perf_counter() - loadStart
        allocMb = torch.cuda.memory_allocated() / (1024 * 1024)
        resMb = torch.cuda.memory_reserved() / (1024 * 1024)
        serverLogger.info(
            f"GPU 모델 로드 완료 ({elapsedSec:.2f}초): {cleanModelId}, dtype={modelDtypeStr}, "
            f"배치={getBatchSizeForModel(cleanModelId)}, VRAM 할당={allocMb:.1f}MB, 예약={resMb:.1f}MB"
        )
        return loadedModel, loadedProcessor


def decodeAudioBytes(rawBytes, contentType="", audioFormat=""):
    # WAV 또는 16kHz PCM 바이트를 16kHz 모노 float32 numpy 배열로 변환함
    if not rawBytes:
        raise ValueError("전송된 오디오 데이터가 비어 있어요.")

    lowerCt = (contentType or "").lower()
    lowerFmt = (audioFormat or "").lower()
    isWav = rawBytes[:4] == b"RIFF" or "wav" in lowerCt or lowerFmt == "wav"

    if isWav:
        try:
            waveformNp, sampleRate = sf.read(io.BytesIO(rawBytes), dtype="float32")
        except Exception as exc:
            raise ValueError(f"WAV 오디오를 해석하지 못했어요. 올바른 WAV 형식인지 확인해 주세요. (원인: {exc})") from exc
    elif lowerFmt in ("pcmf32", "f32", "float32") or "f32" in lowerCt:
        if len(rawBytes) % 4 != 0:
            raise ValueError("PCM float32 바이트 길이가 4바이트 배수가 아니에요.")
        waveformNp = np.frombuffer(rawBytes, dtype="<f4").astype(np.float32, copy=True)
        sampleRate = 16000
    else:
        if len(rawBytes) % 2 != 0:
            raise ValueError("PCM16 바이트 길이가 2바이트 배수가 아니에요.")
        pcmInt16 = np.frombuffer(rawBytes, dtype="<i2")
        waveformNp = (pcmInt16.astype(np.float32) / 32768.0).copy()
        sampleRate = 16000

    if waveformNp.ndim > 1:
        waveformNp = waveformNp.mean(axis=1)

    if waveformNp.size == 0:
        raise ValueError("오디오에 음성 샘플이 들어 있지 않아요.")

    targetSr = 16000
    if int(sampleRate) != targetSr:
        factorGcd = gcd(int(sampleRate), targetSr)
        upFactor = targetSr // factorGcd
        downFactor = int(sampleRate) // factorGcd
        waveformNp = resample_poly(waveformNp, upFactor, downFactor).astype(np.float32)

    return np.ascontiguousarray(waveformNp, dtype=np.float32), targetSr


def transcribeWaveform(waveformNp, languageCode, transcriptMode):
    # 16kHz 모노 오디오를 에너지 기반 청크 분할 후 GPU로 추론하고 치환 사전을 적용함
    ensureCudaAvailable()

    audioSec = float(waveformNp.shape[0]) / 16000.0
    if waveformNp.shape[0] < 160:
        return {
            "text": "",
            "rawText": "",
            "modelId": loadedModelId or currentConfig["model_id"],
            "language": languageCode,
            "transcriptMode": transcriptMode,
            "chunksCount": 0,
            "batchSize": getBatchSizeForModel(loadedModelId or currentConfig["model_id"]),
            "audioSec": round(audioSec, 3),
            "elapsedSec": 0.0,
        }

    startTime = time.perf_counter()
    chunkTexts = []

    with modelLock:
        if loadedModel is None or loadedProcessor is None or serverStatus != "ready":
            raise RuntimeError("아직 GPU 모델이 준비되지 않았어요. 잠시 후 다시 시도해 주세요.")

        activeModelId = loadedModelId
        batchSize = getBatchSizeForModel(activeModelId)
        targetLang = None if languageCode == "auto" else languageCode
        waveformTensor = torch.from_numpy(waveformNp)
        chunks = loadedProcessor.feature_extractor._split_audio_chunks_energy(waveformTensor)
        totalChunks = len(chunks)

        try:
            for startIdx in range(0, totalChunks, batchSize):
                endIdx = min(startIdx + batchSize, totalChunks)
                batchArrays = [chunks[idx].numpy() for idx in range(startIdx, endIdx)]
                inputs = loadedProcessor.apply_transcription_request(
                    batchArrays,
                    language=targetLang,
                    transcript_mode=transcriptMode,
                )
                inputsOnDevice = inputs.to(loadedModel.device, dtype=loadedModel.dtype)

                with torch.inference_mode():
                    genKwargs = {"return_alignment_logits": False}
                    if cachedSequenceBias:
                        genKwargs["sequence_bias"] = cachedSequenceBias
                    outputs = loadedModel.generate(**inputsOnDevice, **genKwargs)

                seqTensor = outputs.sequences if hasattr(outputs, "sequences") else outputs
                decoded = loadedProcessor.decode(seqTensor, skip_special_tokens=True)
                decodedList = [decoded] if isinstance(decoded, str) else list(decoded)

                for itemText in decodedList:
                    cleanItem = str(itemText).strip()
                    if cleanItem:
                        chunkTexts.append(cleanItem)

                del inputsOnDevice, outputs, seqTensor
        except torch.OutOfMemoryError as oomExc:
            torch.cuda.empty_cache()
            serverLogger.error(f"GPU 메모리 부족 오류: {oomExc}")
            raise RuntimeError(
                "GPU 메모리(VRAM)가 부족해 음성 인식에 실패했어요. 다른 GPU 프로그램을 닫거나 Nano 모델로 전환해 주세요."
            ) from oomExc
        finally:
            torch.cuda.empty_cache()

    rawText = " ".join(chunkTexts).strip()
    finalText = applyReplacements(rawText, currentVocab.get("replacements", {})).strip()
    elapsedSec = time.perf_counter() - startTime
    serverLogger.info(
        f"추론 완료 ({elapsedSec:.2f}초, 길이={audioSec:.2f}초, 청크={totalChunks}, "
        f"배치={batchSize}, 글자수={len(finalText)}, 모델={activeModelId})"
    )
    return {
        "text": finalText,
        "rawText": rawText,
        "modelId": activeModelId,
        "language": languageCode,
        "transcriptMode": transcriptMode,
        "chunksCount": totalChunks,
        "batchSize": batchSize,
        "audioSec": round(audioSec, 3),
        "elapsedSec": round(elapsedSec, 3),
    }


def startupModelWorker():
    # 서버 기동 직후 백그라운드에서 초기 모델을 GPU에 로드함
    try:
        loadModel(currentConfig["model_id"])
    except Exception as exc:
        serverLogger.error(f"초기 모델 로드 실패: {exc}")


@asynccontextmanager
async def lifespanHandler(appObj: FastAPI):
    # FastAPI 시작 시 모델 로더 스레드를 띄우고, 종료 시 VRAM을 정리함
    loaderThread = threading.Thread(target=startupModelWorker, daemon=True)
    loaderThread.start()
    yield
    with modelLock:
        unloadModelLocked()


app = FastAPI(title="VoicePTT Local GPU Inference Server", lifespan=lifespanHandler)


@app.get("/health")
def healthEndpoint():
    # 현재 서버 준비 상태, GPU 정보, VRAM 사용량을 반환함
    allocMb = 0.0
    resMb = 0.0
    if torch.cuda.is_available():
        try:
            allocMb = round(torch.cuda.memory_allocated() / (1024 * 1024), 2)
            resMb = round(torch.cuda.memory_reserved() / (1024 * 1024), 2)
        except Exception:
            pass

    activeId = loadedModelId or currentConfig["model_id"]
    return {
        "status": serverStatus,
        "ready": serverStatus == "ready" and loadedModel is not None,
        "loadingMessage": loadingMessage,
        "errorMessage": errorMessage,
        "pid": os.getpid(),
        "modelId": loadedModelId,
        "targetModelId": currentConfig["model_id"],
        "dtype": modelDtypeStr,
        "device": "cuda",
        "gpuName": gpuName,
        "batchSize": getBatchSizeForModel(activeId),
        "vramAllocatedMb": allocMb,
        "vramReservedMb": resMb,
        "lastUnloadVramAllocatedMb": lastUnloadVramAllocatedMb,
        "lastUnloadVramReservedMb": lastUnloadVramReservedMb,
        "hotwordsCount": len(currentVocab.get("hotwords", {})),
        "replacementsCount": len(currentVocab.get("replacements", {})),
    }


@app.post("/transcribe")
async def transcribeEndpoint(request: Request):
    # 16kHz 모노 WAV 또는 PCM 바이트를 받아 텍스트로 변환함
    if serverStatus == "loading":
        raise HTTPException(status_code=503, detail=loadingMessage or "모델을 불러오는 중이에요.")
    if serverStatus == "error" or loadedModel is None:
        raise HTTPException(status_code=503, detail=errorMessage or "GPU 모델이 준비되지 않았어요.")

    contentType = request.headers.get("content-type", "")
    queryParams = request.query_params
    audioFormat = queryParams.get("format", "")
    langParam = queryParams.get("language") or currentConfig["language"]
    modeParam = queryParams.get("transcript_mode") or currentConfig["transcript_mode"]

    languageCode = langParam if langParam in ("ko", "auto") else currentConfig["language"]
    transcriptMode = modeParam if modeParam in ("clean", "verbatim") else currentConfig["transcript_mode"]

    if "multipart/form-data" in contentType.lower():
        formData = await request.form()
        uploadObj = formData.get("file")
        if uploadObj is None:
            raise HTTPException(status_code=400, detail="멀티파트 요청에 'file' 오디오 필드가 없어요.")
        rawBytes = await uploadObj.read()
        fileCt = getattr(uploadObj, "content_type", "") or ""
        effectiveCt = fileCt or contentType
    else:
        rawBytes = await request.body()
        effectiveCt = contentType

    try:
        waveformNp, _ = decodeAudioBytes(rawBytes, contentType=effectiveCt, audioFormat=audioFormat)
    except ValueError as valExc:
        raise HTTPException(status_code=400, detail=str(valExc)) from valExc

    try:
        result = transcribeWaveform(waveformNp, languageCode, transcriptMode)
        return JSONResponse(content=result)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/reload-config")
async def reloadConfigEndpoint(request: Request):
    # config.json과 비공개 단어 사전을 다시 읽고 필요 시 모델을 교체함
    global currentConfig, currentVocab

    bodyBytes = await request.body()
    if bodyBytes.strip():
        try:
            patchData = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"설정 JSON 형식이 올바르지 않아요. (원인: {exc})") from exc
        if not isinstance(patchData, dict):
            raise HTTPException(status_code=400, detail="설정 본문은 JSON 객체여야 해요.")
        merged = loadConfig()
        merged.update(patchData)
        currentConfig = saveConfig(merged)
    else:
        currentConfig = loadConfig()

    currentVocab = loadVocabSafe()

    targetModelId = currentConfig["model_id"]
    if targetModelId != loadedModelId:
        try:
            loadModel(targetModelId)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
    else:
        with modelLock:
            refreshSequenceBiasLocked()

    return {
        "status": "ok",
        "modelId": loadedModelId,
        "language": currentConfig["language"],
        "transcriptMode": currentConfig["transcript_mode"],
        "batchSize": getBatchSizeForModel(loadedModelId or targetModelId),
        "lastUnloadVramAllocatedMb": lastUnloadVramAllocatedMb,
        "lastUnloadVramReservedMb": lastUnloadVramReservedMb,
        "hotwordsCount": len(currentVocab.get("hotwords", {})),
        "replacementsCount": len(currentVocab.get("replacements", {})),
    }


def _performDelayedShutdown():
    # 응답을 먼저 반환한 뒤 서버와 VRAM을 정리하고 프로세스를 완전히 종료함
    global isShuttingDown
    time.sleep(0.15)
    serverLogger.info("종료 요청을 받아 추론 서버와 VRAM 정리를 시작함")
    if uvicornServer is not None:
        uvicornServer.should_exit = True
    time.sleep(0.25)
    with modelLock:
        unloadModelLocked()
    for handler in serverLogger.handlers:
        try:
            handler.flush()
        except Exception:
            pass
    os._exit(0)


@app.post("/shutdown")
def shutdownEndpoint():
    # 클라이언트 종료 시 호출되어 GPU VRAM 해제 후 서버를 안전하게 종료함
    global isShuttingDown
    with shutdownOnceLock:
        if not isShuttingDown:
            isShuttingDown = True
            threading.Thread(target=_performDelayedShutdown, daemon=True).start()
    return {"status": "shutting_down", "pid": os.getpid()}


def main():
    global currentConfig, currentVocab, uvicornServer
    currentConfig = loadConfig()
    currentVocab = loadVocabSafe()
    try:
        detectedGpu = ensureCudaAvailable()
        serverLogger.info(f"CUDA GPU 확인 완료: {detectedGpu}")
    except RuntimeError:
        sys.exit(1)

    host = currentConfig["server_host"]
    port = int(currentConfig["server_port"])
    serverLogger.info(f"VoicePTT 추론 서버 시작: http://{host}:{port}")

    uvConfig = uvicorn.Config(
        app,
        host=host,
        port=port,
        log_config=None,
        access_log=False,
    )
    uvicornServer = uvicorn.Server(uvConfig)
    uvicornServer.run()


if __name__ == "__main__":
    main()
