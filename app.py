import os
import re
import sys
import gc
import html
import json
import time
import queue
import asyncio
import ctypes
import shutil
import logging
import socket
import tempfile
import threading
import subprocess
import webbrowser
import urllib.error
import urllib.request
from urllib.parse import urlparse
from pathlib import Path

# 실행 파일 기준 경로와 출력/로그 경로를 먼저 잡음
baseDir = Path(__file__).resolve().parent
outputDir = baseDir / "output"
logFilePath = baseDir / "log.txt"
retentionConfigPath = outputDir / ".retention.json"
defaultPromptPath = baseDir / "prompt.txt"
defaultTitlePromptPath = baseDir / "title_prompt.txt"
defaultGlossaryPath = baseDir / "glossary.txt"
defaultOllamaUrl = "http://127.0.0.1:11434"
defaultOllamaModel = "qwen3.5:4b"
defaultPostProcessPrompt = """너는 한국어 음성 인식(STT/ASR) 자막의 발음 기반 오인식을 교정하는 전문 후처리 에디터다.
새로운 오류를 만들지 않는 선에서, 소리 내어 읽었을 때 발음이 같거나 비슷하지만 문맥상 뜻이 어색한 오인식을 확신이 있을 때 적극적으로 교정한다.

[교정 판단 절차]
1. 앞뒤 문맥에서 뜻이 통하지 않거나 어색한 어절을 찾는다.
2. 그 어절을 소리 내어 읽었을 때 발음이 비슷한 한국어·외래어·고유명사·전문 용어 후보를 떠올린다.
3. 문맥상 명백히 자연스러워지면 교정하고, 확신이 없으면 원문을 그대로 유지한다.

[적극 교정 대상]
- 외래어·영문·고유명사가 엉뚱한 한글로 붕괴된 오인식 (예: `재미나이` → `제미나이`, `엑소스트` → `엑소슈트`)
- 발음이 비슷한 엉뚱한 한국어 단어로 바뀐 오인식 (예: `시간 준선가?` → `시간 순서인가?`, `건물 파기 이펙트` → `건물 파괴 이펙트`, `수용선 미리 불러와서` → `수송선 미리 불러와서`, `자막 따는 AI 있어려고` → `자막 따는 AI 쓰려고`)
- 의미 없는 단순 말더듬·조각 반복 (예: `매 매너 강` → `매너 강`)
- 사용자 메시지에 `[용어 사전]`이 주어지면 문맥 확인 교정 후보를 앞뒤 문맥이 맞을 때만 적용하고, 기호나 괄호 설명은 출력에 절대 포함하지 않는다.

[원문 보존 규칙 (절대 준수)]
- 문맥이 자연스러운 멀쩡한 단어는 추측해 바꾸지 않는다. (예: `쭉` → `쭈글` 금지)
- 용어 사전에 있는 단어를 발음이나 뜻이 다른 멀쩡한 단어(`매너` → `제미나이`, `베트윗` → `베히`)에 억지로 덮어쓰지 않는다.
- 화자의 반말, 존댓말, 구어체, 비속어, 신조어(`먹금` 등), 추임새(`음`, `어`, `아`, `그냥`)를 다듬거나 삭제하지 않는다.
- 말로 푼 숫자 표현(`이 삼 분` → `3분`)이나 강조 반복(`오케이 오케이`)을 축약하지 않고, 없던 쉼표(`,`)를 새로 끼워 넣지 않는다.
- 영문·숫자·한글 뒤에 붙어 있는 조사·어미·단위·접미사는 절대 띄어 쓰지 않는다. (올바른 예: `100 Mbps면`, `AI가`, `UI/UX도`, `ESC에서`, `10분`, `1980년대`, `380이`, `3.6기가`, `십팔쯤`)

[출력 형식 (100% 엄수)]
- 입력의 `[번호] 대사` 형식, 번호 순서, 전체 줄 수를 한 줄도 바꾸지 말고 그대로 출력한다.
- `[참고용 이전 문맥]`의 내용은 출력에 절대 포함하지 않는다.
- 설명, 인사, 요약, 마크다운 코드 블록(```) 없이 교정된 `[번호] 대사` 줄들만 출력한다.

[교정 예시]
입력:
[1] 이건데 시간 준선가?
[2] 이 재미나이가 UI/UX도 잘하네.
[3] 음, 저기서 한 이 삼 분 동안 쭉 버티면 돼.
[4] 100 Mbps면 십팔쯤 나오겠네.

출력:
[1] 이건데 시간 순서인가?
[2] 이 제미나이가 UI/UX도 잘하네.
[3] 음, 저기서 한 이 삼 분 동안 쭉 버티면 돼.
[4] 100 Mbps면 십팔쯤 나오겠네."""

defaultTitlePrompt = """너는 한국어 녹음·영상 자막 전체 내용을 읽고 핵심 주제를 한 줄로 정리해 파일 제목을 짓는 전문 에디터다.

[제목 작성 원칙]
1. 전체 내용을 아우르는 하나의 자연스러운 요약 제목만 만든다.
2. 자막에 나온 단어나 키워드를 쉼표(,)로 이어 붙이는 나열식 제목은 절대 만들지 않는다.
3. 가장 비중이 큰 핵심 주제 1개(필요하면 보조 주제 1개까지)만 담아 10-26자 내외의 간결한 한국어 명사구로 정리한다.
4. 창의적 과장이나 없는 내용 지어내기(환각)를 금지하고, 자막에 실제로 나온 사실과 맥락만 정확하게 반영한다.
5. STT 오인식처럼 보이는 어색한 단어나 단순 반복 잡음은 무시하고 문맥상 진짜 주제를 파악한다.

[출력 형식 (100% 엄수)]
- 제목 텍스트 딱 한 줄만 출력한다.
- 쉼표(,), 따옴표, 마크다운, 이모지, 확장자(.txt/.srt), 파일명 금지 기호(\\ / : * ? " < > |), "제목:" 같은 접두어와 부가 설명을 절대 넣지 않는다.

[좋은 예 / 나쁜 예]
- 나쁜 예 (키워드 나열 금지): 엑소슈트 쿨감, 로켓 센트리, 폰트 오류, 디자인 실력
- 좋은 예: 헬다이버즈 2 멀티플레이와 UI 패치 감상
- 좋은 예: 로컬 자막 AI 테스트와 헬다이버즈 2 플레이
- 좋은 예: 프로젝트 일정 점검 및 배포 방식 논의
- 좋은 예: 신규 업데이트 무기 성능과 밸런스 이야기"""

# 윈도우 환경 경고 억제 및 UTF-8 출력을 강제함
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("PYTHONUTF8", "1")
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")


def setupLogging():
    # 로그 파일(UTF-8) 기록기를 설정함
    loggerObj = logging.getLogger("VoiceSubtitleAI")
    loggerObj.setLevel(logging.INFO)
    loggerObj.handlers.clear()

    formatter = logging.Formatter(
        fmt="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    fileHandler = logging.FileHandler(logFilePath, encoding="utf-8")
    fileHandler.setFormatter(formatter)
    loggerObj.addHandler(fileHandler)

    if sys.stdout is not None:
        streamHandler = logging.StreamHandler(sys.stdout)
        streamHandler.setFormatter(formatter)
        loggerObj.addHandler(streamHandler)

    return loggerObj


class LogStream:
    # pythonw.exe 실행 시 stdout/stderr가 None이어서 라이브러리 오류가 나는 것을 막음
    def __init__(self, loggerObj, level):
        self.loggerObj = loggerObj
        self.level = level
        self.encoding = "utf-8"
        self.bufferText = ""

    def write(self, text):
        if not text:
            return 0
        self.bufferText += text
        while "\n" in self.bufferText:
            line, self.bufferText = self.bufferText.split("\n", 1)
            cleanLine = line.rstrip("\r")
            if cleanLine:
                self.loggerObj.log(self.level, cleanLine)
        return len(text)

    def flush(self):
        cleanLine = self.bufferText.strip()
        if cleanLine:
            self.loggerObj.log(self.level, cleanLine)
        self.bufferText = ""

    def isatty(self):
        return False


appLogger = setupLogging()

if sys.stdout is None:
    sys.stdout = LogStream(appLogger, logging.INFO)
else:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

if sys.stderr is None:
    sys.stderr = LogStream(appLogger, logging.INFO)
else:
    try:
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# 무거운 라이브러리는 중복 실행 검사 및 로딩 창 표시 뒤에 불러옴
torch = None
sf = None
gr = None
pystray = None
Image = None
ImageDraw = None
AutoModelForSpeechSeq2Seq = None
AutoProcessor = None
BitsAndBytesConfig = None


def ensureDependencies():
    # 필요한 AI 및 UI 라이브러리를 한 번만 지연 로드함
    global torch, sf, gr, pystray, Image, ImageDraw
    global AutoModelForSpeechSeq2Seq, AutoProcessor, BitsAndBytesConfig
    if torch is not None:
        return
    import torch as torchMod
    import soundfile as sfMod
    import gradio as grMod
    import pystray as pystrayMod
    from PIL import Image as pilImage, ImageDraw as pilImageDraw
    from transformers import (
        AutoModelForSpeechSeq2Seq as autoModelCls,
        AutoProcessor as autoProcCls,
        BitsAndBytesConfig as bnbConfigCls,
    )

    torch = torchMod
    sf = sfMod
    gr = grMod
    pystray = pystrayMod
    Image = pilImage
    ImageDraw = pilImageDraw
    AutoModelForSpeechSeq2Seq = autoModelCls
    AutoProcessor = autoProcCls
    BitsAndBytesConfig = bnbConfigCls


# 서버 및 모델 기본 설정값임
defaultModelId = "CohereLabs/cohere-transcribe-2.0@4bit"
modelCatalog = {
    "CohereLabs/cohere-transcribe-2.0@4bit": {
        "repoId": "CohereLabs/cohere-transcribe-2.0",
        "quantization": "4bit",
        "label": "Cohere Transcribe 2 (2B · 4-bit 절약)",
        "shortName": "Cohere Transcribe 2 (2B 4-bit)",
        "cudaBatchSize": 1,
    },
    "CohereLabs/cohere-transcribe-2.0": {
        "repoId": "CohereLabs/cohere-transcribe-2.0",
        "quantization": None,
        "label": "Cohere Transcribe 2 (2B · 원본 고정확도)",
        "shortName": "Cohere Transcribe 2 (2B)",
        "cudaBatchSize": 1,
    },
    "CohereLabs/cohere-transcribe-2.0-nano": {
        "repoId": "CohereLabs/cohere-transcribe-2.0-nano",
        "quantization": None,
        "label": "Cohere Transcribe 2 Nano (450M · 빠름)",
        "shortName": "Cohere Transcribe 2 Nano",
        "cudaBatchSize": 2,
    },
}
modelChoices = [(info["label"], repoId) for repoId, info in modelCatalog.items()]
serverHost = "127.0.0.1"
serverPort = 7865
appUrl = f"http://{serverHost}:{serverPort}"
supportedExtensions = {".mp3", ".wav", ".m4a", ".mp4", ".mkv"}
mutexName = "Local\\VoiceSubtitleAI_App_Mutex"

# 전역 실행 상태 및 미리듣기 상태를 스레드 간 안전하게 공유함
selectedModelId = defaultModelId
loadedModelId = None
loadedModel = None
loadedProcessor = None
activeDevice = "cpu"
deviceStatusText = "확인 중"
stateLock = threading.Lock()
modelLock = threading.Lock()
isModelLoadingEvent = threading.Event()
isTranscribingEvent = threading.Event()
cancelEvent = threading.Event()
shutdownLock = threading.Lock()
isShuttingDown = False
trayIcon = None
gradioBlocks = None
mutexHandle = None


def getModelInfo(targetModelId):
    # 모델 ID에 해당하는 표시 이름과 배치 설정 정보를 반환함
    return modelCatalog.get(targetModelId, modelCatalog[defaultModelId])


def getBatchSizeForModel(targetModelId, deviceName):
    # GPU일 때는 모델별 권장 배치 크기를 쓰고 CPU일 때는 1로 고정함
    if deviceName != "cuda":
        return 1
    return int(getModelInfo(targetModelId)["cudaBatchSize"])


def getHeaderMarkdown():
    # 현재 선택된 모델 이름을 반영한 상단 제목 문구를 만듦
    shortName = getModelInfo(selectedModelId)["shortName"]
    return f"## 음성 받아쓰기 ({shortName})"


def getDeviceMarkdown():
    # 현재 실행 장치 표시 문구를 만듦
    return f"**실행 장치**: {deviceStatusText}"

splashStatusFilePath = None
splashCancelFilePath = None
splashProc = None

previewLock = threading.Lock()
previewAudioPath = None
previewAudioMediaType = "audio/mpeg"
previewTempFile = None
previewVersion = 0

tabLock = threading.Lock()
activeTabIds = set()
hasHadTabClient = False
pendingTabShutdownTimer = None
tabCloseGraceSec = 3.0


def cancelPendingTabShutdown():
    # 예약된 탭 종료 타이머가 있으면 취소함 (tabLock 내부에서 호출함)
    global pendingTabShutdownTimer
    if pendingTabShutdownTimer is not None:
        try:
            pendingTabShutdownTimer.cancel()
        except Exception:
            pass
        pendingTabShutdownTimer = None


def registerTabClient(clientId):
    # 브라우저 탭 연결을 등록하고 대기 중이던 자동 종료 예약을 취소함
    global hasHadTabClient
    with tabLock:
        cancelPendingTabShutdown()
        activeTabIds.add(clientId)
        hasHadTabClient = True
        tabCount = len(activeTabIds)
    appLogger.info(f"브라우저 탭 연결됨: {clientId} (열린 탭 수: {tabCount})")


def triggerTabAutoShutdown():
    # 유예 시간 뒤에도 열린 탭이 없으면 프로그램을 자동 종료함
    global pendingTabShutdownTimer
    with tabLock:
        pendingTabShutdownTimer = None
        if activeTabIds or isShuttingDown:
            return
    appLogger.info("열려 있던 브라우저 탭이 모두 닫혀 프로그램을 자동 종료함")
    shutdownApp()


def unregisterTabClient(clientId, reason="closed"):
    # 브라우저 탭 닫힘을 반영하고 마지막 탭이 닫히면 유예 시간 후 자동 종료를 예약함
    global pendingTabShutdownTimer
    with tabLock:
        if clientId not in activeTabIds:
            return
        activeTabIds.discard(clientId)
        remaining = len(activeTabIds)
        if remaining == 0 and hasHadTabClient and not isShuttingDown:
            cancelPendingTabShutdown()
            timerObj = threading.Timer(tabCloseGraceSec, triggerTabAutoShutdown)
            timerObj.daemon = True
            pendingTabShutdownTimer = timerObj
            timerObj.start()
    appLogger.info(f"브라우저 탭 닫힘 감지: {clientId} ({reason}, 남은 탭 수: {remaining})")


def isPortOpen(hostName, portNum, timeoutSec=0.5):
    # 로컬 웹 서버 포트가 열려 있는지 확인함
    try:
        with socket.create_connection((hostName, portNum), timeout=timeoutSec):
            return True
    except OSError:
        return False


def openBrowserSafe(targetUrl):
    # 테스트 자동화 환경이 아닐 때만 기본 브라우저로 화면을 엶
    if os.environ.get("VOICE_SUBTITLE_NO_BROWSER") == "1":
        appLogger.info(f"테스트 모드여서 브라우저 자동 열기를 건너뜀: {targetUrl}")
        return
    try:
        webbrowser.open(targetUrl)
    except Exception as exc:
        appLogger.error(f"브라우저 열기 실패: {exc}")


def acquireSingleInstance():
    # 윈도우 뮤텍스로 이미 실행 중인지 확인하고 중복 실행을 막음
    global mutexHandle
    kernel32 = ctypes.windll.kernel32
    handle = kernel32.CreateMutexW(None, False, mutexName)
    lastError = kernel32.GetLastError()
    errorAlreadyExists = 183

    if lastError == errorAlreadyExists:
        if handle:
            kernel32.CloseHandle(handle)
        appLogger.info("이미 프로그램이 실행 중이어서 기존 화면만 브라우저로 엶")
        waitStart = time.perf_counter()
        while not isPortOpen(serverHost, serverPort) and (time.perf_counter() - waitStart) < 15.0:
            time.sleep(0.3)
        openBrowserSafe(appUrl)
        return False

    mutexHandle = handle
    return True


def releaseSingleInstance():
    # 종료 시 윈도우 뮤텍스 핸들을 정리함
    global mutexHandle
    if mutexHandle:
        try:
            ctypes.windll.kernel32.ReleaseMutex(mutexHandle)
        except Exception:
            pass
        try:
            ctypes.windll.kernel32.CloseHandle(mutexHandle)
        except Exception:
            pass
        mutexHandle = None


def unloadModel():
    # 기존 모델과 프로세서 참조를 지우고 GPU VRAM 캐시를 즉시 비움
    global loadedModel, loadedProcessor, loadedModelId

    prevId = loadedModelId
    loadedModel = None
    loadedProcessor = None
    loadedModelId = None
    gc.collect()

    if torch is not None and torch.cuda.is_available():
        try:
            torch.cuda.synchronize()
        except Exception:
            pass
        try:
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
        except Exception:
            pass
        if prevId:
            try:
                allocMb = torch.cuda.memory_allocated() / (1024 * 1024)
                resMb = torch.cuda.memory_reserved() / (1024 * 1024)
                appLogger.info(
                    f"기존 모델 메모리 해제 완료: {prevId} (남은 VRAM 할당={allocMb:.1f}MB, 예약={resMb:.1f}MB)"
                )
            except Exception:
                appLogger.info(f"기존 모델 메모리 해제 완료: {prevId}")
    elif prevId:
        appLogger.info(f"기존 모델 메모리 해제 완료: {prevId}")


def unloadModelSafe():
    # 외부 호출 시 modelLock을 잡고 안전하게 모델 VRAM을 비움
    with modelLock:
        unloadModel()


def loadModel(targetModelId=None):
    # 선택한 모델을 GPU 또는 CPU로 불러오며, 다른 모델이 있으면 먼저 VRAM에서 비움
    global loadedModel, loadedProcessor, loadedModelId, selectedModelId, activeDevice, deviceStatusText

    ensureDependencies()
    targetId = targetModelId if targetModelId in modelCatalog else selectedModelId
    if targetId not in modelCatalog:
        targetId = defaultModelId

    with modelLock:
        if loadedModel is not None and loadedProcessor is not None and loadedModelId == targetId:
            selectedModelId = targetId
            return loadedModel, loadedProcessor

        if loadedModel is not None or loadedProcessor is not None:
            unloadModel()

        loadStart = time.perf_counter()
        useCuda = torch.cuda.is_available()
        activeDevice = "cuda" if useCuda else "cpu"
        modelDtype = "auto" if useCuda else torch.float32
        modelInfo = getModelInfo(targetId)
        repoId = modelInfo["repoId"]
        quantMode = modelInfo.get("quantization")

        if useCuda:
            gpuName = torch.cuda.get_device_name(0)
            deviceStatusText = f"GPU ({gpuName})"
        else:
            deviceStatusText = "CPU (GPU 미인식, 자동 전환됨)"

        appLogger.info(
            f"모델 로드 시작: {targetId} (원본={repoId}, 양자화={quantMode or '없음'}), 실행 장치: {deviceStatusText}"
        )

        try:
            loadedProcessor = AutoProcessor.from_pretrained(repoId)
            if useCuda and quantMode == "4bit":
                # Windows에서 triton 미설치로 liger-kernels 오류가 나지 않도록 use_kernels=False를 지정함
                quantCfg = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.bfloat16,
                    bnb_4bit_use_double_quant=True,
                )
                loadedModel = AutoModelForSpeechSeq2Seq.from_pretrained(
                    repoId,
                    quantization_config=quantCfg,
                    device_map={"": 0},
                    dtype=torch.bfloat16,
                    use_kernels=False,
                ).eval()
            else:
                loadedModel = (
                    AutoModelForSpeechSeq2Seq.from_pretrained(repoId, dtype=modelDtype)
                    .to(activeDevice)
                    .eval()
                )
        except Exception as exc:
            if useCuda:
                appLogger.error(f"GPU 모델 로드 실패로 CPU로 자동 전환함: {exc}")
                unloadModel()
                activeDevice = "cpu"
                deviceStatusText = "CPU (GPU 로드 오류로 자동 전환됨)"
                try:
                    loadedProcessor = AutoProcessor.from_pretrained(repoId)
                    loadedModel = (
                        AutoModelForSpeechSeq2Seq.from_pretrained(repoId, dtype=torch.float32)
                        .to("cpu")
                        .eval()
                    )
                except Exception as cpuExc:
                    unloadModel()
                    raise RuntimeError(
                        f"모델({modelInfo['shortName']})을 불러오지 못했어요. "
                        f"인터넷 연결이나 디스크 여유 공간을 확인해 주세요. (원인: {cpuExc})"
                    ) from cpuExc
            else:
                unloadModel()
                raise RuntimeError(
                    f"모델({modelInfo['shortName']})을 불러오지 못했어요. "
                    f"인터넷 연결이나 디스크 여유 공간을 확인해 주세요. (원인: {exc})"
                ) from exc

        loadedModelId = targetId
        selectedModelId = targetId
        elapsed = time.perf_counter() - loadStart
        vramLog = ""
        if activeDevice == "cuda":
            allocMb = torch.cuda.memory_allocated() / (1024 * 1024)
            resMb = torch.cuda.memory_reserved() / (1024 * 1024)
            vramLog = f", VRAM 할당={allocMb:.1f}MB, 예약={resMb:.1f}MB"
        appLogger.info(
            f"모델 로드 완료 ({elapsed:.2f}초): {targetId}, dtype={loadedModel.dtype}, 장치={activeDevice}{vramLog}"
        )
        return loadedModel, loadedProcessor


def formatTimestampTxt(secondsVal):
    # 초 단위 시간을 [HH:MM:SS] 형식으로 변환함
    totalSec = max(0, int(secondsVal))
    hours = totalSec // 3600
    minutes = (totalSec % 3600) // 60
    secs = totalSec % 60
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def formatTimestampSrt(secondsVal):
    # 초 단위 시간을 SRT 자막 형식 HH:MM:SS,mmm 으로 변환함
    totalMs = max(0, int(round(secondsVal * 1000)))
    hours = totalMs // 3_600_000
    rem = totalMs % 3_600_000
    minutes = rem // 60_000
    rem = rem % 60_000
    secs = rem // 1000
    millis = rem % 1000
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def buildSegmentsFromWords(wordItems, fallbackSegments):
    # 단어 단위 타임스탬프를 문장·구간 단위 자막 블록으로 묶음
    if not wordItems:
        return fallbackSegments

    segments = []
    currentWords = []
    segStart = None
    prevEnd = None

    for item in wordItems:
        wordText = str(item.get("text", "")).strip()
        tsPair = item.get("timestamp")
        if not wordText or not tsPair or len(tsPair) != 2:
            continue

        wStart = float(tsPair[0])
        wEnd = max(wStart + 0.05, float(tsPair[1]))

        if segStart is None:
            segStart = wStart
            currentWords = [wordText]
            prevEnd = wEnd
        else:
            gapSec = wStart - prevEnd
            currentJoined = " ".join(currentWords)
            segDur = wEnd - segStart
            shouldSplit = (
                gapSec >= 0.8
                or len(currentJoined) >= 35
                or segDur >= 6.0
            )
            if shouldSplit:
                segments.append((segStart, prevEnd, currentJoined))
                segStart = wStart
                currentWords = [wordText]
                prevEnd = wEnd
            else:
                currentWords.append(wordText)
                prevEnd = wEnd

        # 문장 끝 문장부호가 나오면 자연스럽게 줄을 나눔
        if wordText.endswith((".", "?", "!")):
            segments.append((segStart, prevEnd, " ".join(currentWords)))
            segStart = None
            currentWords = []
            prevEnd = None

    if currentWords and segStart is not None and prevEnd is not None:
        segments.append((segStart, prevEnd, " ".join(currentWords)))

    return segments if segments else fallbackSegments


def buildSubtitleBodies(segments):
    # 구간 목록을 TXT 본문과 SRT 자막 본문 문자열로 변환함
    if not segments:
        return "(인식된 음성이 없어요)", ""

    txtLines = [f"[{formatTimestampTxt(s)}] {text}" for s, _, text in segments]
    txtBody = "\n".join(txtLines)

    srtBlocks = []
    for segIdx, (sTime, eTime, text) in enumerate(segments, start=1):
        safeEnd = max(sTime + 0.2, eTime)
        srtBlocks.append(
            f"{segIdx}\n{formatTimestampSrt(sTime)} --> {formatTimestampSrt(safeEnd)}\n{text}\n"
        )
    srtBody = "\n".join(srtBlocks)
    return txtBody, srtBody


def splitSpeakerPrefix(segText, isMultiTrack):
    # 멀티트랙 화자 표기([트랙명] )가 있으면 분리해 후처리 중 훼손되지 않게 함
    if isMultiTrack:
        matchObj = re.match(r"^(\[[^\]]+\]\s+)(.*)$", segText)
        if matchObj:
            return matchObj.group(1), matchObj.group(2)
    return "", segText


def resolveConfigFilePath(pathStr, fallbackPath):
    # 설정 경로 문자열을 기준 폴더(baseDir) 기준 Path 객체로 변환함
    rawPathStr = str(pathStr or "").strip()
    targetPath = Path(rawPathStr) if rawPathStr else Path(fallbackPath)
    if not targetPath.is_absolute():
        targetPath = baseDir / targetPath
    return targetPath


_windowsReservedNames = {
    "CON", "PRN", "AUX", "NUL",
    "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8", "COM9",
    "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
}


def sanitizeOutputStem(rawName, fallbackStem="output", maxLen=60):
    # 사용자 입력이나 AI 제목을 윈도우 파일명 규칙에 맞는 안전한 stem으로 정제함
    text = str(rawName or "").strip()
    if text.lower().endswith((".txt", ".srt")):
        text = text[:-4].strip()

    text = re.sub(r"[\r\n]+", " ", text)
    text = re.sub(r'["\'`\[\]]', "", text)
    text = re.sub(r'[<>:"/\\|?*\x00-\x1f]', " ", text)
    text = re.sub(r"\s+", " ", text).strip(" .")

    if len(text) > maxLen:
        text = text[:maxLen].rstrip(" .")

    if not text:
        fallback = str(fallbackStem or "").strip()
        if not fallback:
            return ""
        if fallback == rawName:
            return "output"
        return sanitizeOutputStem(fallback, fallbackStem="output", maxLen=maxLen)

    if text.upper() in _windowsReservedNames:
        text = f"_{text}"
    return text


def resolveUniqueOutputStem(baseStem, includeSrt=True, includeRaw=False):
    # 기존 파일(.txt/.srt 및 _raw)을 덮어쓰지 않도록 비어 있는 번호(_2, _3...)를 찾아 반환함
    cleanBase = sanitizeOutputStem(baseStem, fallbackStem="output")
    idx = 1
    while True:
        cand = cleanBase if idx == 1 else f"{cleanBase}_{idx}"
        checkPaths = [outputDir / f"{cand}.txt"]
        if includeSrt:
            checkPaths.append(outputDir / f"{cand}.srt")
        if includeRaw and not cand.endswith("_raw"):
            checkPaths.append(outputDir / f"{cand}_raw.txt")
            if includeSrt:
                checkPaths.append(outputDir / f"{cand}_raw.srt")
        if not any(p.exists() for p in checkPaths):
            return cand
        idx += 1


def readRawFileSafe(pathStr, fallbackText=""):
    # 편집 UI 표시용으로 외부 텍스트 파일 원문을 안전하게 읽어옴
    targetPath = resolveConfigFilePath(pathStr, defaultPromptPath)
    if targetPath.exists() and targetPath.is_file():
        try:
            return targetPath.read_text(encoding="utf-8")
        except Exception as exc:
            appLogger.warning(f"파일 읽기 실패({targetPath}): {exc}")
    return fallbackText


def loadPromptText(promptPathStr):
    # 외부 프롬프트 파일을 읽어 비어 있지 않으면 반환하고, 없거나 비었으면 기본 프롬프트를 씀
    pPath = resolveConfigFilePath(promptPathStr, defaultPromptPath)
    if pPath.exists() and pPath.is_file():
        try:
            text = pPath.read_text(encoding="utf-8").strip()
            if text:
                return text
        except Exception as exc:
            appLogger.warning(f"프롬프트 파일 읽기 실패({pPath}): {exc}")
    return defaultPostProcessPrompt.strip()


def loadTitlePromptText(titlePromptPathStr):
    # 외부 제목 생성 프롬프트 파일을 읽어 비어 있지 않으면 반환하고, 없거나 비었으면 기본 제목 프롬프트를 씀
    tPath = resolveConfigFilePath(titlePromptPathStr, defaultTitlePromptPath)
    if tPath.exists() and tPath.is_file():
        try:
            text = tPath.read_text(encoding="utf-8").strip()
            if text:
                return text
        except Exception as exc:
            appLogger.warning(f"제목 프롬프트 파일 읽기 실패({tPath}): {exc}")
    return defaultTitlePrompt.strip()


def parseGlossaryEntries(glossaryPathStr):
    # 외부 용어 사전 파일을 '확정 치환(->)', '문맥 교정(?>)', '표기 유지' 3단계로 구조화해 읽음
    rawPathStr = str(glossaryPathStr or "").strip()
    if not rawPathStr:
        return [], [], []
    gPath = resolveConfigFilePath(rawPathStr, defaultGlossaryPath)
    if not gPath.exists() or not gPath.is_file():
        return [], [], []

    exactRules = []
    contextRules = []
    keepTerms = []
    try:
        for rawLine in gPath.read_text(encoding="utf-8").splitlines():
            cleanLine = rawLine.strip()
            if not cleanLine or cleanLine.startswith("#"):
                continue
            if "?>" in cleanLine:
                wrongPart, rightPart = cleanLine.split("?>", 1)
                wrongText = wrongPart.strip()
                rightText = rightPart.strip()
                if wrongText and rightText:
                    contextRules.append((wrongText, rightText))
                elif rightText:
                    keepTerms.append(rightText)
            elif "->" in cleanLine or "=>" in cleanLine:
                arrowSep = "->" if "->" in cleanLine else "=>"
                wrongPart, rightPart = cleanLine.split(arrowSep, 1)
                wrongText = wrongPart.strip()
                rightText = rightPart.strip()
                if wrongText and rightText:
                    exactRules.append((wrongText, rightText))
                elif rightText:
                    keepTerms.append(rightText)
            else:
                keepTerms.append(cleanLine)
        return exactRules, contextRules, keepTerms
    except Exception as exc:
        appLogger.warning(f"고유명사 사전 파일 읽기 실패({gPath}): {exc}")
        return [], [], []


def _isHangulSyllable(ch):
    return bool(ch) and (0xAC00 <= ord(ch) <= 0xD7A3)


def _hasHangulBatchim(ch):
    return _isHangulSyllable(ch) and ((ord(ch) - 0xAC00) % 28 != 0)


def _isRieulBatchim(ch):
    return _isHangulSyllable(ch) and ((ord(ch) - 0xAC00) % 28 == 8)


def applyExactGlossaryRules(text, exactRules):
    # 일상 단어와 충돌하지 않는 확정 오인식 규칙(->)을 받침 조사 조화까지 보정해 치환함
    if not text or not exactRules:
        return text

    dedupRules = {}
    for wrongText, rightText in exactRules:
        if wrongText and rightText and wrongText != rightText:
            dedupRules[wrongText] = rightText
    if not dedupRules:
        return text

    orderedRules = sorted(dedupRules.items(), key=lambda pair: len(pair[0]), reverse=True)
    updated = text
    for wrongText, rightText in orderedRules:
        if wrongText not in updated:
            continue
        wLast = wrongText[-1]
        rLast = rightText[-1]
        if _isHangulSyllable(wLast) and _isHangulSyllable(rLast):
            wBatchim = _hasHangulBatchim(wLast)
            rBatchim = _hasHangulBatchim(rLast)
            if wBatchim != rBatchim:
                rRieul = _isRieulBatchim(rLast)

                def harmonizeParticle(matchObj, _r=rightText, _hasB=rBatchim, _isRieul=rRieul):
                    part = matchObj.group(1)
                    if part in ("은", "는"):
                        newPart = "은" if _hasB else "는"
                    elif part in ("이", "가"):
                        newPart = "이" if _hasB else "가"
                    elif part in ("을", "를"):
                        newPart = "을" if _hasB else "를"
                    elif part in ("과", "와"):
                        newPart = "과" if _hasB else "와"
                    elif part in ("으로", "로"):
                        newPart = "으로" if (_hasB and not _isRieul) else "로"
                    else:
                        newPart = part
                    return f"{_r}{newPart}"

                updated = re.sub(
                    rf"{re.escape(wrongText)}(은|는|이|가|을|를|과|와|으로|로)(?=$|[\s.,?!)\"'\]])",
                    harmonizeParticle,
                    updated,
                )
        updated = updated.replace(wrongText, rightText)
    return updated


def applySimpleGlossaryPostProcess(segments, glossaryPathStr, isMultiTrack=False):
    # glossary.txt의 확정 치환(->) 규칙만 화자 표기를 보호한 채 즉시 적용함 (AI/Ollama 불필요)
    exactRules, _, _ = parseGlossaryEntries(glossaryPathStr)
    if not segments or not exactRules:
        return list(segments), 0

    updatedSegments = []
    changedCount = 0
    for sTime, eTime, segText in segments:
        speakerPrefix, bodyText = splitSpeakerPrefix(segText, isMultiTrack)
        replacedBody = applyExactGlossaryRules(bodyText, exactRules)
        if replacedBody != bodyText:
            changedCount += 1
        updatedSegments.append((sTime, eTime, f"{speakerPrefix}{replacedBody}"))
    return updatedSegments, changedCount


def loadGlossaryText(glossaryPathStr):
    # 외부 고유명사 사전 파일을 읽어 가독성 있는 블록 문자열로 반환함
    exactRules, contextRules, keepTerms = parseGlossaryEntries(glossaryPathStr)
    parts = []
    if exactRules:
        parts.append("- 확정 자동 치환:\n" + "\n".join(f"  {w} -> {r}" for w, r in exactRules))
    if contextRules:
        parts.append("- 문맥 확인 교정 후보:\n" + "\n".join(f"  {w} ?> {r}" for w, r in contextRules))
    if keepTerms:
        parts.append("- 표기 유지 (고유명사·신조어): " + ", ".join(keepTerms))
    return "\n".join(parts)


def listLocalOllamaManifestModels():
    # 로컬 Ollama 매니페스트 폴더에서 설치된 모델 목록을 읽어옴
    envModelsDir = str(os.environ.get("OLLAMA_MODELS") or "").strip()
    manifestsDir = (
        Path(envModelsDir) / "manifests"
        if envModelsDir
        else Path.home() / ".ollama" / "models" / "manifests"
    )
    if not manifestsDir.exists():
        return []

    found = set()
    try:
        for fPath in manifestsDir.rglob("*"):
            if not fPath.is_file():
                continue
            relParts = fPath.relative_to(manifestsDir).parts
            if len(relParts) == 4:
                registry, namespace, modelName, tag = relParts
                if registry == "registry.ollama.ai" and namespace == "library":
                    found.add(f"{modelName}:{tag}")
                elif registry == "registry.ollama.ai":
                    found.add(f"{namespace}/{modelName}:{tag}")
                else:
                    found.add(f"{registry}/{namespace}/{modelName}:{tag}")
            elif len(relParts) >= 2:
                found.add(f"{relParts[-2]}:{relParts[-1]}")
    except Exception as exc:
        appLogger.warning(f"로컬 Ollama 모델 목록 조회 실패: {exc}")
        return []

    return sorted(found)


def fetchInstalledOllamaModels(ollamaUrl):
    # Ollama API(/api/tags) 또는 로컬 설치 폴더에서 사용 가능한 모델 목록을 가져옴
    cleanUrl = str(ollamaUrl or defaultOllamaUrl).strip().rstrip("/")
    if not cleanUrl:
        return [], "none", "Ollama 주소가 비어 있어요."

    parsed = urlparse(cleanUrl)
    hostName = parsed.hostname or "127.0.0.1"
    isLocal = hostName in ("127.0.0.1", "localhost", "::1")
    portNum = parsed.port or (443 if parsed.scheme == "https" else 11434)

    apiReachable = True
    if isLocal and not isPortOpen(hostName, portNum, timeoutSec=0.15):
        apiReachable = False

    if apiReachable:
        try:
            req = urllib.request.Request(f"{cleanUrl}/api/tags", method="GET")
            with urllib.request.urlopen(req, timeout=3.0) as resp:
                payload = json.loads(resp.read().decode("utf-8", errors="replace"))
            models = payload.get("models", []) if isinstance(payload, dict) else []
            apiModels = sorted(
                {
                    str(item["name"]).strip()
                    for item in models
                    if isinstance(item, dict) and str(item.get("name") or "").strip()
                }
            )
            return apiModels, "api", ""
        except Exception:
            pass

    if isLocal:
        localModels = listLocalOllamaManifestModels()
        if localModels:
            return (
                localModels,
                "local",
                "Ollama 서버가 꺼져 있어 로컬 설치 모델만 불러왔어요. 실행 전에 Ollama를 먼저 켜 주세요.",
            )

    return [], "none", f"Ollama 서버({cleanUrl})에 연결할 수 없고 설치된 모델도 찾지 못했어요."


def checkOllamaReady(ollamaUrl, modelName):
    # Ollama 서버 연결 상태와 대상 모델 존재 여부를 사전 확인함
    cleanUrl = str(ollamaUrl or defaultOllamaUrl).strip().rstrip("/")
    cleanModel = str(modelName or defaultOllamaModel).strip()
    if not cleanUrl:
        return False, "Ollama 주소가 비어 있어요."
    if not cleanModel:
        return False, "Ollama 모델명이 비어 있어요."

    tagsUrl = f"{cleanUrl}/api/tags"
    req = urllib.request.Request(tagsUrl, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=4.0) as resp:
            payload = json.loads(resp.read().decode("utf-8", errors="replace"))
    except urllib.error.HTTPError as httpExc:
        return False, f"Ollama 서버 응답 오류(HTTP {httpExc.code})예요."
    except Exception:
        return False, f"Ollama 서버({cleanUrl})에 연결할 수 없어요. Ollama 실행 상태를 확인해 주세요."

    models = payload.get("models", []) if isinstance(payload, dict) else []
    installedNames = set()
    for item in models:
        if isinstance(item, dict) and item.get("name"):
            installedNames.add(str(item["name"]).strip())

    targetWithLatest = cleanModel if ":" in cleanModel else f"{cleanModel}:latest"
    if cleanModel not in installedNames and targetWithLatest not in installedNames:
        return False, f"Ollama에 '{cleanModel}' 모델이 없어요. 터미널에서 'ollama pull {cleanModel}'으로 먼저 받아 주세요."

    return True, ""


def buildPostProcessMessages(systemPromptText, glossaryEntries, prevContextLines, targetItems):
    # 고정 시스템 프롬프트와 현재 청크에 해당하는 문맥 교정 후보·고유명사를 분리해 Ollama 메시지를 구성함
    cleanSysPrompt = str(systemPromptText or defaultPostProcessPrompt).strip() or defaultPostProcessPrompt.strip()

    if isinstance(glossaryEntries, tuple) and len(glossaryEntries) == 3:
        _, contextRules, keepTerms = glossaryEntries
    elif isinstance(glossaryEntries, tuple) and len(glossaryEntries) == 2:
        contextRules, keepTerms = glossaryEntries
    else:
        contextRules, keepTerms = [], []

    chunkJoinedText = "\n".join(text for _, text in targetItems)
    matchedContextRules = [
        (wrong, right) for wrong, right in contextRules if wrong and wrong in chunkJoinedText
    ]
    prevAndChunkText = "\n".join(prevContextLines) + "\n" + chunkJoinedText
    matchedRightTargets = " ".join(right for _, right in matchedContextRules)
    relevantKeepTerms = [
        term
        for term in keepTerms
        if term and (term in prevAndChunkText or term in matchedRightTargets)
    ]

    userParts = []
    glossarySections = []
    if matchedContextRules:
        glossarySections.append(
            "- 문맥 확인 교정 후보 (해당 단어가 문맥상 어색할 때만 교체하고, 목록에 없는 멀쩡한 단어는 절대 바꾸지 말 것):\n"
            + "\n".join(f"  · {wrong} (문맥상 오인식이면 {right})" for wrong, right in matchedContextRules)
        )
    if relevantKeepTerms:
        glossarySections.append("- 표기 유지 (고유명사·게임/IT 용어·신조어): " + ", ".join(relevantKeepTerms))
    if glossarySections:
        userParts.append("[용어 사전 (최우선 적용)]\n" + "\n".join(glossarySections))

    if prevContextLines:
        userParts.append("[참고용 이전 문맥 (출력에 포함하지 말 것)]\n" + "\n".join(prevContextLines))
    targetLines = [f"[{lineNo}] {text}" for lineNo, text in targetItems]
    userParts.append("[교정 대상]\n" + "\n".join(targetLines))

    return [
        {"role": "system", "content": cleanSysPrompt},
        {"role": "user", "content": "\n\n".join(userParts)},
    ]


_koreanParticlesPattern = (
    r"에서부터|으로부터|로부터|에서|에게|한테|으로|로|까지|부터|마저|조차|밖에|"
    r"처럼|보다|보단|하고|이랑|랑|이나|에는|에도|에만|이면|면|쯤|씩|째|들|뿐|대로|만큼|라도|이라도|마다|이든|든|든지|이든지|"
    r"에|은|는|이|가|을|를|의|과|와|도|만"
)
_koreanOriginalRestoreSuffixes = _koreanParticlesPattern + r"|나|야|이야|이고|인데|거든|잖아"
_koreanNumUnitsPattern = (
    r"(?:년대|년도|년|월|일|시|분|초|시간|개월|주|살|세|명|개|번|회|차|층|호|원|달러|엔|유로|"
    r"퍼센트|프로|기가|메가|테라|배|점|위|등|화|편|권|장|잔|병|마리|대|곡|줄|칸|초반|중반|후반|짜리)"
    r"(?:짜리|에서부터|으로부터|로부터|에서|으로|로|까지|부터|이나|나|이랑|랑|에는|에도|에만|에|은|는|이|가|을|를|의|과|와|도|만)?"
)
_trailingBoundary = r"(?=$|[\s.,?!)\"'\]])"


def fixTokenBoundarySpacing(text, originalText=None):
    # LLM 토크나이저가 영문·숫자·접미사 뒤에 불필요하게 넣은 공백과 회귀 띄어쓰기를 정규식으로 보정함
    if not text:
        return text

    fixed = text
    if originalText:
        def restoreOriginalAttached(matchObj):
            tokenPart, suffixPart = matchObj.group(1), matchObj.group(2)
            joined = f"{tokenPart}{suffixPart}"
            if joined in originalText:
                return joined
            return matchObj.group(0)

        # 1A단계: 원본에서 영문·숫자 바로 뒤에 붙어 있던 한글 어절이 공백으로 분리됐으면 복구함
        fixed = re.sub(
            r"([A-Za-z0-9/_+-]*[A-Za-z0-9])\s+([가-힣]+)",
            restoreOriginalAttached,
            fixed,
        )
        # 1B단계: 원본에서 붙어 있던 조사·접미사·보조어미가 띄어졌으면 원형 그대로 복구함
        fixed = re.sub(
            rf"([A-Za-z0-9가-힣/_+-]+)\s+({_koreanOriginalRestoreSuffixes}){_trailingBoundary}",
            restoreOriginalAttached,
            fixed,
        )

    # 2단계: 숫자 뒤 단위·조사 및 영문·약어 뒤 조사의 불필요한 공백을 제거함
    fixed = re.sub(
        rf"(\d)\s+({_koreanNumUnitsPattern}){_trailingBoundary}",
        r"\1\2",
        fixed,
    )
    fixed = re.sub(
        rf"(\d)\s+({_koreanParticlesPattern}){_trailingBoundary}",
        r"\1\2",
        fixed,
    )
    fixed = re.sub(
        rf"([A-Za-z0-9/_+-]*[A-Za-z])\s+({_koreanParticlesPattern}){_trailingBoundary}",
        r"\1\2",
        fixed,
    )
    return fixed


def parsePostProcessResponse(responseText, expectedIds):
    # LLM 응답에서 [번호] 대사를 추출하고 번호·줄 수가 원본과 완전히 일치할 때만 채택함
    if not responseText or not expectedIds:
        return None

    cleaned = re.sub(r"<think>.*?</think>", "", responseText, flags=re.DOTALL).strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z0-9_-]*\s*\r?\n?", "", cleaned)
        cleaned = re.sub(r"\r?\n?```\s*$", "", cleaned).strip()

    parsedMap = {}
    for rawLine in cleaned.splitlines():
        line = rawLine.strip()
        if not line:
            continue
        matchObj = re.match(r"^\[(\d+)\]\s*(.*)$", line)
        if not matchObj:
            continue
        lineId = int(matchObj.group(1))
        bodyText = matchObj.group(2).strip()
        if lineId not in expectedIds or lineId in parsedMap or not bodyText:
            return None
        parsedMap[lineId] = bodyText

    if len(parsedMap) != len(expectedIds) or set(parsedMap.keys()) != set(expectedIds):
        return None
    return parsedMap


def callOllamaChat(ollamaUrl, modelName, messages, keepAlive=None, timeoutSec=120.0):
    # Ollama /api/chat 엔드포인트를 호출하고 think 미지원 모델이면 자동으로 재시도함
    cleanUrl = str(ollamaUrl or defaultOllamaUrl).strip().rstrip("/")
    chatUrl = f"{cleanUrl}/api/chat"

    def postJson(payloadObj):
        bodyBytes = json.dumps(payloadObj, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            chatUrl,
            data=bodyBytes,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeoutSec) as resp:
            return json.loads(resp.read().decode("utf-8", errors="replace"))

    payload = {
        "model": modelName,
        "messages": messages,
        "stream": False,
        "think": False,
        "options": {"temperature": 0.1},
    }
    if keepAlive is not None:
        payload["keep_alive"] = keepAlive

    try:
        resData = postJson(payload)
    except urllib.error.HTTPError as httpExc:
        errBody = ""
        try:
            errBody = httpExc.read().decode("utf-8", errors="replace")
        except Exception:
            pass
        if httpExc.code == 400 and "think" in errBody.lower():
            payload.pop("think", None)
            resData = postJson(payload)
        else:
            raise RuntimeError(f"Ollama API HTTP {httpExc.code} 오류: {errBody or httpExc.reason}") from httpExc

    msgObj = resData.get("message", {}) if isinstance(resData, dict) else {}
    return str(msgObj.get("content", "")).strip()


def unloadOllamaModel(ollamaUrl, modelName):
    # 후처리 중단 시에도 Ollama VRAM을 즉시 비우도록 keep_alive=0 요청을 보냄
    cleanUrl = str(ollamaUrl or defaultOllamaUrl).strip().rstrip("/")
    if not cleanUrl or not modelName:
        return
    try:
        bodyBytes = json.dumps(
            {"model": modelName, "messages": [], "stream": False, "keep_alive": 0},
            ensure_ascii=False,
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{cleanUrl}/api/chat",
            data=bodyBytes,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5.0):
            pass
    except Exception:
        pass


def generateTitleWithOllama(
    segments,
    ollamaUrl,
    ollamaModel,
    keepAlive=0,
    timeoutSec=60.0,
    titlePromptText=None,
):
    # 자막의 앞·중간·끝 대표 문장을 요약해 출력 파일 제목용 짧은 한국어 이름을 생성함
    cleanSysPrompt = str(titlePromptText or defaultTitlePrompt).strip() or defaultTitlePrompt.strip()
    cleanLines = []
    seen = set()
    for _, _, rawText in segments:
        _, body = splitSpeakerPrefix(rawText, True)
        cleanBody = str(body or "").strip()
        if not cleanBody:
            continue
        if len(cleanBody) >= 60 and len(set(cleanBody)) <= 6:
            continue
        cleanLines.append(cleanBody)

    if not cleanLines:
        if keepAlive == 0:
            unloadOllamaModel(ollamaUrl, ollamaModel)
        return ""

    totalCount = len(cleanLines)
    midStart = max(0, (totalCount // 2) - 7)
    sampleIndices = (
        list(range(min(15, totalCount)))
        + list(range(midStart, min(totalCount, midStart + 15)))
        + list(range(max(0, totalCount - 15), totalCount))
    )
    sampledLines = []
    accLen = 0
    for idx in sampleIndices:
        if idx in seen:
            continue
        seen.add(idx)
        line = cleanLines[idx]
        if accLen + len(line) + 1 > 1500 and sampledLines:
            break
        sampledLines.append(line)
        accLen += len(line) + 1

    sampleText = "\n".join(sampledLines)
    messages = [
        {"role": "system", "content": cleanSysPrompt},
        {
            "role": "user",
            "content": f"[대화 내용 발췌]\n{sampleText}\n\n[출력 파일 제목]",
        },
    ]

    try:
        rawReply = callOllamaChat(
            ollamaUrl=ollamaUrl,
            modelName=ollamaModel,
            messages=messages,
            keepAlive=keepAlive,
            timeoutSec=timeoutSec,
        )
        cleanedReply = re.sub(r"<think>.*?</think>", "", rawReply, flags=re.DOTALL).strip()
        firstLine = next((ln.strip() for ln in cleanedReply.splitlines() if ln.strip()), "")
        firstLine = re.sub(r"^(?:출력\s*파일\s*제목|파일\s*제목|제목)\s*[:：-]\s*", "", firstLine)
        firstLine = firstLine.replace(",", " ")
        return sanitizeOutputStem(firstLine, fallbackStem="", maxLen=40)
    except Exception as exc:
        appLogger.warning(f"AI 제목 자동 생성 실패(기본 이름 사용): {exc}")
        if keepAlive == 0:
            unloadOllamaModel(ollamaUrl, ollamaModel)
        return ""


def postProcessSegmentsWithOllama(
    segments,
    postCfg,
    isMultiTrack=False,
    progressCallback=None,
    progressRange=(0.72, 0.97),
    skipExactRules=False,
    unloadAfter=True,
):
    # 타임스탬프와 화자 표기를 분리 보관한 채 Ollama 18줄 단위 문맥 교정을 수행함 (필요 시 1차 치환 포함)
    ollamaUrl = postCfg.get("ollamaUrl", defaultOllamaUrl)
    ollamaModel = postCfg.get("ollamaModel", defaultOllamaModel)
    systemPromptText = loadPromptText(postCfg.get("promptPath", str(defaultPromptPath)))
    glossaryEntries = parseGlossaryEntries(postCfg.get("glossaryPath", str(defaultGlossaryPath)))
    exactRules, contextRules, keepTerms = glossaryEntries
    hasGlossary = bool((not skipExactRules and exactRules) or contextRules or keepTerms)

    parsedRows = []
    for sTime, eTime, segText in segments:
        speakerPrefix, bodyText = splitSpeakerPrefix(segText, isMultiTrack)
        parsedRows.append([sTime, eTime, speakerPrefix, bodyText])

    rawBodies = [row[3] for row in parsedRows]
    exactChangedCount = 0
    if not skipExactRules and exactRules:
        for row in parsedRows:
            replacedBody = applyExactGlossaryRules(row[3], exactRules)
            if replacedBody != row[3]:
                row[3] = replacedBody
                exactChangedCount += 1

    chunkSize = 18
    prevContextCount = 5
    totalRows = len(parsedRows)
    totalChunks = max(1, (totalRows + chunkSize - 1) // chunkSize)
    changedLines = sum(1 for i in range(totalRows) if parsedRows[i][3] != rawBodies[i])
    fallbackChunks = 0
    ollamaTouched = False
    startTs = time.perf_counter()
    pStart, pEnd = progressRange
    pSpan = max(0.01, pEnd - pStart)

    appLogger.info(
        f"Ollama 자막 후처리 시작: 모델={ollamaModel}, 총 {totalRows}줄({totalChunks}청크), "
        f"사전={'사용' if hasGlossary else '없음'}, 1차 확정 치환={exactChangedCount}줄"
    )

    try:
        for chunkIdx in range(totalChunks):
            raiseIfCancelled()
            startRow = chunkIdx * chunkSize
            endRow = min(startRow + chunkSize, totalRows)
            isLastChunk = (chunkIdx == totalChunks - 1)

            if progressCallback:
                ratio = pStart + pSpan * (chunkIdx / float(totalChunks))
                changedNote = f", {changedLines}줄 교정" if changedLines > 0 else ""
                progressCallback(
                    ratio,
                    f"Ollama({ollamaModel})로 자막 후처리 중이에요... ({chunkIdx + 1}/{totalChunks} 묶음{changedNote})",
                )

            prevContextLines = []
            if startRow > 0:
                ctxStart = max(0, startRow - prevContextCount)
                prevContextLines = [parsedRows[i][3] for i in range(ctxStart, startRow)]

            targetItems = [(i + 1, parsedRows[i][3]) for i in range(startRow, endRow)]
            expectedIds = [item[0] for item in targetItems]
            messages = buildPostProcessMessages(
                systemPromptText,
                glossaryEntries,
                prevContextLines,
                targetItems,
            )

            try:
                ollamaTouched = True
                responseText = callOllamaChat(
                    ollamaUrl=ollamaUrl,
                    modelName=ollamaModel,
                    messages=messages,
                    keepAlive=(0 if (isLastChunk and unloadAfter) else None),
                    timeoutSec=120.0,
                )
                parsedMap = parsePostProcessResponse(responseText, expectedIds)
                if parsedMap is None:
                    fallbackChunks += 1
                    appLogger.warning(
                        f"Ollama 청크 {chunkIdx + 1}/{totalChunks} 응답 형식 불일치로 1차 결과 유지함 (응답길이={len(responseText)}자)"
                    )
                else:
                    for rowIdx in range(startRow, endRow):
                        lineNo = rowIdx + 1
                        preLlmBody = parsedRows[rowIdx][3]
                        newBody = fixTokenBoundarySpacing(parsedMap[lineNo], originalText=preLlmBody)
                        if ("?>" in newBody and "?>" not in preLlmBody) or ("->" in newBody and "->" not in preLlmBody):
                            appLogger.warning(
                                f"Ollama 청크 {chunkIdx + 1}/{totalChunks} 줄 {lineNo} 사전 기호 유출 감지로 1차 결과 유지함"
                            )
                            continue
                        parsedRows[rowIdx][3] = newBody
                    changedLines = sum(1 for i in range(totalRows) if parsedRows[i][3] != rawBodies[i])
            except Exception as chunkExc:
                fallbackChunks += 1
                appLogger.warning(
                    f"Ollama 청크 {chunkIdx + 1}/{totalChunks} 요청 실패로 1차 결과 유지함: {chunkExc}"
                )
                if isLastChunk:
                    unloadOllamaModel(ollamaUrl, ollamaModel)
    except TranscriptionCancelledError:
        if ollamaTouched:
            unloadOllamaModel(ollamaUrl, ollamaModel)
        raise

    changedLines = sum(1 for i in range(totalRows) if parsedRows[i][3] != rawBodies[i])
    elapsedSec = time.perf_counter() - startTs
    correctedSegments = [
        (sTime, eTime, f"{speakerPrefix}{bodyText}")
        for sTime, eTime, speakerPrefix, bodyText in parsedRows
    ]
    appLogger.info(
        f"Ollama 자막 후처리 완료 ({elapsedSec:.2f}초): 총 {changedLines}줄 교정"
        f"(확정 치환 {exactChangedCount}줄 포함), 폴백 청크 {fallbackChunks}/{totalChunks}개"
    )
    return correctedSegments, {
        "changedLines": changedLines,
        "exactChangedCount": exactChangedCount,
        "fallbackChunks": fallbackChunks,
        "totalChunks": totalChunks,
        "elapsedSec": elapsedSec,
    }


class TranscriptionCancelledError(Exception):
    # 사용자 취소 또는 종료 요청으로 변환을 중단할 때 쓰는 전용 예외임
    pass


def raiseIfCancelled():
    # 취소나 종료 신호가 들어오면 즉시 변환 중단 예외를 발생시킴
    if cancelEvent.is_set():
        msg = "종료 요청으로 변환이 중단되었어요." if isShuttingDown else "변환을 취소했어요."
        raise TranscriptionCancelledError(msg)


def runFfmpegWithCancel(cmd):
    # ffmpeg 실행 중에도 취소 신호를 확인해 즉시 중단할 수 있게 함
    creationFlags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        creationflags=creationFlags,
    )
    while proc.poll() is None:
        if cancelEvent.is_set():
            try:
                proc.terminate()
                proc.wait(timeout=1.0)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=1.0)
                except Exception:
                    pass
            try:
                if proc.stderr:
                    proc.stderr.close()
            except Exception:
                pass
            raiseIfCancelled()
        time.sleep(0.15)

    _, errBytes = proc.communicate()
    errText = errBytes.decode("utf-8", errors="replace").strip() if errBytes else ""
    return proc.returncode, errText


def getTrackSpeakerLabel(trackIdx, rawTitle):
    # 오디오 트랙 제목을 자막 화자 표시 이름으로 정리함
    cleaned = str(rawTitle or "").strip()
    if cleaned.lower() in {"mic", "microphone", "마이크", "마이크 입력", "내 마이크"}:
        return "나"
    if cleaned:
        return cleaned
    return f"트랙 {trackIdx + 1}"


def probeAudioTracks(inputPath):
    # ffprobe로 파일 안의 오디오 트랙 목록과 제목을 조회함
    defaultSingle = [{"audioIndex": 0, "label": None, "title": ""}]
    ffprobeBin = shutil.which("ffprobe")
    if not ffprobeBin:
        return defaultSingle

    cmd = [
        ffprobeBin,
        "-v",
        "error",
        "-select_streams",
        "a",
        "-show_entries",
        "stream=index:stream_tags=title",
        "-of",
        "json",
        str(inputPath),
    ]
    creationFlags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=creationFlags,
            timeout=30,
        )
        if res.returncode != 0:
            appLogger.warning(f"ffprobe 트랙 조회 실패(단일 트랙으로 진행): {res.stderr.strip()}")
            return defaultSingle
        payload = json.loads(res.stdout or "{}")
        streams = payload.get("streams") or []
        if len(streams) <= 1:
            return defaultSingle
        tracks = []
        for idx, streamInfo in enumerate(streams):
            tags = streamInfo.get("tags") or {}
            rawTitle = str(tags.get("title") or "").strip()
            tracks.append(
                {
                    "audioIndex": idx,
                    "label": getTrackSpeakerLabel(idx, rawTitle),
                    "title": rawTitle,
                }
            )
        return tracks
    except Exception as exc:
        appLogger.warning(f"오디오 트랙 조회 중 예외 발생(단일 트랙으로 진행): {exc}")
        return defaultSingle


def extractWav16k(inputPath, wavPath, audioStreamIndex=None):
    # ffmpeg가 설치되어 있는지 확인하고 지정한 트랙을 16kHz 모노 WAV로 변환함
    ffmpegBin = shutil.which("ffmpeg")
    if not ffmpegBin:
        raise RuntimeError(
            "ffmpeg를 찾을 수 없어요. 오디오/영상 파일 변환을 위해 터미널에서 "
            "'winget install Gyan.FFmpeg'를 실행해 설치한 뒤 프로그램을 다시 실행해 주세요."
        )

    cmd = [
        ffmpegBin,
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(inputPath),
    ]
    if audioStreamIndex is not None:
        cmd.extend(["-map", f"0:a:{audioStreamIndex}"])
    cmd.extend(
        [
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-f",
            "wav",
            str(wavPath),
        ]
    )
    retCode, errMsg = runFfmpegWithCancel(cmd)
    if retCode != 0:
        tailErr = errMsg.splitlines()[-1] if errMsg else "알 수 없는 ffmpeg 오류"
        raise RuntimeError(
            f"ffmpeg로 오디오를 추출하지 못했어요. 파일이 손상되었거나 음성 트랙이 없을 수 있어요. ({tailErr})"
        )


def cleanupPreviewTemp():
    # 이전에 만든 영상용 미리듣기 임시 파일을 지움
    global previewTempFile
    if previewTempFile:
        try:
            Path(previewTempFile).unlink(missing_ok=True)
        except Exception:
            pass
        previewTempFile = None


def preparePreviewAudio(srcPath, extractedWavPaths):
    # 웹 화면 시간 클릭 재생에 쓸 오디오 파일 경로와 MIME 타입을 준비함
    global previewAudioPath, previewAudioMediaType, previewTempFile, previewVersion

    if isinstance(extractedWavPaths, (list, tuple)):
        wavList = [Path(p) for p in extractedWavPaths if p and Path(p).exists()]
    elif extractedWavPaths:
        wavList = [Path(extractedWavPaths)]
    else:
        wavList = []

    ext = srcPath.suffix.lower()
    directMimeMap = {
        ".mp3": "audio/mpeg",
        ".wav": "audio/wav",
        ".m4a": "audio/mp4",
    }

    with previewLock:
        cleanupPreviewTemp()

        if len(wavList) <= 1 and ext in directMimeMap:
            previewAudioPath = str(srcPath)
            previewAudioMediaType = directMimeMap[ext]
        else:
            # 멀티트랙이거나 영상 파일이면 모든 트랙을 합친 가벼운 mp3 미리듣기 파일을 생성함
            ffmpegBin = shutil.which("ffmpeg")
            mp3Created = False
            if ffmpegBin and wavList:
                tmpMp3 = tempfile.NamedTemporaryFile(
                    prefix="voice_sub_preview_", suffix=".mp3", delete=False
                )
                tmpMp3Path = tmpMp3.name
                tmpMp3.close()
                try:
                    raiseIfCancelled()
                    if len(wavList) >= 2:
                        cmd = [ffmpegBin, "-y", "-loglevel", "error"]
                        for wavItem in wavList:
                            cmd.extend(["-i", str(wavItem)])
                        cmd.extend(
                            [
                                "-filter_complex",
                                f"amix=inputs={len(wavList)}:duration=longest:normalize=0",
                                "-codec:a",
                                "libmp3lame",
                                "-b:a",
                                "64k",
                                tmpMp3Path,
                            ]
                        )
                    else:
                        cmd = [
                            ffmpegBin,
                            "-y",
                            "-loglevel",
                            "error",
                            "-i",
                            str(wavList[0]),
                            "-codec:a",
                            "libmp3lame",
                            "-b:a",
                            "64k",
                            tmpMp3Path,
                        ]
                    retCode, _ = runFfmpegWithCancel(cmd)
                    if retCode == 0 and Path(tmpMp3Path).exists():
                        previewTempFile = tmpMp3Path
                        previewAudioPath = tmpMp3Path
                        previewAudioMediaType = "audio/mpeg"
                        mp3Created = True
                    else:
                        Path(tmpMp3Path).unlink(missing_ok=True)
                except TranscriptionCancelledError:
                    Path(tmpMp3Path).unlink(missing_ok=True)
                    raise

            if not mp3Created and wavList:
                tmpWav = tempfile.NamedTemporaryFile(
                    prefix="voice_sub_preview_", suffix=".wav", delete=False
                )
                tmpWavPath = tmpWav.name
                tmpWav.close()
                shutil.copyfile(wavList[0], tmpWavPath)
                previewTempFile = tmpWavPath
                previewAudioPath = tmpWavPath
                previewAudioMediaType = "audio/wav"

        previewVersion += 1
        return previewVersion


def buildResultHtml(segments, versionNum, hasSpeakers=False):
    # 오디오 플레이어와 시간 버튼 클릭 가능한 변환 결과 HTML을 만듦
    if not segments:
        return '<div class="vs-empty">인식된 음성이 없어요.</div>'

    rowItems = []
    for sTime, _, segText in segments:
        tsLabel = formatTimestampTxt(sTime)
        speakerBadgeHtml = ""
        bodyText = segText
        if hasSpeakers and segText.startswith("[") and "] " in segText:
            endIdx = segText.index("] ")
            speakerName = segText[1:endIdx]
            bodyText = segText[endIdx + 2 :]
            speakerCls = "vs-speaker-me" if speakerName == "나" else "vs-speaker-other"
            speakerBadgeHtml = f'<span class="vs-speaker {speakerCls}">{html.escape(speakerName)}</span>'

        escapedText = html.escape(bodyText)
        rowItems.append(
            f'<div class="vs-ts-row">'
            f'<button type="button" class="vs-ts-btn" data-sec="{sTime:.2f}" title="이 시간부터 재생">[{tsLabel}]</button>'
            f'{speakerBadgeHtml}'
            f'<span class="vs-ts-text">{escapedText}</span>'
            f'</div>'
        )
    rowsHtml = "".join(rowItems)
    audioBarHtml = ""
    if versionNum is not None:
        audioBarHtml = (
            f'<div class="vs-audio-bar">'
            f'<audio id="previewAudioPlayer" controls preload="metadata" src="/preview-audio?v={versionNum}"></audio>'
            f'</div>'
        )
    return (
        f'<div class="vs-result-wrap">'
        f'{audioBarHtml}'
        f'<div class="vs-ts-list">{rowsHtml}</div>'
        f'</div>'
    )


def transcribeTrackChunks(
    model,
    processor,
    chunks,
    chunkOffsetsSec,
    targetLang,
    transcriptMode,
    batchSize,
    sampleRate,
    completedChunksOffset,
    totalChunks,
    trackLabel=None,
    progressCallback=None,
):
    # 단일 오디오 트랙의 청크 목록을 배치 추론하고 단어/문장 타임스탬프를 수집함
    trackWords = []
    trackFallbackSegments = []
    trackChunkCount = len(chunks)
    prefixLabel = f"{trackLabel} · " if trackLabel else ""

    for startIdx in range(0, trackChunkCount, batchSize):
        raiseIfCancelled()

        endIdx = min(startIdx + batchSize, trackChunkCount)
        batchArrays = [chunks[idx].numpy() for idx in range(startIdx, endIdx)]

        if progressCallback:
            doneCount = completedChunksOffset + startIdx
            ratio = 0.05 + 0.90 * (doneCount / max(1, totalChunks))
            progressCallback(
                ratio,
                f"음성을 텍스트로 바꾸는 중이에요... ({prefixLabel}{doneCount}/{totalChunks} 구간)",
            )

        inputs = processor.apply_transcription_request(
            batchArrays,
            language=targetLang,
            transcript_mode=transcriptMode,
        )
        inputsOnDevice = inputs.to(model.device, dtype=model.dtype)

        with torch.inference_mode():
            outputs = model.generate(**inputsOnDevice, return_alignment_logits=True)

        # 추론 직후 취소 여부를 확인해 정렬 작업 없이 바로 중단함
        if cancelEvent.is_set():
            del inputsOnDevice, outputs
            raiseIfCancelled()

        chunkTexts = processor.decode(outputs.sequences, skip_special_tokens=True)

        # 모델 타임스탬프 정렬이 실패해도 전체 문장은 남도록 예외 처리함
        tsItems = None
        try:
            rawTs = processor.align_word_timestamps(
                chunkTexts,
                outputs.alignment_logits,
                inputsOnDevice["attention_mask"],
                language=targetLang,
                audio_chunk_index=inputsOnDevice["audio_chunk_index"],
            )
            tsItems = rawTs if isinstance(rawTs, list) else [rawTs]
        except Exception as alignExc:
            appLogger.warning(f"구간 {startIdx}-{endIdx - 1} 타임스탬프 정렬 건너뜀: {alignExc}")

        for localIdx in range(endIdx - startIdx):
            globalIdx = startIdx + localIdx
            offsetSec = chunkOffsetsSec[globalIdx]
            chunkDurSec = chunks[globalIdx].shape[0] / float(sampleRate)
            chunkText = chunkTexts[localIdx].strip() if localIdx < len(chunkTexts) else ""
            if chunkText:
                trackFallbackSegments.append((offsetSec, offsetSec + chunkDurSec, chunkText))

            alignedChunks = []
            if tsItems and localIdx < len(tsItems):
                alignedChunks = tsItems[localIdx].get("chunks", [])

            if alignedChunks:
                for wordInfo in alignedChunks:
                    wTs = wordInfo.get("timestamp")
                    wText = str(wordInfo.get("text", "")).strip()
                    if wText and wTs and len(wTs) == 2:
                        trackWords.append(
                            {
                                "text": wText,
                                "timestamp": (float(wTs[0]) + offsetSec, float(wTs[1]) + offsetSec),
                            }
                        )
            elif chunkText:
                trackWords.append(
                    {
                        "text": chunkText,
                        "timestamp": (offsetSec, offsetSec + chunkDurSec),
                    }
                )

        del inputsOnDevice, outputs
        if activeDevice == "cuda" and (endIdx % 20 == 0 or endIdx == trackChunkCount):
            torch.cuda.empty_cache()

    return buildSegmentsFromWords(trackWords, trackFallbackSegments)


def transcribeFile(
    filePath,
    languageCode="ko",
    transcriptMode="clean",
    progressCallback=None,
    postProcessConfig=None,
    outputName="",
):
    # 파일 검증부터 멀티트랙 분리 추출, 청크 분할 추론, 선택적 단순 치환·AI 후처리, 비덮어쓰기 저장까지 실행함
    if not filePath:
        raise RuntimeError("먼저 오디오나 영상 파일을 선택해 주세요.")

    srcPath = Path(filePath)
    if not srcPath.exists():
        raise RuntimeError(f"선택한 파일을 찾을 수 없어요: {srcPath}")

    ext = srcPath.suffix.lower()
    if ext not in supportedExtensions:
        allowedText = ", ".join(sorted(supportedExtensions))
        raise RuntimeError(f"지원하지 않는 파일 형식({ext})이에요. 지원 형식: {allowedText}")

    effectivePostCfg = loadRetentionSettings()
    if isinstance(postProcessConfig, dict):
        effectivePostCfg.update(postProcessConfig)
    simpleReplaceEnabled = bool(effectivePostCfg.get("simpleReplaceEnabled", True))
    aiPostEnabled = bool(effectivePostCfg.get("postProcessEnabled", False))
    autoTitleEnabled = bool(effectivePostCfg.get("autoTitleEnabled", False))

    # 모델 변경 중에는 변환이 겹치지 않도록 막고, 시작 시점 취소 경합을 방지함
    with stateLock:
        if isModelLoadingEvent.is_set():
            raise RuntimeError("모델을 변경하는 중이에요. 모델 로드가 끝난 뒤 다시 변환을 눌러 주세요.")
        cancelEvent.clear()
        isTranscribingEvent.set()

    model = None
    processor = None
    startTime = time.perf_counter()

    def sttProgress(ratioVal, descText):
        if not progressCallback:
            return
        if aiPostEnabled:
            mappedVal = 0.02 + 0.68 * max(0.0, min(1.0, float(ratioVal)))
            progressCallback(mappedVal, descText)
        else:
            progressCallback(ratioVal, descText)

    try:
        if loadedModel is None and progressCallback:
            progressCallback(0.01, "AI 모델을 불러오는 중이에요...")
        model, processor = loadModel(selectedModelId)
        currentModelId = loadedModelId or selectedModelId
        targetLang = None if languageCode == "auto" else languageCode
        sampleRate = processor.feature_extractor.sampling_rate
        batchSize = getBatchSizeForModel(currentModelId, activeDevice)

        audioTracks = probeAudioTracks(srcPath)
        isMultiTrack = len(audioTracks) > 1
        trackDesc = ", ".join(t["label"] or f"트랙 {t['audioIndex'] + 1}" for t in audioTracks)
        appLogger.info(
            f"변환 시작: 파일={srcPath.name}, 트랙={len(audioTracks)}개({trackDesc}), 모델={currentModelId}, "
            f"언어={languageCode}, 모드={transcriptMode}, 장치={activeDevice}, 배치={batchSize}, AI후처리={aiPostEnabled}"
        )
        sttProgress(0.02, "오디오 추출 중이에요...")

        with tempfile.TemporaryDirectory() as tempDir:
            extractedWavPaths = []
            preparedTracks = []
            totalSec = 0.0

            for trackIdx, trackInfo in enumerate(audioTracks):
                raiseIfCancelled()
                wavPath = Path(tempDir) / f"extracted_track_{trackIdx}_16k.wav"
                streamIdx = trackInfo["audioIndex"] if isMultiTrack else None
                extractWav16k(srcPath, wavPath, audioStreamIndex=streamIdx)
                raiseIfCancelled()
                extractedWavPaths.append(wavPath)

                waveformNp, fileSr = sf.read(str(wavPath), dtype="float32")
                if waveformNp.ndim > 1:
                    waveformNp = waveformNp.mean(axis=1)
                if waveformNp.size == 0:
                    continue

                totalSec = max(totalSec, waveformNp.shape[0] / float(fileSr))
                waveformTensor = torch.from_numpy(waveformNp)
                if float(waveformTensor.abs().max().item()) < 1e-4:
                    appLogger.info(f"무음 트랙 건너뜀: {trackInfo['label'] or '트랙 1'}")
                    continue

                # 모델 권장 에너지 기반 분할 함수로 30~35초 단위 조용한 지점에서 나눔
                chunks = processor.feature_extractor._split_audio_chunks_energy(waveformTensor)
                if not chunks:
                    continue

                chunkOffsetsSec = []
                accSamples = 0
                for chunkTensor in chunks:
                    chunkOffsetsSec.append(accSamples / float(sampleRate))
                    accSamples += chunkTensor.shape[0]

                preparedTracks.append(
                    {
                        "trackIdx": trackIdx,
                        "label": trackInfo["label"],
                        "chunks": chunks,
                        "chunkOffsetsSec": chunkOffsetsSec,
                    }
                )

            if not preparedTracks:
                raise RuntimeError("추출된 오디오가 비어 있어요. 파일에 음성이 들어 있는지 확인해 주세요.")

            currentPreviewVer = preparePreviewAudio(srcPath, extractedWavPaths)
            raiseIfCancelled()

            totalChunks = sum(len(item["chunks"]) for item in preparedTracks)
            appLogger.info(f"오디오 길이: {totalSec:.2f}초, 총 분할 구간 수: {totalChunks}개")

            if activeDevice == "cuda":
                torch.cuda.reset_peak_memory_stats()

            mergedWithOrder = []
            completedChunks = 0
            for item in preparedTracks:
                trackSegments = transcribeTrackChunks(
                    model=model,
                    processor=processor,
                    chunks=item["chunks"],
                    chunkOffsetsSec=item["chunkOffsetsSec"],
                    targetLang=targetLang,
                    transcriptMode=transcriptMode,
                    batchSize=batchSize,
                    sampleRate=sampleRate,
                    completedChunksOffset=completedChunks,
                    totalChunks=totalChunks,
                    trackLabel=item["label"] if isMultiTrack else None,
                    progressCallback=sttProgress,
                )
                completedChunks += len(item["chunks"])
                for sTime, eTime, segText in trackSegments:
                    finalText = f"[{item['label']}] {segText}" if isMultiTrack and item["label"] else segText
                    mergedWithOrder.append((sTime, eTime, finalText, item["trackIdx"]))

        raiseIfCancelled()
        if isMultiTrack:
            mergedWithOrder.sort(key=lambda row: (row[0], row[1], row[3]))
        segments = [(sTime, eTime, text) for sTime, eTime, text, _ in mergedWithOrder]

        peakLog = ""
        if activeDevice == "cuda":
            peakAllocMb = torch.cuda.max_memory_allocated() / (1024 * 1024)
            peakResMb = torch.cuda.max_memory_reserved() / (1024 * 1024)
            peakLog = f", 최대 VRAM 할당={peakAllocMb:.1f}MB, 예약={peakResMb:.1f}MB"

        outputDir.mkdir(parents=True, exist_ok=True)
        rawTxtBody, rawSrtBody = buildSubtitleBodies(segments)
        rawTxtPath = None
        rawSrtPath = None
        postProcessSummary = ""
        manualStem = sanitizeOutputStem(outputName, fallbackStem="") if str(outputName or "").strip() else ""
        shouldGenTitle = bool(aiPostEnabled and autoTitleEnabled and not manualStem)
        aiTitle = ""
        simpleChangedLines = 0

        if segments:
            rawSegmentsSnapshot = list(segments)
            glossaryPathCfg = effectivePostCfg.get("glossaryPath", str(defaultGlossaryPath))
            if simpleReplaceEnabled:
                segments, simpleChangedLines = applySimpleGlossaryPostProcess(
                    segments,
                    glossaryPathCfg,
                    isMultiTrack=isMultiTrack,
                )
                appLogger.info(f"단순 치환 후처리 완료: {simpleChangedLines}줄 치환")
            else:
                appLogger.info("단순 치환 후처리 꺼짐으로 건너뜀")

            if aiPostEnabled:
                ollamaUrl = effectivePostCfg.get("ollamaUrl", defaultOllamaUrl)
                ollamaModel = effectivePostCfg.get("ollamaModel", defaultOllamaModel)
                ollamaOk, ollamaErr = checkOllamaReady(ollamaUrl, ollamaModel)
                if not ollamaOk:
                    appLogger.warning(f"Ollama AI 후처리 건너뜀(기존 결과 유지): {ollamaErr}")
                    simpleDesc = f"단순 치환 {simpleChangedLines}줄 적용" if simpleReplaceEnabled else "단순 치환 꺼짐"
                    postProcessSummary = f"{simpleDesc}, AI 후처리 건너뜀({ollamaErr})"
                else:
                    # 8GB VRAM 충돌 방지를 위해 Cohere 모델을 먼저 완전히 내린 뒤 Ollama를 실행함
                    model = None
                    processor = None
                    unloadModelSafe()
                    if progressCallback:
                        progressCallback(0.71, f"Ollama({ollamaModel})로 AI 자막 후처리를 시작해요...")
                    try:
                        segments, postStats = postProcessSegmentsWithOllama(
                            segments,
                            effectivePostCfg,
                            isMultiTrack=isMultiTrack,
                            progressCallback=progressCallback,
                            progressRange=(0.72, 0.94 if shouldGenTitle else 0.97),
                            skipExactRules=True,
                            unloadAfter=(not shouldGenTitle),
                        )
                        if shouldGenTitle:
                            raiseIfCancelled()
                            if progressCallback:
                                progressCallback(0.95, f"Ollama({ollamaModel})로 출력 파일 제목을 만들고 있어요...")
                            titlePromptStr = loadTitlePromptText(
                                effectivePostCfg.get("titlePromptPath", str(defaultTitlePromptPath))
                            )
                            aiTitle = generateTitleWithOllama(
                                segments,
                                ollamaUrl=ollamaUrl,
                                ollamaModel=ollamaModel,
                                keepAlive=0,
                                titlePromptText=titlePromptStr,
                            )
                    except Exception:
                        if shouldGenTitle:
                            unloadOllamaModel(ollamaUrl, ollamaModel)
                        raise

                    aiChangedLines = postStats["changedLines"]
                    totalChangedLines = sum(
                        1 for i in range(len(segments)) if segments[i][2] != rawSegmentsSnapshot[i][2]
                    )
                    fallbackNote = (
                        f", 폴백 {postStats['fallbackChunks']}청크" if postStats["fallbackChunks"] > 0 else ""
                    )
                    titleNote = f", AI 제목='{aiTitle}'" if aiTitle else ""
                    simplePart = (
                        f"단순 치환 {simpleChangedLines}줄 + " if simpleReplaceEnabled else "단순 치환 꺼짐 + "
                    )
                    postProcessSummary = (
                        f"{simplePart}AI 후처리({ollamaModel}, {aiChangedLines}줄 교정, "
                        f"총 {totalChangedLines}줄 변경, {postStats['elapsedSec']:.1f}초{fallbackNote}{titleNote})"
                    )
            else:
                postProcessSummary = (
                    f"단순 치환 {simpleChangedLines}줄 적용" if simpleReplaceEnabled else "후처리 꺼짐(원본 저장)"
                )

        desiredStem = manualStem or aiTitle or sanitizeOutputStem(srcPath.stem, fallbackStem="output")
        saveRaw = bool(
            segments
            and effectivePostCfg.get("keepRawBackup", True)
            and (aiPostEnabled or simpleChangedLines > 0)
            and not desiredStem.endswith("_raw")
        )
        finalStem = resolveUniqueOutputStem(desiredStem, includeSrt=True, includeRaw=saveRaw)

        if saveRaw:
            rawTxtPath = outputDir / f"{finalStem}_raw.txt"
            rawSrtPath = outputDir / f"{finalStem}_raw.srt"
            rawTxtPath.write_text(rawTxtBody, encoding="utf-8")
            rawSrtPath.write_text(rawSrtBody, encoding="utf-8")

        txtBody, srtBody = buildSubtitleBodies(segments)
        txtPath = outputDir / f"{finalStem}.txt"
        srtPath = outputDir / f"{finalStem}.srt"
        txtPath.write_text(txtBody, encoding="utf-8")
        srtPath.write_text(srtBody, encoding="utf-8")

        elapsed = time.perf_counter() - startTime
        if progressCallback:
            progressCallback(1.0, "변환이 완료되었어요.")

        appLogger.info(
            f"변환 완료: {srcPath.name} ({elapsed:.2f}초, 모델={currentModelId}{peakLog}) -> {txtPath.name}, {srtPath.name}"
        )
        return {
            "text": txtBody,
            "segments": segments,
            "previewVersion": currentPreviewVer,
            "txtPath": str(txtPath),
            "srtPath": str(srtPath),
            "rawTxtPath": str(rawTxtPath) if rawTxtPath else None,
            "rawSrtPath": str(rawSrtPath) if rawSrtPath else None,
            "aiTitle": aiTitle,
            "outputStem": finalStem,
            "postProcessSummary": postProcessSummary,
            "elapsed": elapsed,
            "chunksCount": totalChunks,
            "audioSec": totalSec,
            "trackCount": len(audioTracks),
            "trackLabels": [t["label"] for t in audioTracks if t["label"]],
        }
    except torch.OutOfMemoryError as oomExc:
        if activeDevice == "cuda":
            torch.cuda.empty_cache()
        appLogger.error(f"GPU 메모리 부족 오류: {oomExc}")
        raise RuntimeError(
            "GPU 메모리(VRAM)가 부족해 변환에 실패했어요. 다른 GPU 프로그램을 닫고 다시 시도해 주세요."
        ) from oomExc
    finally:
        model = None
        processor = None
        isTranscribingEvent.clear()
        if not isShuttingDown:
            cancelEvent.clear()
        if activeDevice == "cuda":
            torch.cuda.empty_cache()


def listPostProcessTargetStems():
    # output 폴더에서 단독 후처리 대상이 될 자막 묶음 이름(_raw 제외)을 최신순으로 반환함
    if not outputDir.exists():
        return []
    stemMtimes = {}
    for p in outputDir.iterdir():
        if p.is_file() and p.suffix.lower() in {".txt", ".srt"} and not p.stem.endswith("_raw"):
            mtime = p.stat().st_mtime
            prevMtime = stemMtimes.get(p.stem, 0.0)
            if mtime > prevMtime:
                stemMtimes[p.stem] = mtime
    return [stem for stem, _ in sorted(stemMtimes.items(), key=lambda item: item[1], reverse=True)]


def parseSrtTimestamp(tsText):
    # SRT 시간 문자열(HH:MM:SS,mmm)을 초 단위 실수로 변환함
    matchObj = re.match(r"^(\d+):(\d{2}):(\d{2})[,.](\d{1,3})$", tsText.strip())
    if not matchObj:
        return None
    hours, minutes, secs, millisStr = matchObj.groups()
    millis = int(millisStr.ljust(3, "0"))
    return int(hours) * 3600 + int(minutes) * 60 + int(secs) + (millis / 1000.0)


def parseSrtToSegments(srtText):
    # SRT 자막 본문을 [(시작초, 종료초, 대사), ...] 목록으로 파싱함
    cleanText = srtText.lstrip("\ufeff").strip()
    if not cleanText:
        return []
    segments = []
    blocks = re.split(r"\r?\n\s*\r?\n", cleanText)
    for block in blocks:
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        if not lines:
            continue
        tsLineIdx = None
        for idx, line in enumerate(lines[:2]):
            if "-->" in line:
                tsLineIdx = idx
                break
        if tsLineIdx is None:
            continue
        tsMatch = re.match(
            r"^(\d+:\d{2}:\d{2}[,.]\d{1,3})\s*-->\s*(\d+:\d{2}:\d{2}[,.]\d{1,3})",
            lines[tsLineIdx],
        )
        if not tsMatch:
            continue
        sTime = parseSrtTimestamp(tsMatch.group(1))
        eTime = parseSrtTimestamp(tsMatch.group(2))
        if sTime is None or eTime is None:
            continue
        bodyLines = lines[tsLineIdx + 1 :]
        bodyText = " ".join(bodyLines).strip()
        if bodyText:
            segments.append((sTime, max(sTime + 0.2, eTime), bodyText))
    return segments


def parseTxtToSegments(txtText):
    # TXT 자막([HH:MM:SS] 대사 또는 일반 텍스트)을 구간 목록과 타임스탬프 유무로 파싱함
    cleanText = txtText.lstrip("\ufeff")
    timedRows = []
    plainRows = []
    for rawLine in cleanText.splitlines():
        line = rawLine.strip()
        if not line:
            continue
        matchObj = re.match(r"^\[(\d+):(\d{2}):(\d{2})\]\s*(.+)$", line)
        if matchObj:
            hours, mins, secs, body = matchObj.groups()
            sTime = float(int(hours) * 3600 + int(mins) * 60 + int(secs))
            bodyText = body.strip()
            if bodyText:
                timedRows.append((sTime, bodyText))
        else:
            plainRows.append(line)

    if timedRows:
        segments = []
        for idx, (sTime, bodyText) in enumerate(timedRows):
            if idx + 1 < len(timedRows) and timedRows[idx + 1][0] > sTime:
                eTime = timedRows[idx + 1][0]
            else:
                eTime = sTime + 2.0
            segments.append((sTime, eTime, bodyText))
        return segments, True

    return [(0.0, 0.0, line) for line in plainRows], False


def detectHasSpeakers(segments):
    # 자막 구간에 멀티트랙 화자 표기([이름] 대사)가 포함되어 있는지 확인함
    return any(re.match(r"^\[[^\]]+\]\s+\S", text) for _, _, text in segments)


def postProcessSubtitleFile(
    targetStem=None,
    uploadedFilePath=None,
    postProcessConfig=None,
    progressCallback=None,
    useAi=True,
    outputName="",
):
    # 기존 output 자막이나 업로드한 .srt/.txt 파일에 단순 치환만 또는 단순 치환+AI(Ollama) 후처리를 비덮어쓰기로 실행함
    srcPath = None
    if uploadedFilePath:
        upPath = Path(uploadedFilePath)
        if not upPath.exists():
            raise RuntimeError(f"올린 자막 파일을 찾을 수 없어요: {upPath}")
        if upPath.suffix.lower() not in {".srt", ".txt"}:
            raise RuntimeError(f"지원하지 않는 자막 형식({upPath.suffix})이에요. .srt 또는 .txt 파일을 올려 주세요.")
        srcPath = upPath
    elif targetStem:
        cleanStem = str(targetStem).strip()
        srtCandidate = outputDir / f"{cleanStem}.srt"
        txtCandidate = outputDir / f"{cleanStem}.txt"
        if srtCandidate.exists():
            srcPath = srtCandidate
        elif txtCandidate.exists():
            srcPath = txtCandidate
        else:
            raise RuntimeError(f"선택한 자막('{cleanStem}')을 output 폴더에서 찾지 못했어요.")
    else:
        raise RuntimeError("후처리할 기존 자막을 선택하거나 외부 .srt/.txt 파일을 올려 주세요.")

    rawFileText = srcPath.read_text(encoding="utf-8", errors="replace")
    if srcPath.suffix.lower() == ".srt":
        segments = parseSrtToSegments(rawFileText)
        hasTimestamps = True
    else:
        segments, hasTimestamps = parseTxtToSegments(rawFileText)

    if not segments:
        raise RuntimeError("자막 파일에서 교정할 대사를 찾지 못했어요.")

    hasSpeakers = detectHasSpeakers(segments)
    effectivePostCfg = loadRetentionSettings()
    if isinstance(postProcessConfig, dict):
        effectivePostCfg.update(postProcessConfig)

    ollamaUrl = effectivePostCfg.get("ollamaUrl", defaultOllamaUrl)
    ollamaModel = effectivePostCfg.get("ollamaModel", defaultOllamaModel)
    glossaryPathCfg = effectivePostCfg.get("glossaryPath", str(defaultGlossaryPath))
    simpleReplaceEnabled = bool(effectivePostCfg.get("simpleReplaceEnabled", True))
    autoTitleEnabled = bool(effectivePostCfg.get("autoTitleEnabled", False))
    keepRawBackup = bool(effectivePostCfg.get("keepRawBackup", True))

    defaultBaseStem = (
        srcPath.stem[:-4] if srcPath.stem.endswith("_raw") and len(srcPath.stem) > 4 else srcPath.stem
    )
    manualStem = sanitizeOutputStem(outputName, fallbackStem="") if str(outputName or "").strip() else ""

    def preserveRawBackup(outStem, saveRaw):
        if not saveRaw:
            return None, None
        rawTxtCandidate = outputDir / f"{outStem}_raw.txt"
        rawSrtCandidate = outputDir / f"{outStem}_raw.srt"
        if hasTimestamps:
            rawTxtBody, rawSrtBody = buildSubtitleBodies(segments)
            rawTxtCandidate.write_text(rawTxtBody, encoding="utf-8")
            rawSrtCandidate.write_text(rawSrtBody, encoding="utf-8")
            return rawTxtCandidate, rawSrtCandidate
        rawTxtCandidate.write_text("\n".join(text for _, _, text in segments), encoding="utf-8")
        return rawTxtCandidate, None

    def writeProcessedOutputs(outStem, finalSegments):
        txtPath = outputDir / f"{outStem}.txt"
        srtPath = None
        if hasTimestamps:
            txtBody, srtBody = buildSubtitleBodies(finalSegments)
            txtPath.write_text(txtBody, encoding="utf-8")
            srtPath = outputDir / f"{outStem}.srt"
            srtPath.write_text(srtBody, encoding="utf-8")
        else:
            txtBody = "\n".join(text for _, _, text in finalSegments)
            txtPath.write_text(txtBody, encoding="utf-8")
        return txtPath, srtPath

    with stateLock:
        if isModelLoadingEvent.is_set():
            raise RuntimeError("AI 모델을 변경하는 중이에요. 모델 로드가 끝난 뒤 다시 시도해 주세요.")
        if isTranscribingEvent.is_set():
            raise RuntimeError("이미 다른 변환 또는 후처리 작업이 진행 중이에요.")
        cancelEvent.clear()
        isTranscribingEvent.set()

    startTime = time.perf_counter()
    try:
        outputDir.mkdir(parents=True, exist_ok=True)

        if not useAi:
            correctedSegments, simpleChangedLines = applySimpleGlossaryPostProcess(
                segments,
                glossaryPathCfg,
                isMultiTrack=hasSpeakers,
            )
            desiredStem = manualStem or sanitizeOutputStem(defaultBaseStem, fallbackStem="output")
            saveRaw = bool(
                keepRawBackup
                and not srcPath.stem.endswith("_raw")
                and not desiredStem.endswith("_raw")
            )
            finalStem = resolveUniqueOutputStem(desiredStem, includeSrt=hasTimestamps, includeRaw=saveRaw)
            rawTxtPath, rawSrtPath = preserveRawBackup(finalStem, saveRaw)
            txtPath, srtPath = writeProcessedOutputs(finalStem, correctedSegments)
            elapsedSec = time.perf_counter() - startTime
            appLogger.info(
                f"단독 단순 치환 완료: {srcPath.name} -> {txtPath.name} ({elapsedSec:.2f}초, {simpleChangedLines}줄 치환)"
            )
            return {
                "mode": "simple",
                "sourceName": srcPath.name,
                "outputStem": finalStem,
                "aiTitle": "",
                "segments": correctedSegments,
                "hasSpeakers": hasSpeakers,
                "hasTimestamps": hasTimestamps,
                "txtPath": str(txtPath),
                "srtPath": str(srtPath) if srtPath else None,
                "rawTxtPath": str(rawTxtPath) if rawTxtPath else None,
                "rawSrtPath": str(rawSrtPath) if rawSrtPath else None,
                "ollamaModel": None,
                "simpleChangedLines": simpleChangedLines,
                "aiChangedLines": 0,
                "changedLines": simpleChangedLines,
                "fallbackChunks": 0,
                "totalChunks": 0,
                "elapsed": elapsedSec,
            }

        if progressCallback:
            progressCallback(0.03, f"Ollama({ollamaModel}) 연결과 모델을 확인하고 있어요...")

        ollamaOk, ollamaErr = checkOllamaReady(ollamaUrl, ollamaModel)
        if not ollamaOk:
            raise RuntimeError(ollamaErr)

        raiseIfCancelled()
        # STT 모델이 VRAM에 올라와 있으면 먼저 비워 Ollama와 8GB VRAM 충돌을 막음
        if progressCallback:
            progressCallback(0.06, f"기존 STT 모델 VRAM을 정리하고 Ollama({ollamaModel})를 준비 중이에요...")
        unloadModelSafe()

        if simpleReplaceEnabled:
            simpleSegments, simpleChangedLines = applySimpleGlossaryPostProcess(
                segments,
                glossaryPathCfg,
                isMultiTrack=hasSpeakers,
            )
        else:
            simpleSegments, simpleChangedLines = list(segments), 0

        shouldGenTitle = bool(autoTitleEnabled and not manualStem)
        aiTitle = ""
        try:
            correctedSegments, postStats = postProcessSegmentsWithOllama(
                simpleSegments,
                effectivePostCfg,
                isMultiTrack=hasSpeakers,
                progressCallback=progressCallback,
                progressRange=(0.08, 0.92 if shouldGenTitle else 0.96),
                skipExactRules=True,
                unloadAfter=(not shouldGenTitle),
            )
            if shouldGenTitle:
                raiseIfCancelled()
                if progressCallback:
                    progressCallback(0.94, f"Ollama({ollamaModel})로 출력 파일 제목을 만들고 있어요...")
                titlePromptStr = loadTitlePromptText(
                    effectivePostCfg.get("titlePromptPath", str(defaultTitlePromptPath))
                )
                aiTitle = generateTitleWithOllama(
                    correctedSegments,
                    ollamaUrl=ollamaUrl,
                    ollamaModel=ollamaModel,
                    keepAlive=0,
                    titlePromptText=titlePromptStr,
                )
        except Exception:
            if shouldGenTitle:
                unloadOllamaModel(ollamaUrl, ollamaModel)
            raise

        aiChangedLines = postStats["changedLines"]
        totalChangedLines = sum(
            1 for i in range(len(segments)) if correctedSegments[i][2] != segments[i][2]
        )

        desiredStem = manualStem or aiTitle or sanitizeOutputStem(defaultBaseStem, fallbackStem="output")
        saveRaw = bool(
            keepRawBackup
            and not srcPath.stem.endswith("_raw")
            and not desiredStem.endswith("_raw")
        )
        finalStem = resolveUniqueOutputStem(desiredStem, includeSrt=hasTimestamps, includeRaw=saveRaw)
        rawTxtPath, rawSrtPath = preserveRawBackup(finalStem, saveRaw)
        txtPath, srtPath = writeProcessedOutputs(finalStem, correctedSegments)

        elapsedSec = time.perf_counter() - startTime
        if progressCallback:
            progressCallback(1.0, "자막 후처리가 완료되었어요.")

        appLogger.info(
            f"단독 자막 후처리 완료: {srcPath.name} -> {txtPath.name} ({elapsedSec:.2f}초, 모델={ollamaModel}, "
            f"단순 치환 {simpleChangedLines}줄 + AI 교정 {aiChangedLines}줄, 총 {totalChangedLines}줄 변경, "
            f"폴백 {postStats['fallbackChunks']}/{postStats['totalChunks']}청크)"
        )
        return {
            "mode": "ai",
            "sourceName": srcPath.name,
            "outputStem": finalStem,
            "aiTitle": aiTitle,
            "segments": correctedSegments,
            "hasSpeakers": hasSpeakers,
            "hasTimestamps": hasTimestamps,
            "txtPath": str(txtPath),
            "srtPath": str(srtPath) if srtPath else None,
            "rawTxtPath": str(rawTxtPath) if rawTxtPath else None,
            "rawSrtPath": str(rawSrtPath) if rawSrtPath else None,
            "ollamaModel": ollamaModel,
            "simpleChangedLines": simpleChangedLines,
            "aiChangedLines": aiChangedLines,
            "changedLines": totalChangedLines,
            "fallbackChunks": postStats["fallbackChunks"],
            "totalChunks": postStats["totalChunks"],
            "elapsed": elapsedSec,
        }
    finally:
        isTranscribingEvent.clear()
        if not isShuttingDown:
            cancelEvent.clear()
        if torch is not None and torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass


def createTrayImage():
    # 별도 이미지 파일 없이 트레이 아이콘용 64x64 마이크 아이콘을 생성함
    img = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.ellipse((4, 4, 60, 60), fill=(37, 99, 235, 255))
    draw.rounded_rectangle((24, 15, 40, 38), radius=8, fill=(255, 255, 255, 255))
    draw.arc((18, 22, 46, 44), start=0, end=180, fill=(255, 255, 255, 255), width=3)
    draw.line((32, 44, 32, 51), fill=(255, 255, 255, 255), width=3)
    draw.line((24, 51, 40, 51), fill=(255, 255, 255, 255), width=3)
    return img


def shutdownApp():
    # 트레이, 웹 서버, 미리듣기 임시 파일, GPU 메모리, 뮤텍스를 정리하고 프로세스를 완전히 끝냄
    global isShuttingDown, loadedModel, loadedProcessor, trayIcon, gradioBlocks

    with shutdownLock:
        if isShuttingDown:
            return
        isShuttingDown = True

    appLogger.info("프로그램 종료 절차를 시작함")
    cancelEvent.set()
    with tabLock:
        cancelPendingTabShutdown()

    if trayIcon is not None:
        # 트레이 종료가 지연되어도 프로세스 정리가 멈추지 않도록 짧은 타임아웃을 둠
        trayStopThread = threading.Thread(target=lambda: trayIcon.stop(), daemon=True)
        trayStopThread.start()
        trayStopThread.join(timeout=0.5)

    if gradioBlocks is not None:
        # close()가 오래 걸려도 종료가 멈추지 않도록 짧은 타임아웃으로 실행함
        closeThread = threading.Thread(target=lambda: gradioBlocks.close(), daemon=True)
        closeThread.start()
        closeThread.join(timeout=0.8)

    with previewLock:
        cleanupPreviewTemp()

    closeSplashProcess()

    unloadModel()

    releaseSingleInstance()
    appLogger.info("프로그램이 완전히 종료됨")
    for handler in appLogger.handlers:
        try:
            handler.flush()
        except Exception:
            pass

    os._exit(0)


def scheduleShutdown(delaySec=0.4):
    # 웹 UI 응답이 클라이언트에 먼저 전달된 뒤 종료하도록 짧은 지연 후 종료를 실행함
    def delayedStop():
        time.sleep(delaySec)
        shutdownApp()

    threading.Thread(target=delayedStop, daemon=True).start()


def onTrayOpen(iconObj, menuItem):
    openBrowserSafe(appUrl)


def onTrayExit(iconObj, menuItem):
    # 변환 중일 때 트레이에서 종료를 누르면 확인 창을 띄움
    if isTranscribingEvent.is_set():
        # MB_YESNO (0x04) | MB_ICONWARNING (0x30) | MB_TOPMOST (0x40000)
        res = ctypes.windll.user32.MessageBoxW(
            0,
            "변환 중인데 종료할까요?",
            "음성 받아쓰기",
            0x04 | 0x30 | 0x40000,
        )
        if res != 6:
            return
    shutdownApp()


def buildGradioApp():
    # Gradio 6 웹 화면과 이벤트를 구성함
    ensureDependencies()

    languageChoices = [
        ("한국어", "ko"),
        ("자동 감지", "auto"),
        ("영어", "en"),
        ("일본어", "ja"),
        ("중국어", "zh"),
        ("스페인어", "es"),
        ("프랑스어", "fr"),
        ("독일어", "de"),
        ("이탈리아어", "it"),
        ("포르투갈어", "pt"),
        ("네덜란드어", "nl"),
        ("폴란드어", "pl"),
        ("그리스어", "el"),
        ("베트남어", "vi"),
        ("아랍어", "ar"),
    ]
    modeChoices = [
        ("정리 모드 (필러 제거)", "clean"),
        ("원문 그대로", "verbatim"),
    ]

    resultCss = """
    .vs-result-wrap { display: flex; flex-direction: column; gap: 10px; }
    .vs-audio-bar { position: sticky; top: 0; z-index: 2; background: var(--background-fill-primary); padding: 6px 0; border-bottom: 1px solid var(--border-color-primary); }
    .vs-audio-bar audio { width: 100%; height: 40px; }
    .vs-ts-list { max-height: 420px; overflow-y: auto; display: flex; flex-direction: column; gap: 4px; padding-right: 4px; }
    .vs-ts-row { display: flex; align-items: flex-start; gap: 10px; padding: 6px 8px; border-radius: 6px; transition: background 0.15s; }
    .vs-ts-row:hover { background: var(--background-fill-secondary); }
    .vs-ts-row.active { background: rgba(37, 99, 235, 0.14); }
    .vs-ts-btn { flex-shrink: 0; font-family: ui-monospace, Consolas, monospace; font-size: 13px; font-weight: 600; color: #2563eb; background: rgba(37, 99, 235, 0.1); border: 1px solid rgba(37, 99, 235, 0.3); border-radius: 5px; padding: 2px 8px; cursor: pointer; }
    .vs-ts-btn:hover { background: #2563eb; color: #ffffff; }
    .vs-speaker { flex-shrink: 0; font-size: 12px; font-weight: 600; border-radius: 5px; padding: 2px 7px; line-height: 1.4; }
    .vs-speaker-me { color: #047857; background: rgba(16, 185, 129, 0.14); border: 1px solid rgba(16, 185, 129, 0.35); }
    .vs-speaker-other { color: #6d28d9; background: rgba(139, 92, 246, 0.14); border: 1px solid rgba(139, 92, 246, 0.35); }
    .vs-ts-text { color: var(--body-text-color); line-height: 1.55; user-select: text; word-break: keep-all; }
    .vs-empty { padding: 12px; color: var(--body-text-color); }
    """

    resultJs = """
    if (!element.dataset.vsClickBound) {
        element.dataset.vsClickBound = "1";
        element.addEventListener("click", function(e) {
            const btn = e.target.closest(".vs-ts-btn");
            if (!btn) return;
            const sec = parseFloat(btn.getAttribute("data-sec"));
            if (Number.isNaN(sec)) return;
            const audio = element.querySelector("#previewAudioPlayer");
            if (!audio) return;

            element.querySelectorAll(".vs-ts-row.active").forEach(function(row) {
                row.classList.remove("active");
            });
            const currentRow = btn.closest(".vs-ts-row");
            if (currentRow) currentRow.classList.add("active");

            const seekAndPlay = function() {
                audio.currentTime = sec;
                const playPromise = audio.play();
                if (playPromise && typeof playPromise.catch === "function") {
                    playPromise.catch(function() {});
                }
            };

            if (audio.readyState >= 1) {
                seekAndPlay();
            } else {
                audio.addEventListener("loadedmetadata", seekAndPlay, { once: true });
                audio.load();
            }
        });
    }
    """

    with gr.Blocks(title="음성 받아쓰기") as demo:
        headerMd = gr.Markdown(getHeaderMarkdown())
        deviceStatusMd = gr.Markdown(getDeviceMarkdown())

        fileInput = gr.File(
            label="오디오/영상 파일",
            file_types=[".mp3", ".wav", ".m4a", ".mp4", ".mkv"],
            type="filepath",
        )
        with gr.Row():
            modelDropdown = gr.Dropdown(
                choices=modelChoices,
                value=selectedModelId,
                label="모델",
            )
            langDropdown = gr.Dropdown(
                choices=languageChoices,
                value="ko",
                label="언어",
            )
            modeRadio = gr.Radio(
                choices=modeChoices,
                value="clean",
                label="변환 모드",
            )

        outputNameInput = gr.Textbox(
            label="출력 파일 이름 (비우면 자동)",
            value="",
            placeholder="직접 입력하지 않으면 원본 파일명 또는 AI 제목을 사용해요",
            lines=1,
            max_lines=1,
        )

        with gr.Row():
            convertBtn = gr.Button("변환", variant="primary")
            cancelBtn = gr.Button("변환 취소", variant="secondary")
            exitBtn = gr.Button("프로그램 종료", variant="stop")

        with gr.Row(visible=False) as confirmExitRow:
            gr.Markdown("**변환 중인데 종료할까요?**")
            confirmYesBtn = gr.Button("예, 종료", variant="stop")
            confirmCancelBtn = gr.Button("취소")

        savedCfg = loadRetentionSettings()
        initialOllamaModels, _, _ = fetchInstalledOllamaModels(savedCfg["ollamaUrl"])
        if initialOllamaModels:
            initialOllamaChoices = initialOllamaModels
            initialOllamaValue = (
                savedCfg["ollamaModel"] if savedCfg["ollamaModel"] in initialOllamaModels else initialOllamaModels[0]
            )
        else:
            fallbackModelName = savedCfg["ollamaModel"] or defaultOllamaModel
            initialOllamaChoices = [fallbackModelName]
            initialOllamaValue = fallbackModelName

        initialTargetStems = listPostProcessTargetStems()

        statusBox = gr.Textbox(label="상태", value="준비되었어요.", interactive=False, lines=1, max_lines=1, elem_id="statusBox")
        resultHtml = gr.HTML(
            value='<div class="vs-empty">변환 결과가 여기에 표시돼요.</div>',
            label="변환 결과",
            show_label=True,
            container=True,
            min_height=220,
            elem_id="resultHtmlBox",
            css_template=resultCss,
            js_on_load=resultJs,
        )

        with gr.Accordion("자막 후처리 (단순 치환 · AI)", open=False):
            with gr.Row():
                simpleReplaceCheck = gr.Checkbox(
                    value=savedCfg["simpleReplaceEnabled"],
                    label="단순 치환 후처리 사용",
                )
                postProcessCheck = gr.Checkbox(
                    value=savedCfg["postProcessEnabled"],
                    label="변환 시 AI 후처리(Ollama) 사용",
                )
                autoTitleCheck = gr.Checkbox(
                    value=savedCfg["autoTitleEnabled"],
                    label="AI 후처리 시 출력 파일 제목 자동 지정",
                )
                keepRawCheck = gr.Checkbox(
                    value=savedCfg["keepRawBackup"],
                    label="원본 자막(_raw) 별도 보관",
                )
            with gr.Row():
                ollamaModelDropdown = gr.Dropdown(
                    choices=initialOllamaChoices,
                    value=initialOllamaValue,
                    label="Ollama 모델",
                    allow_custom_value=True,
                )
                refreshOllamaBtn = gr.Button("모델 새로고침")
                ollamaUrlInput = gr.Textbox(
                    value=savedCfg["ollamaUrl"],
                    label="Ollama 주소",
                )
            with gr.Row():
                promptPathInput = gr.Textbox(
                    value=savedCfg["promptPath"],
                    label="프롬프트 파일 경로",
                )
                titlePromptPathInput = gr.Textbox(
                    value=savedCfg["titlePromptPath"],
                    label="제목 프롬프트 파일 경로",
                )
                glossaryPathInput = gr.Textbox(
                    value=savedCfg["glossaryPath"],
                    label="고유명사 사전 파일 경로",
                )
                savePostProcessBtn = gr.Button("후처리 설정 저장")
            with gr.Accordion("프롬프트 · 용어 사전 편집", open=False):
                promptContentInput = gr.Textbox(
                    value=readRawFileSafe(savedCfg["promptPath"], defaultPostProcessPrompt),
                    label="사전입력 프롬프트 (prompt.txt)",
                    lines=7,
                )
                titlePromptContentInput = gr.Textbox(
                    value=readRawFileSafe(savedCfg["titlePromptPath"], defaultTitlePrompt),
                    label="제목 생성 프롬프트 (title_prompt.txt)",
                    lines=7,
                )
                glossaryContentInput = gr.Textbox(
                    value=readRawFileSafe(savedCfg["glossaryPath"], ""),
                    label="고유명사 사전 (glossary.txt)",
                    lines=5,
                )
                with gr.Row():
                    reloadPromptGlossaryBtn = gr.Button("파일에서 다시 읽기")
                    savePromptGlossaryBtn = gr.Button("프롬프트·사전 파일 저장")
            with gr.Row():
                postTargetDropdown = gr.Dropdown(
                    choices=initialTargetStems,
                    value=(initialTargetStems[0] if initialTargetStems else None),
                    label="기존 자막 선택 (output)",
                    allow_custom_value=False,
                )
                refreshTargetBtn = gr.Button("자막 목록 새로고침")
                runSimplePostBtn = gr.Button("단순 치환만 실행", variant="secondary")
                runPostOnlyBtn = gr.Button("AI 후처리 실행", variant="primary")
            postFileInput = gr.File(
                label="외부 자막 파일 (.srt / .txt)",
                file_types=[".srt", ".txt"],
                type="filepath",
            )
            postProcessStatusBox = gr.Textbox(label="후처리 상태", value="", interactive=False, lines=1, max_lines=1, elem_id="postProcessStatusBox")

        with gr.Accordion("저장소 관리 (output)", open=True):
            storageInfoMd = gr.Markdown(getStorageSummaryText())
            with gr.Row():
                ruleTypeRadio = gr.Radio(
                    choices=[("보관 기간 (일)", "days"), ("최근 파일 묶음 개수", "count")],
                    value=savedCfg["ruleType"],
                    label="삭제 기준",
                )
                daysLimitInput = gr.Number(
                    value=savedCfg["daysLimit"],
                    minimum=1,
                    maximum=3650,
                    precision=0,
                    label="보관 기간 (일)",
                    visible=(savedCfg["ruleType"] == "days"),
                )
                maxPairsInput = gr.Number(
                    value=savedCfg["maxPairs"],
                    minimum=1,
                    maximum=10000,
                    precision=0,
                    label="유지할 최근 파일 묶음 수",
                    visible=(savedCfg["ruleType"] == "count"),
                )
            with gr.Row():
                autoDeleteCheck = gr.Checkbox(
                    value=savedCfg["autoDeleteOnStart"],
                    label="프로그램 시작 시 자동 삭제",
                )
                saveRuleBtn = gr.Button("기준 저장")
                deleteOldBtn = gr.Button("오래된 파일 삭제", variant="secondary")
            storageStatusBox = gr.Textbox(label="정리 상태", value="", interactive=False)

        def handleTranscribe(
            filePath,
            languageCode,
            transcriptMode,
            simpleReplaceEnabled=None,
            postProcessEnabled=None,
            autoTitleEnabled=None,
            ollamaUrl=None,
            ollamaModel=None,
            keepRawBackup=None,
            glossaryPath=None,
            promptPath=None,
            titlePromptPath=None,
            outputName="",
            progress=gr.Progress(),
        ):
            def updateProgress(val, desc):
                progress(val, desc=desc)

            def targetChoicesUpdate(preferredStem=None):
                stems = listPostProcessTargetStems()
                chosen = preferredStem if preferredStem in stems else (stems[0] if stems else None)
                return gr.update(choices=stems, value=chosen)

            try:
                postCfgArg = None
                if postProcessEnabled is not None:
                    postCfgArg = savePostProcessSettings(
                        postProcessEnabled=postProcessEnabled,
                        ollamaUrl=ollamaUrl,
                        ollamaModel=ollamaModel,
                        keepRawBackup=keepRawBackup,
                        glossaryPath=glossaryPath,
                        promptPath=promptPath,
                        simpleReplaceEnabled=simpleReplaceEnabled,
                        autoTitleEnabled=autoTitleEnabled,
                        titlePromptPath=titlePromptPath,
                    )

                res = transcribeFile(
                    filePath=filePath,
                    languageCode=languageCode,
                    transcriptMode=transcriptMode,
                    progressCallback=updateProgress,
                    postProcessConfig=postCfgArg,
                    outputName=outputName,
                )
                trackNote = f", 오디오 트랙 {res['trackCount']}개 분리 인식" if res.get("trackCount", 1) > 1 else ""
                postNote = f", {res['postProcessSummary']}" if res.get("postProcessSummary") else ""
                statusMsg = (
                    f"변환을 마쳤어요 ({res['elapsed']:.2f}초{trackNote}{postNote}). "
                    f"저장 위치: {res['txtPath']} , {res['srtPath']}"
                )
                renderedHtml = buildResultHtml(
                    res["segments"],
                    res["previewVersion"],
                    hasSpeakers=(res.get("trackCount", 1) > 1),
                )
                createdStem = Path(res["txtPath"]).stem
                return statusMsg, renderedHtml, getStorageSummaryText(), targetChoicesUpdate(createdStem)
            except TranscriptionCancelledError as cancelExc:
                appLogger.info("변환이 취소됨")
                return (
                    str(cancelExc),
                    '<div class="vs-empty">변환이 취소되었어요.</div>',
                    getStorageSummaryText(),
                    targetChoicesUpdate(),
                )
            except Exception as exc:
                errText = str(exc)
                appLogger.error(f"변환 오류: {errText}")
                return (
                    f"오류가 발생했어요: {errText}",
                    '<div class="vs-empty">오류로 변환을 마치지 못했어요.</div>',
                    getStorageSummaryText(),
                    targetChoicesUpdate(),
                )

        def handleSavePostProcess(
            simpleReplaceEnabled,
            postProcessEnabled,
            autoTitleEnabled,
            ollamaUrl,
            ollamaModel,
            keepRawBackup,
            glossaryPath,
            promptPath=None,
            titlePromptPath=None,
        ):
            try:
                cfg = savePostProcessSettings(
                    postProcessEnabled=postProcessEnabled,
                    ollamaUrl=ollamaUrl,
                    ollamaModel=ollamaModel,
                    keepRawBackup=keepRawBackup,
                    glossaryPath=glossaryPath,
                    promptPath=promptPath,
                    simpleReplaceEnabled=simpleReplaceEnabled,
                    autoTitleEnabled=autoTitleEnabled,
                    titlePromptPath=titlePromptPath,
                )
                simpleWord = "켜짐" if cfg["simpleReplaceEnabled"] else "꺼짐"
                stateWord = "켜짐" if cfg["postProcessEnabled"] else "꺼짐"
                titleWord = "켜짐" if cfg["autoTitleEnabled"] else "꺼짐"
                rawWord = "보관" if cfg["keepRawBackup"] else "미보관"
                return (
                    f"후처리 설정을 저장했어요 (단순 치환: {simpleWord}, AI 후처리: {stateWord}, "
                    f"AI 제목: {titleWord}, 모델: {cfg['ollamaModel']}, 원본: {rawWord})."
                )
            except Exception as exc:
                return f"후처리 설정을 저장하지 못했어요: {exc}"

        def handleReloadPromptGlossary(promptPath, titlePromptPath, glossaryPath):
            pText = readRawFileSafe(promptPath, defaultPostProcessPrompt)
            tText = readRawFileSafe(titlePromptPath, defaultTitlePrompt)
            gText = readRawFileSafe(glossaryPath, "")
            return pText, tText, gText, "프롬프트·제목 프롬프트·용어 사전을 파일에서 다시 불러왔어요."

        def handleSavePromptGlossary(promptPath, titlePromptPath, glossaryPath, promptContent, titlePromptContent, glossaryContent):
            try:
                pTarget = resolveConfigFilePath(promptPath, defaultPromptPath)
                tTarget = resolveConfigFilePath(titlePromptPath, defaultTitlePromptPath)
                gTarget = resolveConfigFilePath(glossaryPath, defaultGlossaryPath)
                cleanPrompt = str(promptContent or "").strip() or defaultPostProcessPrompt.strip()
                cleanTitlePrompt = str(titlePromptContent or "").strip() or defaultTitlePrompt.strip()
                pTarget.parent.mkdir(parents=True, exist_ok=True)
                tTarget.parent.mkdir(parents=True, exist_ok=True)
                gTarget.parent.mkdir(parents=True, exist_ok=True)
                pTarget.write_text(cleanPrompt + "\n", encoding="utf-8")
                tTarget.write_text(cleanTitlePrompt + "\n", encoding="utf-8")
                gTarget.write_text(str(glossaryContent or "").rstrip() + "\n", encoding="utf-8")
                curCfg = loadRetentionSettings()
                savePostProcessSettings(
                    postProcessEnabled=curCfg["postProcessEnabled"],
                    ollamaUrl=curCfg["ollamaUrl"],
                    ollamaModel=curCfg["ollamaModel"],
                    keepRawBackup=curCfg["keepRawBackup"],
                    glossaryPath=str(glossaryPath or str(defaultGlossaryPath)),
                    promptPath=str(promptPath or str(defaultPromptPath)),
                    simpleReplaceEnabled=curCfg["simpleReplaceEnabled"],
                    autoTitleEnabled=curCfg["autoTitleEnabled"],
                    titlePromptPath=str(titlePromptPath or str(defaultTitlePromptPath)),
                )
                return f"프롬프트({pTarget.name}), 제목 프롬프트({tTarget.name}), 용어 사전({gTarget.name})을 저장했어요."
            except Exception as exc:
                return f"프롬프트·용어 사전을 저장하지 못했어요: {exc}"

        def handleRefreshOllamaModels(ollamaUrl, currentModel):
            models, sourceKind, warnMsg = fetchInstalledOllamaModels(ollamaUrl)
            if models:
                selected = currentModel if currentModel in models else models[0]
                if sourceKind == "api":
                    msg = f"설치된 Ollama 모델 {len(models)}개를 불러왔어요."
                else:
                    msg = f"로컬 설치 모델 {len(models)}개를 찾았어요. ({warnMsg})"
                return gr.update(choices=models, value=selected), msg

            fallbackName = str(currentModel or defaultOllamaModel).strip() or defaultOllamaModel
            return gr.update(choices=[fallbackName], value=fallbackName), warnMsg

        def handleRefreshPostTargets(currentTarget):
            stems = listPostProcessTargetStems()
            if not stems:
                return gr.update(choices=[], value=None), "output 폴더에 후처리할 자막 파일이 없어요."
            selected = currentTarget if currentTarget in stems else stems[0]
            return gr.update(choices=stems, value=selected), f"후처리 가능한 자막 {len(stems)}개를 불러왔어요."

        def handleRunSimplePostProcessOnly(
            postTargetStem,
            postFilePath,
            keepRawBackup,
            glossaryPath,
            outputName="",
        ):
            def targetChoicesUpdate(preferredStem=None):
                stems = listPostProcessTargetStems()
                chosen = preferredStem if preferredStem in stems else (stems[0] if stems else None)
                return gr.update(choices=stems, value=chosen)

            try:
                curCfg = loadRetentionSettings()
                savedPostCfg = savePostProcessSettings(
                    postProcessEnabled=curCfg["postProcessEnabled"],
                    ollamaUrl=curCfg["ollamaUrl"],
                    ollamaModel=curCfg["ollamaModel"],
                    keepRawBackup=keepRawBackup,
                    glossaryPath=glossaryPath,
                    promptPath=curCfg["promptPath"],
                    simpleReplaceEnabled=curCfg["simpleReplaceEnabled"],
                    autoTitleEnabled=curCfg["autoTitleEnabled"],
                    titlePromptPath=curCfg["titlePromptPath"],
                )
                res = postProcessSubtitleFile(
                    targetStem=postTargetStem,
                    uploadedFilePath=postFilePath,
                    postProcessConfig=savedPostCfg,
                    useAi=False,
                    outputName=outputName,
                )
                savedFilesDesc = f"{res['txtPath']} , {res['srtPath']}" if res["srtPath"] else res["txtPath"]
                statusMsg = (
                    f"단순 치환 후처리를 마쳤어요 ({res['elapsed']:.2f}초, "
                    f"{res['simpleChangedLines']}줄 치환). 저장 위치: {savedFilesDesc}"
                )
                ppMsg = (
                    f"{res['outputStem']} 단순 치환 완료: {res['simpleChangedLines']}줄 치환 ({res['elapsed']:.2f}초)"
                )
                renderedHtml = buildResultHtml(
                    res["segments"],
                    None,
                    hasSpeakers=res["hasSpeakers"],
                )
                outStem = Path(res["txtPath"]).stem
                return statusMsg, renderedHtml, getStorageSummaryText(), ppMsg, targetChoicesUpdate(outStem)
            except TranscriptionCancelledError as cancelExc:
                return (
                    str(cancelExc),
                    '<div class="vs-empty">단순 치환 후처리가 취소되었어요.</div>',
                    getStorageSummaryText(),
                    str(cancelExc),
                    targetChoicesUpdate(postTargetStem),
                )
            except Exception as exc:
                errText = str(exc)
                appLogger.error(f"단독 단순 치환 오류: {errText}")
                return (
                    f"단순 치환 중 오류가 발생했어요: {errText}",
                    '<div class="vs-empty">오류로 단순 치환을 마치지 못했어요.</div>',
                    getStorageSummaryText(),
                    f"오류: {errText}",
                    targetChoicesUpdate(postTargetStem),
                )

        def handleRunPostProcessOnly(
            postTargetStem,
            postFilePath,
            ollamaUrl,
            ollamaModel,
            simpleReplaceEnabled,
            autoTitleEnabled,
            keepRawBackup,
            glossaryPath,
            promptPath=None,
            titlePromptPath=None,
            outputName="",
        ):
            def targetChoicesUpdate(preferredStem=None):
                stems = listPostProcessTargetStems()
                chosen = preferredStem if preferredStem in stems else (stems[0] if stems else None)
                return gr.update(choices=stems, value=chosen)

            def formatLiveStatus(ratioVal, descText, elapsedSec):
                pct = max(0, min(99, int(round(float(ratioVal) * 100))))
                if elapsedSec > 0:
                    return f"[{pct}%] {descText} ({elapsedSec}초 경과)"
                return f"[{pct}%] {descText}"

            eventQueue = queue.Queue()
            startTs = time.perf_counter()
            latestRatio = 0.01
            latestDesc = "자막 후처리를 시작하고 있어요..."
            initialMsg = formatLiveStatus(latestRatio, latestDesc, 0)
            yield initialMsg, gr.update(), gr.update(), initialMsg, gr.update()

            def threadProgress(val, desc):
                eventQueue.put(("progress", float(val), str(desc)))

            def runWorker():
                try:
                    curCfg = loadRetentionSettings()
                    savedPostCfg = savePostProcessSettings(
                        postProcessEnabled=curCfg["postProcessEnabled"],
                        ollamaUrl=ollamaUrl,
                        ollamaModel=ollamaModel,
                        keepRawBackup=keepRawBackup,
                        glossaryPath=glossaryPath,
                        promptPath=promptPath,
                        simpleReplaceEnabled=simpleReplaceEnabled,
                        autoTitleEnabled=autoTitleEnabled,
                        titlePromptPath=titlePromptPath,
                    )
                    res = postProcessSubtitleFile(
                        targetStem=postTargetStem,
                        uploadedFilePath=postFilePath,
                        postProcessConfig=savedPostCfg,
                        progressCallback=threadProgress,
                        outputName=outputName,
                    )
                    eventQueue.put(("done", res))
                except TranscriptionCancelledError as cancelExc:
                    eventQueue.put(("cancelled", cancelExc))
                except Exception as exc:
                    eventQueue.put(("error", exc))

            workerThread = threading.Thread(target=runWorker, daemon=True)
            workerThread.start()

            lastShownText = initialMsg
            while True:
                try:
                    item = eventQueue.get(timeout=1.0)
                except queue.Empty:
                    elapsedSec = int(time.perf_counter() - startTs)
                    liveMsg = formatLiveStatus(latestRatio, latestDesc, elapsedSec)
                    if liveMsg != lastShownText:
                        lastShownText = liveMsg
                        yield liveMsg, gr.update(), gr.update(), liveMsg, gr.update()
                    if not workerThread.is_alive() and eventQueue.empty():
                        break
                    continue

                kind = item[0]
                if kind == "progress":
                    _, latestRatio, latestDesc = item
                    elapsedSec = int(time.perf_counter() - startTs)
                    liveMsg = formatLiveStatus(latestRatio, latestDesc, elapsedSec)
                    lastShownText = liveMsg
                    yield liveMsg, gr.update(), gr.update(), liveMsg, gr.update()
                elif kind == "done":
                    workerThread.join(timeout=1.0)
                    res = item[1]
                    fallbackNote = (
                        f", 폴백 {res['fallbackChunks']}청크" if res["fallbackChunks"] > 0 else ""
                    )
                    titleNote = f", AI 제목='{res['aiTitle']}'" if res.get("aiTitle") else ""
                    savedFilesDesc = f"{res['txtPath']} , {res['srtPath']}" if res["srtPath"] else res["txtPath"]
                    statusMsg = (
                        f"자막 후처리를 마쳤어요 ({res['elapsed']:.2f}초, {res['ollamaModel']}, "
                        f"단순 치환 {res['simpleChangedLines']}줄 + AI 교정 {res['aiChangedLines']}줄, "
                        f"총 {res['changedLines']}줄 변경{fallbackNote}{titleNote}). 저장 위치: {savedFilesDesc}"
                    )
                    ppMsg = (
                        f"{res['outputStem']} 후처리 완료: 단순 치환 {res['simpleChangedLines']}줄 + "
                        f"AI 교정 {res['aiChangedLines']}줄 (총 {res['changedLines']}줄, "
                        f"{res['totalChunks']}묶음, {res['elapsed']:.2f}초{fallbackNote})"
                    )
                    renderedHtml = buildResultHtml(
                        res["segments"],
                        None,
                        hasSpeakers=res["hasSpeakers"],
                    )
                    outStem = Path(res["txtPath"]).stem
                    yield statusMsg, renderedHtml, getStorageSummaryText(), ppMsg, targetChoicesUpdate(outStem)
                    return
                elif kind == "cancelled":
                    workerThread.join(timeout=1.0)
                    cancelExc = item[1]
                    appLogger.info("단독 자막 후처리가 취소됨")
                    yield (
                        str(cancelExc),
                        '<div class="vs-empty">자막 후처리가 취소되었어요.</div>',
                        getStorageSummaryText(),
                        str(cancelExc),
                        targetChoicesUpdate(postTargetStem),
                    )
                    return
                elif kind == "error":
                    workerThread.join(timeout=1.0)
                    errText = str(item[1])
                    appLogger.error(f"단독 자막 후처리 오류: {errText}")
                    yield (
                        f"후처리 중 오류가 발생했어요: {errText}",
                        '<div class="vs-empty">오류로 자막 후처리를 마치지 못했어요.</div>',
                        getStorageSummaryText(),
                        f"오류: {errText}",
                        targetChoicesUpdate(postTargetStem),
                    )
                    return

        def handleCancelTranscribe():
            if isTranscribingEvent.is_set():
                cancelEvent.set()
                appLogger.info("사용자 요청으로 변환 취소를 시작함")
                return "변환을 취소하고 있어요..."
            return "지금 진행 중인 변환이 없어요."

        def handleModelChange(targetModelId):
            global selectedModelId
            with stateLock:
                if isTranscribingEvent.is_set():
                    return (
                        gr.update(value=selectedModelId),
                        getHeaderMarkdown(),
                        getDeviceMarkdown(),
                        "변환 중에는 모델을 바꿀 수 없어요. 변환이 끝나거나 취소한 뒤에 다시 선택해 주세요.",
                    )
                if isModelLoadingEvent.is_set():
                    return (
                        gr.update(value=selectedModelId),
                        getHeaderMarkdown(),
                        getDeviceMarkdown(),
                        "이미 다른 모델을 불러오는 중이에요. 잠시만 기다려 주세요.",
                    )
                if targetModelId not in modelCatalog:
                    return (
                        gr.update(value=selectedModelId),
                        getHeaderMarkdown(),
                        getDeviceMarkdown(),
                        "지원하지 않는 모델이에요.",
                    )
                if targetModelId == loadedModelId and loadedModel is not None:
                    selectedModelId = targetModelId
                    saveSelectedModelSetting(targetModelId)
                    return (
                        gr.update(value=selectedModelId),
                        getHeaderMarkdown(),
                        getDeviceMarkdown(),
                        f"이미 {getModelInfo(targetModelId)['label']} 모델이 준비되어 있어요.",
                    )
                isModelLoadingEvent.set()

            prevModelId = loadedModelId or selectedModelId
            try:
                t0 = time.perf_counter()
                loadModel(targetModelId)
                saveSelectedModelSetting(targetModelId)
                elapsed = time.perf_counter() - t0
                batchSize = getBatchSizeForModel(targetModelId, activeDevice)
                return (
                    gr.update(value=selectedModelId),
                    getHeaderMarkdown(),
                    getDeviceMarkdown(),
                    f"모델을 바꿨어요: {getModelInfo(targetModelId)['label']} ({elapsed:.2f}초, 배치 {batchSize})",
                )
            except Exception as exc:
                appLogger.error(f"모델 변경 실패({targetModelId}): {exc}")
                if loadedModel is None and prevModelId in modelCatalog:
                    try:
                        loadModel(prevModelId)
                    except Exception as restoreExc:
                        appLogger.error(f"이전 모델 복구 실패({prevModelId}): {restoreExc}")
                        selectedModelId = prevModelId
                return (
                    gr.update(value=selectedModelId),
                    getHeaderMarkdown(),
                    getDeviceMarkdown(),
                    f"모델을 바꾸지 못했어요: {exc}",
                )
            finally:
                isModelLoadingEvent.clear()

        def handleRuleTypeChange(ruleType):
            return (
                gr.update(visible=(ruleType == "days")),
                gr.update(visible=(ruleType == "count")),
            )

        def handleSaveRetention(ruleType, daysLimit, maxPairs, autoDeleteOnStart):
            try:
                cfg = saveRetentionSettings(ruleType, daysLimit, maxPairs, autoDeleteOnStart)
                if cfg["ruleType"] == "days":
                    ruleDesc = f"{cfg['daysLimit']}일 지난 파일 삭제"
                else:
                    ruleDesc = f"최근 {cfg['maxPairs']}개 묶음만 유지"
                autoDesc = "켜짐" if cfg["autoDeleteOnStart"] else "꺼짐"
                return f"기준을 저장했어요 ({ruleDesc}, 시작 시 자동 삭제: {autoDesc})."
            except Exception as exc:
                return f"기준을 저장하지 못했어요: {exc}"

        def handleDeleteOldFiles(ruleType, daysLimit, maxPairs, autoDeleteOnStart):
            try:
                cfg = saveRetentionSettings(ruleType, daysLimit, maxPairs, autoDeleteOnStart)
                res = deleteOldOutputFiles(cfg["ruleType"], cfg["daysLimit"], cfg["maxPairs"])
                summaryText = getStorageSummaryText()
                if res["deletedCount"] == 0:
                    return summaryText, "기준에 해당하는 오래된 파일이 없어요."
                namesPreview = ", ".join(res["deletedNames"][:6])
                if res["deletedCount"] > 6:
                    namesPreview += f" 외 {res['deletedCount'] - 6}개"
                return (
                    summaryText,
                    f"오래된 파일 {res['deletedCount']}개({formatFileSize(res['freedBytes'])})를 지웠어요: {namesPreview}",
                )
            except Exception as exc:
                return getStorageSummaryText(), f"파일을 삭제하지 못했어요: {exc}"

        def handleExitClick():
            if isTranscribingEvent.is_set():
                return gr.update(visible=True), "변환 중인 작업이 있어요. 종료할지 선택해 주세요."
            scheduleShutdown(0.4)
            return gr.update(visible=False), "프로그램을 종료하고 있어요. 이 창을 닫으셔도 돼요."

        def handleConfirmExitYes():
            cancelEvent.set()
            scheduleShutdown(0.4)
            return gr.update(visible=False), "변환을 멈추고 프로그램을 종료하고 있어요."

        def handleConfirmExitCancel():
            return gr.update(visible=False), "종료를 취소하고 변환을 계속하고 있어요."

        convertBtn.click(
            fn=handleTranscribe,
            inputs=[
                fileInput,
                langDropdown,
                modeRadio,
                simpleReplaceCheck,
                postProcessCheck,
                autoTitleCheck,
                ollamaUrlInput,
                ollamaModelDropdown,
                keepRawCheck,
                glossaryPathInput,
                promptPathInput,
                titlePromptPathInput,
                outputNameInput,
            ],
            outputs=[statusBox, resultHtml, storageInfoMd, postTargetDropdown],
            api_name="transcribe",
            show_progress="full",
            show_progress_on=[resultHtml],
        )
        refreshOllamaBtn.click(
            fn=handleRefreshOllamaModels,
            inputs=[ollamaUrlInput, ollamaModelDropdown],
            outputs=[ollamaModelDropdown, postProcessStatusBox],
            api_name="refresh_ollama_models",
            show_progress="hidden",
        )
        refreshTargetBtn.click(
            fn=handleRefreshPostTargets,
            inputs=[postTargetDropdown],
            outputs=[postTargetDropdown, postProcessStatusBox],
            api_name="refresh_post_targets",
            show_progress="hidden",
        )
        runSimplePostBtn.click(
            fn=handleRunSimplePostProcessOnly,
            inputs=[
                postTargetDropdown,
                postFileInput,
                keepRawCheck,
                glossaryPathInput,
                outputNameInput,
            ],
            outputs=[statusBox, resultHtml, storageInfoMd, postProcessStatusBox, postTargetDropdown],
            api_name="simple_post_process_only",
            show_progress="hidden",
        )
        runPostOnlyBtn.click(
            fn=handleRunPostProcessOnly,
            inputs=[
                postTargetDropdown,
                postFileInput,
                ollamaUrlInput,
                ollamaModelDropdown,
                simpleReplaceCheck,
                autoTitleCheck,
                keepRawCheck,
                glossaryPathInput,
                promptPathInput,
                titlePromptPathInput,
                outputNameInput,
            ],
            outputs=[statusBox, resultHtml, storageInfoMd, postProcessStatusBox, postTargetDropdown],
            api_name="post_process_only",
            show_progress="hidden",
        )
        savePostProcessBtn.click(
            fn=handleSavePostProcess,
            inputs=[
                simpleReplaceCheck,
                postProcessCheck,
                autoTitleCheck,
                ollamaUrlInput,
                ollamaModelDropdown,
                keepRawCheck,
                glossaryPathInput,
                promptPathInput,
                titlePromptPathInput,
            ],
            outputs=[postProcessStatusBox],
            api_name="save_post_process",
            show_progress="hidden",
        )
        reloadPromptGlossaryBtn.click(
            fn=handleReloadPromptGlossary,
            inputs=[promptPathInput, titlePromptPathInput, glossaryPathInput],
            outputs=[promptContentInput, titlePromptContentInput, glossaryContentInput, postProcessStatusBox],
            api_name="reload_prompt_glossary",
            show_progress="hidden",
        )
        savePromptGlossaryBtn.click(
            fn=handleSavePromptGlossary,
            inputs=[promptPathInput, titlePromptPathInput, glossaryPathInput, promptContentInput, titlePromptContentInput, glossaryContentInput],
            outputs=[postProcessStatusBox],
            api_name="save_prompt_glossary",
            show_progress="hidden",
        )
        modelDropdown.change(
            fn=handleModelChange,
            inputs=[modelDropdown],
            outputs=[modelDropdown, headerMd, deviceStatusMd, statusBox],
            api_name="change_model",
            queue=False,
        )
        ruleTypeRadio.change(
            fn=handleRuleTypeChange,
            inputs=[ruleTypeRadio],
            outputs=[daysLimitInput, maxPairsInput],
        )
        saveRuleBtn.click(
            fn=handleSaveRetention,
            inputs=[ruleTypeRadio, daysLimitInput, maxPairsInput, autoDeleteCheck],
            outputs=[storageStatusBox],
            api_name="save_retention",
        )
        deleteOldBtn.click(
            fn=handleDeleteOldFiles,
            inputs=[ruleTypeRadio, daysLimitInput, maxPairsInput, autoDeleteCheck],
            outputs=[storageInfoMd, storageStatusBox],
            api_name="delete_old_files",
        )
        cancelBtn.click(
            fn=handleCancelTranscribe,
            inputs=None,
            outputs=[statusBox],
            api_name="cancel_transcribe",
            queue=False,
        )
        exitBtn.click(
            fn=handleExitClick,
            inputs=None,
            outputs=[confirmExitRow, statusBox],
            api_name="request_exit",
            queue=False,
        )
        confirmYesBtn.click(
            fn=handleConfirmExitYes,
            inputs=None,
            outputs=[confirmExitRow, statusBox],
            api_name="confirm_exit",
            queue=False,
        )
        confirmCancelBtn.click(
            fn=handleConfirmExitCancel,
            inputs=None,
            outputs=[confirmExitRow, statusBox],
            api_name="cancel_exit",
            queue=False,
        )

    return demo


def defaultRetentionSettings():
    # 저장소 오래된 파일 삭제 기준, 선택 모델, 후처리 기본값을 반환함
    return {
        "ruleType": "days",
        "daysLimit": 30,
        "maxPairs": 20,
        "autoDeleteOnStart": False,
        "selectedModel": defaultModelId,
        "simpleReplaceEnabled": True,
        "postProcessEnabled": True,
        "autoTitleEnabled": False,
        "ollamaUrl": defaultOllamaUrl,
        "ollamaModel": defaultOllamaModel,
        "keepRawBackup": True,
        "glossaryPath": str(defaultGlossaryPath),
        "promptPath": str(defaultPromptPath),
        "titlePromptPath": str(defaultTitlePromptPath),
    }


def loadRetentionSettings():
    # 저장된 설정 파일을 읽어 삭제 기준, 선택 모델, 후처리 설정을 유효한 값으로 보정함
    cfg = defaultRetentionSettings()
    if retentionConfigPath.exists():
        try:
            raw = json.loads(retentionConfigPath.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                if raw.get("ruleType") in ("days", "count"):
                    cfg["ruleType"] = raw["ruleType"]
                if isinstance(raw.get("daysLimit"), (int, float)):
                    cfg["daysLimit"] = max(1, int(raw["daysLimit"]))
                if isinstance(raw.get("maxPairs"), (int, float)):
                    cfg["maxPairs"] = max(1, int(raw["maxPairs"]))
                cfg["autoDeleteOnStart"] = bool(raw.get("autoDeleteOnStart", False))
                if raw.get("selectedModel") in modelCatalog:
                    cfg["selectedModel"] = raw["selectedModel"]
                cfg["simpleReplaceEnabled"] = bool(raw.get("simpleReplaceEnabled", True))
                cfg["postProcessEnabled"] = bool(raw.get("postProcessEnabled", True))
                cfg["autoTitleEnabled"] = bool(raw.get("autoTitleEnabled", False))
                rawUrl = str(raw.get("ollamaUrl") or "").strip().rstrip("/")
                if rawUrl:
                    cfg["ollamaUrl"] = rawUrl
                rawModel = str(raw.get("ollamaModel") or "").strip()
                if rawModel:
                    cfg["ollamaModel"] = rawModel
                cfg["keepRawBackup"] = bool(raw.get("keepRawBackup", True))
                rawGlossary = str(raw.get("glossaryPath") or "").strip()
                if rawGlossary:
                    cfg["glossaryPath"] = rawGlossary
                rawPrompt = str(raw.get("promptPath") or "").strip()
                if rawPrompt:
                    cfg["promptPath"] = rawPrompt
                rawTitlePrompt = str(raw.get("titlePromptPath") or "").strip()
                if rawTitlePrompt:
                    cfg["titlePromptPath"] = rawTitlePrompt
        except Exception as exc:
            appLogger.warning(f"삭제 기준 설정 읽기 실패(기본값 사용): {exc}")
    return cfg


def saveRetentionSettings(ruleType, daysLimit, maxPairs, autoDeleteOnStart):
    # 사용자가 정한 삭제 기준과 기존 모델/후처리 설정을 함께 output/.retention.json 에 저장함
    if ruleType not in ("days", "count"):
        raise RuntimeError("삭제 기준 종류가 올바르지 않아요.")
    try:
        cleanDays = int(daysLimit)
        cleanPairs = int(maxPairs)
    except (TypeError, ValueError) as exc:
        raise RuntimeError("보관 기간이나 파일 묶음 개수는 1 이상의 숫자로 입력해 주세요.") from exc

    if cleanDays < 1 or cleanPairs < 1:
        raise RuntimeError("보관 기간과 파일 묶음 개수는 1 이상이어야 해요.")

    cfg = loadRetentionSettings()
    keepModel = selectedModelId if selectedModelId in modelCatalog else cfg.get("selectedModel", defaultModelId)
    cfg.update(
        {
            "ruleType": ruleType,
            "daysLimit": cleanDays,
            "maxPairs": cleanPairs,
            "autoDeleteOnStart": bool(autoDeleteOnStart),
            "selectedModel": keepModel,
        }
    )
    outputDir.mkdir(parents=True, exist_ok=True)
    retentionConfigPath.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    appLogger.info(f"저장소 삭제 기준 저장됨: {cfg}")
    return cfg


def savePostProcessSettings(
    postProcessEnabled,
    ollamaUrl,
    ollamaModel,
    keepRawBackup,
    glossaryPath,
    promptPath=None,
    simpleReplaceEnabled=None,
    autoTitleEnabled=None,
    titlePromptPath=None,
):
    # Ollama 자막 후처리 설정을 output/.retention.json 에 저장함
    cleanUrl = str(ollamaUrl or defaultOllamaUrl).strip().rstrip("/")
    cleanModel = str(ollamaModel or defaultOllamaModel).strip()
    cleanGlossary = str(glossaryPath or str(defaultGlossaryPath)).strip()
    if not cleanUrl:
        raise RuntimeError("Ollama 주소를 입력해 주세요.")
    if not cleanModel:
        raise RuntimeError("Ollama 모델명을 입력해 주세요.")

    cfg = loadRetentionSettings()
    cleanPrompt = str(promptPath if promptPath is not None else cfg.get("promptPath", str(defaultPromptPath))).strip()
    cleanTitlePrompt = str(
        titlePromptPath if titlePromptPath is not None else cfg.get("titlePromptPath", str(defaultTitlePromptPath))
    ).strip()
    effectiveSimple = bool(cfg.get("simpleReplaceEnabled", True) if simpleReplaceEnabled is None else simpleReplaceEnabled)
    effectiveAutoTitle = bool(cfg.get("autoTitleEnabled", False) if autoTitleEnabled is None else autoTitleEnabled)
    cfg.update(
        {
            "simpleReplaceEnabled": effectiveSimple,
            "postProcessEnabled": bool(postProcessEnabled),
            "autoTitleEnabled": effectiveAutoTitle,
            "ollamaUrl": cleanUrl,
            "ollamaModel": cleanModel,
            "keepRawBackup": bool(keepRawBackup),
            "glossaryPath": cleanGlossary or str(defaultGlossaryPath),
            "promptPath": cleanPrompt or str(defaultPromptPath),
            "titlePromptPath": cleanTitlePrompt or str(defaultTitlePromptPath),
        }
    )
    outputDir.mkdir(parents=True, exist_ok=True)
    retentionConfigPath.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    appLogger.info(
        f"후처리 설정 저장됨: 단순치환={cfg['simpleReplaceEnabled']}, AI사용={cfg['postProcessEnabled']}, "
        f"AI제목={cfg['autoTitleEnabled']}, 모델={cfg['ollamaModel']}, 원본보관={cfg['keepRawBackup']}"
    )
    return cfg


def saveSelectedModelSetting(targetModelId):
    # 마지막으로 선택한 모델을 output/.retention.json 에 저장함
    cleanModelId = targetModelId if targetModelId in modelCatalog else defaultModelId
    cfg = loadRetentionSettings()
    cfg["selectedModel"] = cleanModelId
    outputDir.mkdir(parents=True, exist_ok=True)
    retentionConfigPath.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    appLogger.info(f"선택 모델 설정 저장됨: {cleanModelId}")
    return cfg


def formatFileSize(byteCount):
    # 바이트 단위를 읽기 쉬운 크기 문자열로 바꿈
    if byteCount < 1024:
        return f"{byteCount} B"
    if byteCount < 1024 * 1024:
        return f"{byteCount / 1024:.1f} KB"
    return f"{byteCount / (1024 * 1024):.1f} MB"


def listOutputResultFiles():
    # output 폴더 안의 변환 결과 파일(.txt, .srt)만 안전하게 모음
    if not outputDir.exists():
        return []
    return [
        p for p in outputDir.iterdir()
        if p.is_file() and p.suffix.lower() in {".txt", ".srt"}
    ]


def getStorageSummaryText():
    # 현재 output 폴더 파일 수와 전체 용량 요약 문구를 만듦
    files = listOutputResultFiles()
    if not files:
        return "저장소(output): 저장된 파일이 없어요."
    totalBytes = sum(p.stat().st_size for p in files)
    return f"저장소(output): 파일 {len(files)}개 ({formatFileSize(totalBytes)})"


def deleteOldOutputFiles(ruleType, daysLimit, maxPairs):
    # 설정한 기준에 따라 오래된 변환 결과(.txt, .srt)를 삭제함
    if ruleType not in ("days", "count"):
        raise RuntimeError("삭제 기준 종류가 올바르지 않아요.")
    try:
        cleanDays = int(daysLimit)
        cleanPairs = int(maxPairs)
    except (TypeError, ValueError) as exc:
        raise RuntimeError("보관 기간이나 파일 묶음 개수는 1 이상의 숫자로 입력해 주세요.") from exc

    if cleanDays < 1 or cleanPairs < 1:
        raise RuntimeError("보관 기간과 파일 묶음 개수는 1 이상이어야 해요.")

    files = listOutputResultFiles()
    targets = []

    if ruleType == "days":
        cutoffTs = time.time() - (cleanDays * 86400)
        for p in files:
            if p.stat().st_mtime < cutoffTs:
                targets.append(p)
    else:
        # 파일 이름(_raw 제외 기준) 단위로 묶어 최신 수정 시각 기준으로 내림차순 정렬함
        groups = {}
        for p in files:
            baseStem = p.stem[:-4] if p.stem.endswith("_raw") else p.stem
            groups.setdefault(baseStem, []).append(p)
        sortedGroups = sorted(
            groups.items(),
            key=lambda item: max(f.stat().st_mtime for f in item[1]),
            reverse=True,
        )
        for _, groupFiles in sortedGroups[cleanPairs:]:
            targets.extend(groupFiles)

    deletedNames = []
    freedBytes = 0
    for target in targets:
        try:
            fileSize = target.stat().st_size
            target.unlink(missing_ok=True)
            deletedNames.append(target.name)
            freedBytes += fileSize
        except Exception as exc:
            appLogger.warning(f"파일 삭제 실패({target.name}): {exc}")

    if deletedNames:
        appLogger.info(
            f"오래된 파일 삭제 완료: {len(deletedNames)}개 ({formatFileSize(freedBytes)}) - {', '.join(deletedNames)}"
        )
    else:
        appLogger.info("오래된 파일 정리 실행: 기준에 해당하는 파일 없음")

    return {
        "deletedCount": len(deletedNames),
        "deletedNames": deletedNames,
        "freedBytes": freedBytes,
    }


def runAutoCleanupIfEnabled():
    # 시작 시 자동 삭제가 켜져 있으면 저장된 기준대로 정리를 실행함
    try:
        cfg = loadRetentionSettings()
        if cfg.get("autoDeleteOnStart"):
            deleteOldOutputFiles(cfg["ruleType"], cfg["daysLimit"], cfg["maxPairs"])
    except Exception as exc:
        appLogger.warning(f"시작 시 자동 정리 건너뜀: {exc}")


appCss = """
#resultHtmlBox {
    position: relative !important;
    min-height: 220px !important;
    overflow: hidden !important;
    box-sizing: border-box !important;
}
#resultHtmlBox > .wrap {
    inset: 0 !important;
}
#resultHtmlBox > .wrap,
#resultHtmlBox .wrap,
#resultHtmlBox .progress-bar-wrap,
#resultHtmlBox .progress-level,
#resultHtmlBox .progress-level-inner {
    max-width: 100% !important;
    box-sizing: border-box !important;
}
#resultHtmlBox .progress-bar-wrap {
    width: calc(100% - 32px) !important;
    margin: 0 auto !important;
}
#resultHtmlBox .meta-text,
#resultHtmlBox .progress-text,
#resultHtmlBox .eta-bar {
    max-width: 100% !important;
    white-space: normal !important;
    word-break: keep-all !important;
    overflow-wrap: anywhere !important;
    box-sizing: border-box !important;
}
#statusBox,
#postProcessStatusBox {
    box-sizing: border-box !important;
}
"""


appHead = """
<script>
(function() {
    if (window.__vsTabMonitorInstalled) return;
    window.__vsTabMonitorInstalled = true;

    const tabId = (window.crypto && typeof window.crypto.randomUUID === "function")
        ? window.crypto.randomUUID()
        : ("tab-" + Date.now() + "-" + Math.random().toString(36).slice(2));

    let eventSource = null;
    try {
        eventSource = new EventSource("/tab-stream?id=" + encodeURIComponent(tabId));
    } catch (e) {}

    let isClosing = false;
    function notifyTabClose() {
        if (isClosing) return;
        isClosing = true;
        if (eventSource) {
            try { eventSource.close(); } catch (e) {}
            eventSource = null;
        }
        const closeUrl = "/tab-close?id=" + encodeURIComponent(tabId);
        if (navigator.sendBeacon) {
            navigator.sendBeacon(closeUrl);
        } else {
            try { fetch(closeUrl, { method: "POST", keepalive: true }); } catch (e) {}
        }
    }

    window.addEventListener("pagehide", notifyTabClose);
    window.addEventListener("beforeunload", notifyTabClose);
})();
</script>
"""


def registerPreviewRoute(fastapiApp):
    # 오디오/영상 시간 클릭 시 즉시 구간 탐색(HTTP Range)이 가능하도록 미리듣기 라우트를 등록함
    from starlette.responses import FileResponse, Response

    def servePreviewAudio():
        with previewLock:
            currentPath = previewAudioPath
            currentMime = previewAudioMediaType
        if not currentPath or not Path(currentPath).exists():
            return Response(status_code=404)
        return FileResponse(
            path=currentPath,
            media_type=currentMime,
            headers={"Cache-Control": "no-store"},
        )

    fastapiApp.add_api_route("/preview-audio", servePreviewAudio, methods=["GET"])


def registerTabRoutes(fastapiApp):
    # 브라우저 탭 열림/닫힘을 감지하는 SSE 스트림과 비콘 라우트를 등록함
    from starlette.requests import Request
    from starlette.responses import Response, StreamingResponse

    async def tabStream(request: Request):
        clientId = request.query_params.get("id") or f"tab-{time.time_ns()}"
        registerTabClient(clientId)

        async def eventGenerator():
            try:
                yield "retry: 1000\n\n"
                while not isShuttingDown:
                    if await request.is_disconnected():
                        break
                    yield ": ping\n\n"
                    for _ in range(10):
                        if isShuttingDown or await request.is_disconnected():
                            return
                        await asyncio.sleep(0.5)
            except asyncio.CancelledError:
                pass
            finally:
                unregisterTabClient(clientId, reason="stream_closed")

        return StreamingResponse(
            eventGenerator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache, no-store",
                "X-Accel-Buffering": "no",
            },
        )

    def tabClose(request: Request):
        clientId = request.query_params.get("id")
        if clientId:
            unregisterTabClient(clientId, reason="tab_close_beacon")
        return Response(status_code=204)

    fastapiApp.add_api_route("/tab-stream", tabStream, methods=["GET"])
    fastapiApp.add_api_route("/tab-close", tabClose, methods=["POST"])


def writeSplashStatus(text):
    # 로딩 창 프로세스에 현재 진행 문구를 전달함
    if not splashStatusFilePath:
        return
    try:
        Path(splashStatusFilePath).write_text(text, encoding="utf-8")
    except Exception:
        pass


def closeSplashProcess():
    # 로딩 창 프로세스를 정리하고 임시 상태 파일을 지움
    global splashProc
    writeSplashStatus("DONE")
    if splashProc is not None:
        try:
            splashProc.wait(timeout=1.0)
        except Exception:
            try:
                splashProc.terminate()
            except Exception:
                pass
        splashProc = None
    for fPath in (splashStatusFilePath, splashCancelFilePath):
        if fPath:
            try:
                Path(fPath).unlink(missing_ok=True)
            except Exception:
                pass


def isProcessAlive(pidVal):
    # 부모 프로세스가 아직 살아 있는지 확인함
    try:
        processQueryLimitedInfo = 0x1000
        handle = ctypes.windll.kernel32.OpenProcess(processQueryLimitedInfo, False, int(pidVal))
        if not handle:
            return False
        exitCode = ctypes.c_ulong()
        ok = ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(exitCode))
        ctypes.windll.kernel32.CloseHandle(handle)
        stillActive = 259
        return bool(ok) and exitCode.value == stillActive
    except Exception:
        return False


def runSplashSubprocess(parentPid, statusPathStr, cancelPathStr):
    # 메인 프로세스와 분리된 가벼운 창에서 로딩 상태를 표시함
    import tkinter as tk
    from tkinter import ttk

    statusPath = Path(statusPathStr)
    cancelPath = Path(cancelPathStr)

    root = tk.Tk()
    root.title("음성 받아쓰기")
    root.resizable(False, False)
    root.attributes("-topmost", True)

    winWidth, winHeight = 360, 130
    screenW = root.winfo_screenwidth()
    screenH = root.winfo_screenheight()
    posX = max(0, (screenW - winWidth) // 2)
    posY = max(0, (screenH - winHeight) // 2)
    root.geometry(f"{winWidth}x{winHeight}+{posX}+{posY}")

    frame = ttk.Frame(root, padding=18)
    frame.pack(fill="both", expand=True)

    titleLbl = ttk.Label(frame, text="음성 받아쓰기 실행 중...", font=("Malgun Gothic", 11, "bold"))
    titleLbl.pack(anchor="w")

    statusVar = tk.StringVar(value="프로그램을 시작하고 있어요...")
    statusLbl = ttk.Label(frame, textvariable=statusVar, font=("Malgun Gothic", 9))
    statusLbl.pack(anchor="w", pady=(6, 10))

    progressBar = ttk.Progressbar(frame, mode="indeterminate", length=320)
    progressBar.pack(fill="x")
    progressBar.start(12)

    def onSplashClose():
        try:
            cancelPath.write_text("CANCEL", encoding="utf-8")
        except Exception:
            pass
        try:
            progressBar.stop()
            root.destroy()
        except Exception:
            pass

    root.protocol("WM_DELETE_WINDOW", onSplashClose)

    def pollStatus():
        try:
            if not isProcessAlive(parentPid):
                progressBar.stop()
                root.destroy()
                return
            if statusPath.exists():
                text = statusPath.read_text(encoding="utf-8").strip()
                if text == "DONE":
                    progressBar.stop()
                    root.destroy()
                    return
                if text:
                    statusVar.set(text)
        except Exception:
            pass
        root.after(100, pollStatus)

    root.after(100, pollStatus)
    root.mainloop()


def startSplashProcess():
    # 메인 프로세스 실행 직후 별도 프로세스로 로딩 창을 띄움
    global splashStatusFilePath, splashCancelFilePath, splashProc
    try:
        tempRoot = Path(tempfile.gettempdir())
        pidNum = os.getpid()
        splashStatusFilePath = str(tempRoot / f"voice_sub_splash_status_{pidNum}.txt")
        splashCancelFilePath = str(tempRoot / f"voice_sub_splash_cancel_{pidNum}.txt")
        Path(splashCancelFilePath).unlink(missing_ok=True)
        writeSplashStatus("라이브러리를 불러오는 중이에요...")
        creationFlags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        splashProc = subprocess.Popen(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--splash",
                str(pidNum),
                splashStatusFilePath,
                splashCancelFilePath,
            ],
            creationflags=creationFlags,
        )
    except Exception as exc:
        appLogger.warning(f"로딩 창 시작 실패(무시하고 계속 진행함): {exc}")


def checkSplashCancelled():
    # 사용자가 로딩 창을 직접 닫았는지 확인함
    if splashCancelFilePath and Path(splashCancelFilePath).exists():
        appLogger.info("사용자가 로딩 창을 닫아 프로그램을 종료함")
        shutdownApp()


def main():
    global gradioBlocks, trayIcon, selectedModelId

    appStart = time.perf_counter()
    if not acquireSingleInstance():
        sys.exit(0)

    startSplashProcess()

    try:
        writeSplashStatus("라이브러리를 불러오는 중이에요...")
        ensureDependencies()
        checkSplashCancelled()

        startupCfg = loadRetentionSettings()
        selectedModelId = startupCfg["selectedModel"]
        modelShort = getModelInfo(selectedModelId)["shortName"]
        writeSplashStatus(f"{modelShort} 모델을 불러오는 중이에요...")
        loadModel(selectedModelId)
        checkSplashCancelled()

        writeSplashStatus("저장소 정리 확인 중이에요...")
        runAutoCleanupIfEnabled()

        writeSplashStatus("웹 화면을 준비하고 있어요...")
        gradioBlocks = buildGradioApp()
        gradioBlocks.queue()
        fastapiApp, _, _ = gradioBlocks.launch(
            server_name=serverHost,
            server_port=serverPort,
            inbrowser=False,
            quiet=True,
            prevent_thread_lock=True,
            show_error=True,
            css=appCss,
            head=appHead,
        )
        registerPreviewRoute(fastapiApp)
        registerTabRoutes(fastapiApp)

        waitStart = time.perf_counter()
        while not isPortOpen(serverHost, serverPort) and (time.perf_counter() - waitStart) < 10.0:
            time.sleep(0.1)

        totalBootSec = time.perf_counter() - appStart
        appLogger.info(f"웹 화면 준비 완료: {appUrl} (총 시작 소요 시간: {totalBootSec:.2f}초)")
    except Exception as exc:
        closeSplashProcess()
        appLogger.exception(f"초기화 실패: {exc}")
        ctypes.windll.user32.MessageBoxW(0, str(exc), "음성 받아쓰기 오류", 0x10)
        releaseSingleInstance()
        sys.exit(1)

    closeSplashProcess()
    openBrowserSafe(appUrl)

    trayMenu = pystray.Menu(
        pystray.MenuItem("화면 열기", onTrayOpen, default=True),
        pystray.MenuItem("종료", onTrayExit),
    )
    trayIcon = pystray.Icon(
        "VoiceSubtitleAI",
        createTrayImage(),
        "음성 받아쓰기",
        trayMenu,
    )
    trayIcon.run()

    # 트레이 루프가 종료 요청으로 빠져나왔을 때 shutdownApp() 마무리를 기다림
    if isShuttingDown:
        time.sleep(2.5)


if __name__ == "__main__":
    if len(sys.argv) >= 5 and sys.argv[1] == "--splash":
        runSplashSubprocess(int(sys.argv[2]), sys.argv[3], sys.argv[4])
    else:
        main()
