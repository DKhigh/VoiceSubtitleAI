import copy
import json
import logging
import os
import re
import sys
import tempfile
from pathlib import Path

# 실행 파일 기준 경로와 설정/로그 파일 경로를 먼저 잡음
baseDir = Path(__file__).resolve().parent
configFilePath = baseDir / "config.json"
logFilePath = baseDir / "voice_ptt.log"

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


def setupLogging(loggerName="VoicePTT"):
    # UTF-8 로그 파일 기록기와 표준 출력 핸들러를 설정함
    loggerObj = logging.getLogger(loggerName)
    loggerObj.setLevel(logging.INFO)
    loggerObj.handlers.clear()
    loggerObj.propagate = False

    formatter = logging.Formatter(
        fmt="%(asctime)s [%(levelname)s] [%(name)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    fileHandler = logging.FileHandler(logFilePath, encoding="utf-8")
    fileHandler.setFormatter(formatter)
    loggerObj.addHandler(fileHandler)

    if sys.stdout is not None:
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
        streamHandler = logging.StreamHandler(sys.stdout)
        streamHandler.setFormatter(formatter)
        loggerObj.addHandler(streamHandler)
    else:
        sys.stdout = LogStream(loggerObj, logging.INFO)

    if sys.stderr is not None:
        try:
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    else:
        sys.stderr = LogStream(loggerObj, logging.ERROR)

    return loggerObj


def getModelInfo(targetModelId):
    # 모델 ID에 해당하는 표시 이름과 배치 설정 정보를 반환함
    return modelCatalog.get(targetModelId, modelCatalog[defaultModelId])


def getBatchSizeForModel(targetModelId):
    # GPU 전용 추론에서 모델별 권장 배치 크기(2B=1, Nano=2)를 반환함
    return int(getModelInfo(targetModelId)["cudaBatchSize"])


def getDefaultConfig():
    # 기본 설정 사전 복사본을 반환함
    return {
        "server_host": "127.0.0.1",
        "server_port": 8000,
        "model_id": defaultModelId,
        "language": "ko",
        "transcript_mode": "clean",
        "ptt_hotkey": {
            "kind": "keyboard",
            "vkCode": 255,
            "scanCode": 0,
            "isExtended": False,
            "modifiers": [],
            "mouseButton": None,
            "label": "우측 Fn (기본 · 신호 미감지 시 변경 필요)",
        },
        "audio_device_index": None,
        "audio_device_name": "",
        "min_hold_sec": 0.25,
        "key_release_delay_ms": 40,
        "char_delay_ms": 1.5,
        "auto_enter": False,
        "clipboard_fallback": False,
        "notify_beep": True,
        "notify_badge": True,
    }


def _clampFloat(val, defaultVal, minVal, maxVal):
    # 실수 설정값을 안전한 범위로 보정함
    try:
        numVal = float(val)
    except (TypeError, ValueError):
        return defaultVal
    if numVal != numVal:
        return defaultVal
    return max(minVal, min(maxVal, numVal))


def _clampInt(val, defaultVal, minVal, maxVal):
    # 정수 설정값을 안전한 범위로 보정함
    try:
        numVal = int(val)
    except (TypeError, ValueError):
        return defaultVal
    return max(minVal, min(maxVal, numVal))


def _normalizeHotkey(rawHotkey, defaultHotkey):
    # 단축키 설정 객체를 키보드/마우스 규격에 맞게 검증하고 보정함
    if not isinstance(rawHotkey, dict):
        return copy.deepcopy(defaultHotkey)

    kind = rawHotkey.get("kind")
    if kind not in ("keyboard", "mouse"):
        return copy.deepcopy(defaultHotkey)

    if kind == "mouse":
        mouseButton = rawHotkey.get("mouseButton")
        if mouseButton not in ("XBUTTON1", "XBUTTON2"):
            return copy.deepcopy(defaultHotkey)
        defaultLabel = "Mouse4 (측면 뒤로)" if mouseButton == "XBUTTON1" else "Mouse5 (측면 앞으로)"
        label = str(rawHotkey.get("label") or defaultLabel).strip() or defaultLabel
        return {
            "kind": "mouse",
            "vkCode": None,
            "scanCode": None,
            "isExtended": False,
            "modifiers": [],
            "mouseButton": mouseButton,
            "label": label,
        }

    try:
        vkCode = int(rawHotkey.get("vkCode", defaultHotkey["vkCode"]))
    except (TypeError, ValueError):
        vkCode = defaultHotkey["vkCode"]
    if vkCode < 0 or vkCode > 255:
        vkCode = defaultHotkey["vkCode"]

    try:
        scanCode = int(rawHotkey.get("scanCode", 0) or 0)
    except (TypeError, ValueError):
        scanCode = 0
    scanCode = max(0, scanCode)

    isExtended = bool(rawHotkey.get("isExtended", False))
    allowedMods = ("ctrl", "shift", "alt", "win")
    rawMods = rawHotkey.get("modifiers", [])
    cleanMods = []
    if isinstance(rawMods, list):
        for modName in allowedMods:
            if modName in rawMods and modName not in cleanMods:
                cleanMods.append(modName)

    label = str(rawHotkey.get("label") or "").strip()
    if not label:
        label = defaultHotkey["label"] if vkCode == 255 and not cleanMods else f"VK={vkCode}"

    return {
        "kind": "keyboard",
        "vkCode": vkCode,
        "scanCode": scanCode,
        "isExtended": isExtended,
        "modifiers": cleanMods,
        "mouseButton": None,
        "label": label,
    }


def normalizeConfig(rawCfg):
    # 설정 사전을 검증하고 누락되거나 잘못된 값을 기본값으로 채움
    defaults = getDefaultConfig()
    if not isinstance(rawCfg, dict):
        return defaults

    cfg = copy.deepcopy(defaults)

    hostVal = str(rawCfg.get("server_host", defaults["server_host"])).strip()
    cfg["server_host"] = hostVal or defaults["server_host"]
    cfg["server_port"] = _clampInt(rawCfg.get("server_port"), defaults["server_port"], 1024, 65535)

    modelId = str(rawCfg.get("model_id", defaults["model_id"])).strip()
    cfg["model_id"] = modelId if modelId in modelCatalog else defaults["model_id"]

    langVal = str(rawCfg.get("language", defaults["language"])).strip()
    cfg["language"] = langVal if langVal in ("ko", "auto") else defaults["language"]

    modeVal = str(rawCfg.get("transcript_mode", defaults["transcript_mode"])).strip()
    cfg["transcript_mode"] = modeVal if modeVal in ("clean", "verbatim") else defaults["transcript_mode"]

    cfg["ptt_hotkey"] = _normalizeHotkey(rawCfg.get("ptt_hotkey"), defaults["ptt_hotkey"])

    rawDevIdx = rawCfg.get("audio_device_index")
    if rawDevIdx is None or rawDevIdx == "":
        cfg["audio_device_index"] = None
    else:
        try:
            idxNum = int(rawDevIdx)
            cfg["audio_device_index"] = idxNum if idxNum >= 0 else None
        except (TypeError, ValueError):
            cfg["audio_device_index"] = None

    cfg["audio_device_name"] = str(rawCfg.get("audio_device_name", "") or "").strip()
    cfg["min_hold_sec"] = round(_clampFloat(rawCfg.get("min_hold_sec"), defaults["min_hold_sec"], 0.05, 5.0), 3)
    cfg["key_release_delay_ms"] = _clampInt(
        rawCfg.get("key_release_delay_ms"), defaults["key_release_delay_ms"], 0, 500
    )
    cfg["char_delay_ms"] = round(_clampFloat(rawCfg.get("char_delay_ms"), defaults["char_delay_ms"], 0.0, 50.0), 2)
    cfg["auto_enter"] = bool(rawCfg.get("auto_enter", defaults["auto_enter"]))
    cfg["clipboard_fallback"] = bool(rawCfg.get("clipboard_fallback", defaults["clipboard_fallback"]))
    cfg["notify_beep"] = bool(rawCfg.get("notify_beep", defaults["notify_beep"]))
    cfg["notify_badge"] = bool(rawCfg.get("notify_badge", defaults["notify_badge"]))
    return cfg


def _writeJsonAtomic(destPath, payloadDict, errorLabel="설정"):
    # 사전을 임시 파일에 쓴 뒤 원자적으로 교체 저장함
    destPath.parent.mkdir(parents=True, exist_ok=True)
    jsonText = json.dumps(payloadDict, ensure_ascii=False, indent=2) + "\n"

    fd, tmpPathStr = tempfile.mkstemp(prefix=".json_tmp_", suffix=".json", dir=str(destPath.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as tmpFile:
            tmpFile.write(jsonText)
        os.replace(tmpPathStr, str(destPath))
    except Exception as exc:
        try:
            os.unlink(tmpPathStr)
        except OSError:
            pass
        raise RuntimeError(f"{errorLabel} 파일({destPath})을 저장하지 못했어요. 폴더 쓰기 권한을 확인해 주세요. (원인: {exc})") from exc


def saveConfig(cfgData, targetPath=None):
    # 정규화한 설정을 원자적으로 저장함
    destPath = Path(targetPath) if targetPath else configFilePath
    cleanCfg = normalizeConfig(cfgData)
    _writeJsonAtomic(destPath, cleanCfg, errorLabel="설정")
    return cleanCfg


def loadConfig(targetPath=None):
    # 설정 파일을 읽어 정규화하며, 파일이 없으면 기본 설정을 생성함
    srcPath = Path(targetPath) if targetPath else configFilePath
    if not srcPath.exists():
        defaultCfg = getDefaultConfig()
        saveConfig(defaultCfg, srcPath)
        return defaultCfg

    try:
        rawText = srcPath.read_text(encoding="utf-8")
        rawObj = json.loads(rawText)
        return normalizeConfig(rawObj)
    except Exception as exc:
        raise RuntimeError(
            f"설정 파일({srcPath})을 읽지 못했어요. JSON 문법이 올바른지 확인해 주세요. (원인: {exc})"
        ) from exc


def getVocabFilePath():
    # 비공개 단어 사전(vocab.json) 경로를 반환함 (환경 변수 또는 %LOCALAPPDATA%\VoicePTT\vocab.json)
    envOverride = os.environ.get("VOICEPTT_VOCAB_FILE", "").strip()
    if envOverride:
        return Path(envOverride)
    localAppData = os.environ.get("LOCALAPPDATA", "").strip()
    baseLocalDir = Path(localAppData) if localAppData else (Path.home() / "AppData" / "Local")
    return baseLocalDir / "VoicePTT" / "vocab.json"


def getDefaultVocab():
    # 비공개 단어 사전 기본 구조를 반환함
    return {
        "hotwords": {},
        "replacements": {},
    }


def normalizeVocab(rawObj):
    # 비공개 단어 사전의 hotwords와 replacements를 검증하고 정규화함
    defaults = getDefaultVocab()
    if not isinstance(rawObj, dict):
        return defaults

    rawHotwords = rawObj.get("hotwords", {})
    cleanHotwords = {}
    if isinstance(rawHotwords, dict):
        for k, v in rawHotwords.items():
            keyStr = str(k).strip()
            if not keyStr:
                continue
            try:
                numVal = float(v)
            except (TypeError, ValueError):
                continue
            if numVal != numVal:
                continue
            cleanHotwords[keyStr] = round(max(-10.0, min(10.0, numVal)), 2)
    elif isinstance(rawHotwords, list):
        for item in rawHotwords:
            keyStr = str(item).strip()
            if keyStr:
                cleanHotwords[keyStr] = 2.0

    rawRepl = rawObj.get("replacements", {})
    cleanRepl = {}
    if isinstance(rawRepl, dict):
        for k, v in rawRepl.items():
            keyStr = str(k)
            if keyStr:
                cleanRepl[keyStr] = str(v)

    return {
        "hotwords": cleanHotwords,
        "replacements": cleanRepl,
    }


def saveVocab(vocabData, targetPath=None):
    # 정규화한 비공개 단어 사전을 외부 경로에 원자적으로 저장함
    destPath = Path(targetPath) if targetPath else getVocabFilePath()
    cleanVocab = normalizeVocab(vocabData)
    _writeJsonAtomic(destPath, cleanVocab, errorLabel="비공개 단어 사전")
    return cleanVocab


def loadVocab(targetPath=None):
    # 비공개 단어 사전을 읽어 정규화하며, 파일이 없으면 빈 기본 사전을 생성함
    srcPath = Path(targetPath) if targetPath else getVocabFilePath()
    if not srcPath.exists():
        defaultVocab = getDefaultVocab()
        saveVocab(defaultVocab, srcPath)
        return defaultVocab

    try:
        rawText = srcPath.read_text(encoding="utf-8")
        rawObj = json.loads(rawText)
        return normalizeVocab(rawObj)
    except Exception as exc:
        raise RuntimeError(
            f"비공개 단어 사전({srcPath})을 읽지 못했어요. JSON 문법이 올바른지 확인해 주세요. (원인: {exc})"
        ) from exc


def applyReplacements(text, replacementsMap):
    # 치환 사전을 긴 키 우선 단일 패스 정규식으로 적용해 연쇄 치환을 막음
    if not text or not isinstance(replacementsMap, dict):
        return text

    validItems = [(str(k), str(v)) for k, v in replacementsMap.items() if str(k)]
    if not validItems:
        return text

    sortedKeys = sorted((k for k, _ in validItems), key=len, reverse=True)
    mapping = {k: v for k, v in validItems}
    pattern = re.compile("|".join(re.escape(k) for k in sortedKeys))
    return pattern.sub(lambda m: mapping[m.group(0)], text)
