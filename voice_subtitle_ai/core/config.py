import copy
import json
import re
from pathlib import Path
from typing import Any

DEFAULT_MODEL_ID = "CohereLabs/cohere-transcribe-2.0-vllm"

MODEL_CATALOG = {
    "CohereLabs/cohere-transcribe-2.0-vllm": {
        "repoId": "CohereLabs/cohere-transcribe-2.0-vllm",
        "quantization": None,
        "label": "Cohere Transcribe 2 (vLLM 2B · 고속)",
        "shortName": "Cohere Transcribe 2 (vLLM 2B)",
        "cudaBatchSize": 16,
    },
    "CohereLabs/cohere-transcribe-2.0-nano-vllm": {
        "repoId": "CohereLabs/cohere-transcribe-2.0-nano-vllm",
        "quantization": None,
        "label": "Cohere Transcribe 2 Nano (vLLM 450M · 초고속)",
        "shortName": "Cohere Transcribe 2 Nano (vLLM)",
        "cudaBatchSize": 32,
    },
}

BASE_DIR = Path(r"D:\VoiceSubtitleAI")
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "output"
AUDIO_CACHE_DIR = OUTPUT_DIR / "audio_cache"
DB_PATH = DATA_DIR / "voice_subtitle.db"
SETTINGS_PATH = DATA_DIR / "settings.json"
LEGACY_RETENTION_PATH = OUTPUT_DIR / ".retention.json"

DEFAULT_GLOSSARY_PATH = BASE_DIR / "glossary.txt"
DEFAULT_PROMPT_PATH = BASE_DIR / "prompt.txt"
DEFAULT_TITLE_PROMPT_PATH = BASE_DIR / "title_prompt.txt"
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_OLLAMA_MODEL = "qwen3.5:4b"
DEFAULT_STT_DAEMON_URL = "http://127.0.0.1:8000"

SUPPORTED_EXTENSIONS = {
    ".mp3", ".wav", ".m4a", ".flac", ".ogg", ".opus", ".aac", ".wma",
    ".mp4", ".mkv", ".mov", ".avi", ".webm", ".ts",
}

DEFAULT_POST_PROCESS_PROMPT = (
    "너는 한국어 음성 인식(STT/ASR) 자막의 발음 기반 오인식을 교정하는 전문 후처리 에디터다.\n"
    "새로운 오류를 만들지 않는 선에서, 소리 내어 읽었을 때 발음이 같거나 비슷하지만 문맥상 뜻이 어색한 오인식을 확신이 있을 때 적극적으로 교정한다.\n\n"
    "[원문 보존 규칙 (절대 준수)]\n"
    "- 문맥이 자연스러운 멀쩡한 단어는 추측해 바꾸지 않는다.\n"
    "- 화자의 반말, 존댓말, 구어체, 비속어, 신조어, 추임새를 다듬거나 삭제하지 않는다.\n"
    "- 말로 푼 숫자 표현이나 강조 반복을 축약하지 않는다.\n"
    "- 영문·숫자·한글 뒤에 붙어 있는 조사·어미·단위·접미사는 절대 띄어 쓰지 않는다.\n\n"
    "[출력 형식 (100% 엄수)]\n"
    "- 입력의 [번호] 대사 형식, 번호 순서, 전체 줄 수를 한 줄도 바꾸지 말고 그대로 출력한다.\n"
    "- [참고용 이전 문맥]의 내용은 출력에 절대 포함하지 않는다.\n"
    "- 설명, 인사, 요약, 마크다운 코드 블록 없이 교정된 [번호] 대사 줄들만 출력한다."
)

DEFAULT_TITLE_PROMPT = (
    "너는 한국어 녹음·영상 자막 전체 내용을 읽고 핵심 주제를 한 줄로 정리해 파일 제목을 짓는 전문 에디터다.\n"
    "1. 전체 내용을 아우르는 하나의 자연스러운 요약 제목만 만든다.\n"
    "2. 쉼표(,)로 키워드를 이어 붙이는 나열식 제목은 절대 만들지 않는다.\n"
    "3. 10-26자 내외의 간결한 한국어 명사구 딱 한 줄만 출력한다."
)


def default_settings() -> dict[str, Any]:
    return {
        "ruleType": "days",
        "daysLimit": 7,
        "maxPairs": 20,
        "autoDeleteOnStart": True,
        "selectedModel": DEFAULT_MODEL_ID,
        "simpleReplaceEnabled": True,
        "postProcessEnabled": False,
        "autoTitleEnabled": False,
        "ollamaUrl": DEFAULT_OLLAMA_URL,
        "ollamaModel": DEFAULT_OLLAMA_MODEL,
        "keepRawBackup": True,
        "glossaryPath": str(DEFAULT_GLOSSARY_PATH),
        "promptPath": str(DEFAULT_PROMPT_PATH),
        "titlePromptPath": str(DEFAULT_TITLE_PROMPT_PATH),
        "sttDaemonUrl": DEFAULT_STT_DAEMON_URL,
        "watchFolders": [],
        "watchEnabled": False,
        "archiveAudioPolicy": "keep_preview",  # keep_preview | keep_source | delete_audio_keep_text
        "externalAiChunkSize": 80,
        "language": "ko",
        "transcriptMode": "clean",
    }


def resolve_config_file_path(path_str: str | None, fallback_path: Path) -> Path:
    raw_str = str(path_str or "").strip()
    if not raw_str:
        return fallback_path
    p = Path(raw_str)
    if not p.is_absolute():
        p = BASE_DIR / p
    return p


def read_text_file_safe(path_str: str | None, fallback_path: Path, default_text: str = "") -> str:
    target = resolve_config_file_path(path_str, fallback_path)
    if target.exists() and target.is_file():
        try:
            text = target.read_text(encoding="utf-8").strip()
            if text:
                return text
        except Exception:
            pass
    return default_text


def sanitize_output_stem(raw_name: str | None, fallback_stem: str = "output", max_len: int = 60) -> str:
    text = str(raw_name or "").strip()
    if text:
        for ext in sorted(SUPPORTED_EXTENSIONS | {".txt", ".srt"}, key=len, reverse=True):
            if text.lower().endswith(ext):
                text = text[: -len(ext)].strip()
                break
        text = re.sub(r'[\\/:*?"<>|\r\n\t]+', " ", text)
        text = re.sub(r"\s+", " ", text).strip(" .")
        if len(text) > max_len:
            text = text[:max_len].strip(" .")
    if text:
        return text
    if not fallback_stem:
        return ""
    safe_fb = re.sub(r'[\\/:*?"<>|\r\n\t]+', "_", str(fallback_stem)).strip(" .")
    return safe_fb or "output"


def resolve_unique_output_stem(base_stem: str, include_srt: bool = True, include_raw: bool = False) -> str:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    clean_base = sanitize_output_stem(base_stem, fallback_stem="output")

    def _has_collision(stem_val: str) -> bool:
        candidates = [OUTPUT_DIR / f"{stem_val}.txt"]
        if include_srt:
            candidates.append(OUTPUT_DIR / f"{stem_val}.srt")
        if include_raw:
            candidates.append(OUTPUT_DIR / f"{stem_val}_raw.txt")
            if include_srt:
                candidates.append(OUTPUT_DIR / f"{stem_val}_raw.srt")
        return any(p.exists() for p in candidates)

    if not _has_collision(clean_base):
        return clean_base
    suffix_idx = 2
    while _has_collision(f"{clean_base}_{suffix_idx}"):
        suffix_idx += 1
    return f"{clean_base}_{suffix_idx}"


def normalize_settings(raw: dict[str, Any] | None) -> dict[str, Any]:
    cfg = default_settings()
    if not isinstance(raw, dict):
        return cfg

    rule_type = str(raw.get("ruleType", cfg["ruleType"])).strip()
    cfg["ruleType"] = rule_type if rule_type in ("days", "count") else "days"
    try:
        cfg["daysLimit"] = max(1, min(365, int(raw.get("daysLimit", cfg["daysLimit"]))))
    except (TypeError, ValueError):
        pass
    try:
        cfg["maxPairs"] = max(1, min(500, int(raw.get("maxPairs", cfg["maxPairs"]))))
    except (TypeError, ValueError):
        pass
    cfg["autoDeleteOnStart"] = bool(raw.get("autoDeleteOnStart", cfg["autoDeleteOnStart"]))

    sel_model = str(raw.get("selectedModel", cfg["selectedModel"])).strip()
    cfg["selectedModel"] = sel_model if sel_model in MODEL_CATALOG else DEFAULT_MODEL_ID

    cfg["simpleReplaceEnabled"] = bool(raw.get("simpleReplaceEnabled", cfg["simpleReplaceEnabled"]))
    cfg["postProcessEnabled"] = bool(raw.get("postProcessEnabled", cfg["postProcessEnabled"]))
    cfg["autoTitleEnabled"] = bool(raw.get("autoTitleEnabled", cfg["autoTitleEnabled"]))
    cfg["ollamaUrl"] = str(raw.get("ollamaUrl", cfg["ollamaUrl"])).strip() or DEFAULT_OLLAMA_URL
    cfg["ollamaModel"] = str(raw.get("ollamaModel", cfg["ollamaModel"])).strip() or DEFAULT_OLLAMA_MODEL
    cfg["keepRawBackup"] = bool(raw.get("keepRawBackup", cfg["keepRawBackup"]))
    cfg["glossaryPath"] = str(raw.get("glossaryPath", cfg["glossaryPath"])).strip() or str(DEFAULT_GLOSSARY_PATH)
    cfg["promptPath"] = str(raw.get("promptPath", cfg["promptPath"])).strip() or str(DEFAULT_PROMPT_PATH)
    cfg["titlePromptPath"] = (
        str(raw.get("titlePromptPath", cfg["titlePromptPath"])).strip() or str(DEFAULT_TITLE_PROMPT_PATH)
    )
    cfg["sttDaemonUrl"] = str(raw.get("sttDaemonUrl", cfg["sttDaemonUrl"])).strip() or DEFAULT_STT_DAEMON_URL

    raw_folders = raw.get("watchFolders", [])
    if isinstance(raw_folders, list):
        clean_folders = []
        for f in raw_folders:
            fs = str(f).strip()
            if fs and fs not in clean_folders:
                clean_folders.append(fs)
        cfg["watchFolders"] = clean_folders
    cfg["watchEnabled"] = bool(raw.get("watchEnabled", cfg["watchEnabled"]))

    policy = str(raw.get("archiveAudioPolicy", cfg["archiveAudioPolicy"])).strip()
    cfg["archiveAudioPolicy"] = (
        policy if policy in ("keep_preview", "keep_source", "delete_audio_keep_text") else "keep_preview"
    )
    try:
        cfg["externalAiChunkSize"] = max(20, min(200, int(raw.get("externalAiChunkSize", cfg["externalAiChunkSize"]))))
    except (TypeError, ValueError):
        pass

    lang = str(raw.get("language", cfg["language"])).strip()
    cfg["language"] = lang if lang in ("ko", "auto", "en", "ja") else "ko"
    t_mode = str(raw.get("transcriptMode", cfg["transcriptMode"])).strip()
    cfg["transcriptMode"] = t_mode if t_mode in ("clean", "verbatim") else "clean"
    return cfg


def load_settings(settings_path: Path = SETTINGS_PATH) -> dict[str, Any]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    AUDIO_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    if settings_path.exists():
        try:
            raw_obj = json.loads(settings_path.read_text(encoding="utf-8"))
            return normalize_settings(raw_obj)
        except Exception:
            pass

    # 최초 실행 시 기존 output/.retention.json에서 설정을 자동 마이그레이션
    if settings_path == SETTINGS_PATH and LEGACY_RETENTION_PATH.exists():
        try:
            legacy_obj = json.loads(LEGACY_RETENTION_PATH.read_text(encoding="utf-8"))
            migrated = normalize_settings(legacy_obj)
            # 방향 2 방법 A 기본값: 일상에서는 결정론적 사전 치환만 기본 활성(Ollama 수동/선택)
            migrated["postProcessEnabled"] = bool(legacy_obj.get("v2PostProcessEnabled", False))
            save_settings(migrated, settings_path=settings_path, sync_legacy=False)
            return migrated
        except Exception:
            pass

    cfg = default_settings()
    save_settings(cfg, settings_path=settings_path, sync_legacy=(settings_path == SETTINGS_PATH))
    return cfg


def save_settings(
    new_settings: dict[str, Any],
    settings_path: Path = SETTINGS_PATH,
    sync_legacy: bool = True,
) -> dict[str, Any]:
    clean = normalize_settings(new_settings)
    settings_path.parent.mkdir(parents=True, exist_ok=True)
    settings_path.write_text(json.dumps(clean, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if sync_legacy and settings_path == SETTINGS_PATH:
        LEGACY_RETENTION_PATH.parent.mkdir(parents=True, exist_ok=True)
        legacy_keys = {
            "ruleType": clean["ruleType"],
            "daysLimit": clean["daysLimit"],
            "maxPairs": clean["maxPairs"],
            "autoDeleteOnStart": clean["autoDeleteOnStart"],
            "selectedModel": clean["selectedModel"],
            "simpleReplaceEnabled": clean["simpleReplaceEnabled"],
            "postProcessEnabled": clean["postProcessEnabled"],
            "autoTitleEnabled": clean["autoTitleEnabled"],
            "ollamaUrl": clean["ollamaUrl"],
            "ollamaModel": clean["ollamaModel"],
            "keepRawBackup": clean["keepRawBackup"],
            "glossaryPath": clean["glossaryPath"],
            "promptPath": clean["promptPath"],
            "titlePromptPath": clean["titlePromptPath"],
            "v2PostProcessEnabled": clean["postProcessEnabled"],
        }
        LEGACY_RETENTION_PATH.write_text(json.dumps(legacy_keys, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return copy.deepcopy(clean)
