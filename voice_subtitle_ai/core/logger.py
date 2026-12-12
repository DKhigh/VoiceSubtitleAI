import logging
import sys
from datetime import datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent.parent
LOG_PATH = BASE_DIR / "voice_subtitle_ai.log"
LOG_MAX_BYTES = 10 * 1024 * 1024  # 10 MB per file
LOG_BACKUP_COUNT = 5


class _LocalTimeFormatter(logging.Formatter):
    """환경 변수와 무관하게 항상 현재 로컬 시스템 시각으로 로그 타임스탬프를 기록한다."""

    def formatTime(self, record, datefmt=None):
        dt = datetime.fromtimestamp(record.created).astimezone()
        if datefmt:
            return dt.strftime(datefmt)
        return dt.strftime("%Y-%m-%d %H:%M:%S")


class LogStream:
    """pythonw.exe 환경에서 stdout/stderr가 None일 때 라이브러리 출력 오류를 방지한다."""

    def __init__(self, logger_obj: logging.Logger, level: int):
        self.logger_obj = logger_obj
        self.level = level
        self.encoding = "utf-8"
        self.buffer_text = ""

    def write(self, text: str):
        if not text:
            return 0
        self.buffer_text += text
        while "\n" in self.buffer_text:
            line, self.buffer_text = self.buffer_text.split("\n", 1)
            clean_line = line.rstrip("\r")
            if clean_line:
                self.logger_obj.log(self.level, clean_line)
        return len(text)

    def flush(self):
        clean_line = self.buffer_text.strip()
        if clean_line:
            self.logger_obj.log(self.level, clean_line)
        self.buffer_text = ""

    def isatty(self):
        return False


def setup_logging(name: str = "VoiceSubtitleAI") -> logging.Logger:
    logger_obj = logging.getLogger(name)
    if logger_obj.handlers:
        return logger_obj
    logger_obj.setLevel(logging.INFO)
    logger_obj.propagate = False

    formatter = _LocalTimeFormatter(
        fmt="%(asctime)s.%(msecs)03d [%(levelname)s] [%(name)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    fh = RotatingFileHandler(
        LOG_PATH,
        maxBytes=LOG_MAX_BYTES,
        backupCount=LOG_BACKUP_COUNT,
        encoding="utf-8",
    )
    fh.setFormatter(formatter)
    logger_obj.addHandler(fh)

    # voice_subtitle_ai.* 하위 모듈 로거(vllm_client, smart_postprocess 등)도 동일 로그 파일에 기록
    pkg_logger = logging.getLogger("voice_subtitle_ai")
    pkg_logger.setLevel(logging.INFO)
    pkg_logger.propagate = False
    if not pkg_logger.handlers:
        pkg_logger.addHandler(fh)

    if sys.stdout is not None:
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(formatter)
        logger_obj.addHandler(sh)
        if len(pkg_logger.handlers) < 2:
            pkg_logger.addHandler(sh)
    else:
        sys.stdout = LogStream(logger_obj, logging.INFO)

    if sys.stderr is not None:
        try:
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    else:
        sys.stderr = LogStream(logger_obj, logging.ERROR)

    return logger_obj


app_logger = setup_logging()
