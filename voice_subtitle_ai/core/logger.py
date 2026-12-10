import logging
import sys
from pathlib import Path

BASE_DIR = Path(r"D:\VoiceSubtitleAI")
LOG_PATH = BASE_DIR / "voice_subtitle_ai.log"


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

    formatter = logging.Formatter(
        fmt="%(asctime)s [%(levelname)s] [%(name)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    fh = logging.FileHandler(LOG_PATH, encoding="utf-8")
    fh.setFormatter(formatter)
    logger_obj.addHandler(fh)

    if sys.stdout is not None:
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(formatter)
        logger_obj.addHandler(sh)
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
