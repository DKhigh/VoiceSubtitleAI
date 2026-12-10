import threading
import time
from pathlib import Path
from typing import Callable

from watchdog.events import FileSystemEventHandler
from watchdog.observers import Observer

from ..core.config import SUPPORTED_EXTENSIONS
from ..core.logger import app_logger


class _WatchEventBridge(FileSystemEventHandler):
    def __init__(self, on_candidate: Callable[[Path], None]):
        self.on_candidate = on_candidate

    def on_created(self, event):
        if not event.is_directory:
            self.on_candidate(Path(event.src_path))

    def on_modified(self, event):
        if not event.is_directory:
            self.on_candidate(Path(event.src_path))

    def on_moved(self, event):
        if not event.is_directory:
            self.on_candidate(Path(event.dest_path))


class MultiWatchFolderManager:
    """OBS 녹음 폴더 등을 감시하다가 크기 안정화 + Windows 파일 잠금 해제 시 배치 큐에 등록한다."""

    def __init__(self, on_file_ready: Callable[[Path], None], stable_sec: float = 4.0):
        self.on_file_ready = on_file_ready
        self.stable_sec = stable_sec
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._observer: Optional[Observer] = None  # type: ignore[name-defined]
        self._pending: dict[Path, tuple[int, float, float]] = {}
        self._seen_paths: set[str] = set()
        self._folders: list[str] = []
        self._enabled = False
        self._poll_thread = threading.Thread(target=self._poll_loop, name="WatchFolderStablePoller", daemon=True)
        self._poll_thread_started = False

    def start(self, folders: list[str], enabled: bool):
        if not self._poll_thread_started:
            self._poll_thread.start()
            self._poll_thread_started = True
        self.configure(folders, enabled)

    def configure(self, folders: list[str], enabled: bool):
        clean_folders = [str(Path(f)) for f in (folders or []) if str(f).strip()]
        with self._lock:
            self._folders = clean_folders
            self._enabled = bool(enabled)
            if self._observer is not None:
                try:
                    self._observer.stop()
                    self._observer.join(timeout=2.0)
                except Exception:
                    pass
                self._observer = None
            self._pending.clear()

            if self._enabled and clean_folders:
                obs = Observer()
                bridge = _WatchEventBridge(self._mark_candidate)
                scheduled = 0
                for folder in clean_folders:
                    p = Path(folder)
                    if p.exists() and p.is_dir():
                        obs.schedule(bridge, str(p), recursive=False)
                        scheduled += 1
                if scheduled > 0:
                    obs.start()
                    self._observer = obs
                    app_logger.info(f"감시 폴더 {scheduled}개 모니터링 시작: {clean_folders}")

    def stop(self):
        self._stop.set()
        with self._lock:
            if self._observer is not None:
                try:
                    self._observer.stop()
                    self._observer.join(timeout=2.0)
                except Exception:
                    pass
                self._observer = None

    def _mark_candidate(self, path: Path):
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS or path.name.startswith("."):
            return
        try:
            st = path.stat()
            init_state = (st.st_size, st.st_mtime, time.monotonic())
        except OSError:
            init_state = (-1, -1.0, time.monotonic())
        norm_key = str(path.resolve()) if path.exists() else str(path)
        with self._lock:
            if not self._enabled or norm_key in self._seen_paths:
                return
            self._pending[path] = init_state

    @staticmethod
    def is_file_unlocked(path: Path) -> bool:
        try:
            with open(path, "rb+"):
                return True
        except OSError:
            return False

    def _poll_loop(self):
        while not self._stop.is_set():
            now = time.monotonic()
            ready_list: list[Path] = []
            with self._lock:
                if self._enabled:
                    for p in list(self._pending.keys()):
                        if not p.exists():
                            self._pending.pop(p, None)
                            continue
                        try:
                            st = p.stat()
                        except OSError:
                            continue
                        prev_size, prev_mtime, stable_since = self._pending[p]
                        if st.st_size > 0 and st.st_size == prev_size and st.st_mtime == prev_mtime:
                            if (now - stable_since) >= self.stable_sec and self.is_file_unlocked(p):
                                self._pending.pop(p, None)
                                self._seen_paths.add(str(p.resolve()))
                                ready_list.append(p)
                        else:
                            self._pending[p] = (st.st_size, st.st_mtime, now)

            for ready_path in ready_list:
                try:
                    self.on_file_ready(ready_path)
                except Exception as exc:
                    app_logger.warning(f"감시 폴더 파일 큐 등록 실패({ready_path}): {exc}")
            time.sleep(1.0)


from typing import Optional  # noqa: E402
