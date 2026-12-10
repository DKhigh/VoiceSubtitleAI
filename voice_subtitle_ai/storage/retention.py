import time
from pathlib import Path
from typing import Any

from ..core.config import AUDIO_CACHE_DIR
from ..core.logger import app_logger
from .repository import SubtitleRepository


def apply_audio_retention(repo: SubtitleRepository, settings: dict[str, Any]) -> int:
    """설정된 오디오 보관 정책에 따라 오래된 미리듣기/캐시 오디오를 정리하되 DB 텍스트·FTS5 인덱스는 유지한다."""
    if not settings.get("autoDeleteOnStart", True):
        return 0
    policy = str(settings.get("archiveAudioPolicy") or "keep_preview")
    if policy == "keep_source":
        return 0

    rule_type = str(settings.get("ruleType") or "days")
    days_limit = max(1, int(settings.get("daysLimit", 7)))
    max_pairs = max(1, int(settings.get("maxPairs", 20)))

    recs = repo.list_recordings()
    now_ts = time.time()
    cutoff_ts = now_ts - (days_limit * 86400)
    removed_count = 0

    if policy == "delete_audio_keep_text":
        # audio_cache 내 오래된 파일 삭제 후 audio_status='missing' 표시 (텍스트 검색 유지)
        with_audio = [r for r in recs if r.get("preview_path") and Path(r["preview_path"]).exists()]
        targets = []
        if rule_type == "count":
            if len(with_audio) > max_pairs:
                targets = with_audio[max_pairs:]
        else:
            for r in with_audio:
                p = Path(r["preview_path"])
                try:
                    if p.stat().st_mtime < cutoff_ts:
                        targets.append(r)
                except OSError:
                    pass

        for r in targets:
            p = Path(r["preview_path"])
            try:
                p.unlink(missing_ok=True)
                repo.update_recording(int(r["id"]), preview_path=None, audio_status="missing")
                removed_count += 1
            except Exception as exc:
                app_logger.warning(f"만료 오디오 캐시 삭제 실패({p}): {exc}")

    # DB와 연결되지 않은 고아 캐시 파일 정리
    if AUDIO_CACHE_DIR.exists():
        known_previews = {
            str(Path(r["preview_path"]).resolve())
            for r in recs
            if r.get("preview_path")
        }
        for p in AUDIO_CACHE_DIR.glob("*.mp3"):
            try:
                if str(p.resolve()) not in known_previews and (now_ts - p.stat().st_mtime) > 3600:
                    p.unlink(missing_ok=True)
            except Exception:
                pass

    return removed_count
