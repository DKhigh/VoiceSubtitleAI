import json
import shutil
import subprocess
import threading
from pathlib import Path
from typing import Callable, Optional

from ..core.logger import app_logger


def get_track_speaker_label(track_idx: int, raw_title: str) -> str:
    cleaned = str(raw_title or "").strip()
    if cleaned.lower() in {"mic", "microphone", "마이크", "마이크 입력", "내 마이크"}:
        return "나"
    if cleaned:
        return cleaned
    return f"트랙 {track_idx + 1}"


def probe_audio_tracks(input_path: Path) -> list[dict]:
    """ffprobe로 파일 내 오디오 트랙 목록과 화자 이름을 조회한다."""
    default_single = [{"audioIndex": 0, "label": None, "title": ""}]
    ffprobe_bin = shutil.which("ffprobe")
    if not ffprobe_bin:
        return default_single

    cmd = [
        ffprobe_bin,
        "-v",
        "error",
        "-select_streams",
        "a",
        "-show_entries",
        "stream=index:stream_tags=title",
        "-of",
        "json",
        str(input_path),
    ]
    creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=creation_flags,
            timeout=30,
        )
        if res.returncode != 0:
            return default_single
        payload = json.loads(res.stdout or "{}")
        streams = payload.get("streams") or []
        if len(streams) <= 1:
            return default_single
        tracks = []
        for idx, stream_info in enumerate(streams):
            tags = stream_info.get("tags") or {}
            raw_title = str(tags.get("title") or "").strip()
            tracks.append(
                {
                    "audioIndex": idx,
                    "label": get_track_speaker_label(idx, raw_title),
                    "title": raw_title,
                }
            )
        return tracks
    except Exception as exc:
        app_logger.warning(f"오디오 트랙 조회 실패(단일 트랙 진행): {exc}")
        return default_single


def probe_media_duration(input_path: Path) -> float:
    ffprobe_bin = shutil.which("ffprobe")
    if not ffprobe_bin:
        return 0.0
    cmd = [
        ffprobe_bin,
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "json",
        str(input_path),
    ]
    creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=creation_flags,
            timeout=20,
        )
        if res.returncode == 0:
            data = json.loads(res.stdout or "{}")
            return float((data.get("format") or {}).get("duration") or 0.0)
    except Exception:
        pass
    return 0.0


def run_ffmpeg_with_cancel(
    cmd: list[str],
    cancel_event: Optional[threading.Event] = None,
    duration_sec: float = 0.0,
    progress_callback: Optional[Callable[[float], None]] = None,
) -> tuple[int, str]:
    creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    use_progress = progress_callback is not None and duration_sec > 0.0
    run_cmd = list(cmd)
    if use_progress and "-progress" not in run_cmd:
        # Insert -progress pipe:1 -nostats right after ffmpeg binary
        run_cmd[1:1] = ["-progress", "pipe:1", "-nostats"]

    proc = subprocess.Popen(
        run_cmd,
        stdout=subprocess.PIPE if use_progress else subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        creationflags=creation_flags,
    )

    reader_thread: Optional[threading.Thread] = None
    if use_progress and proc.stdout is not None:
        total_us = max(1.0, float(duration_sec) * 1_000_000.0)

        def _read_progress():
            try:
                for raw_line in proc.stdout:
                    line = raw_line.decode("utf-8", errors="ignore").strip()
                    if line.startswith("out_time_us="):
                        val = line.split("=", 1)[1].strip()
                        if val.isdigit():
                            pct = min(99.0, max(0.0, (float(val) / total_us) * 100.0))
                            progress_callback(pct)
                    elif line == "progress=end":
                        progress_callback(100.0)
            except Exception:
                pass

        reader_thread = threading.Thread(target=_read_progress, daemon=True)
        reader_thread.start()

    while proc.poll() is None:
        if cancel_event is not None and cancel_event.is_set():
            try:
                proc.terminate()
                proc.wait(timeout=2)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
            raise InterruptedError("사용자 요청으로 ffmpeg 작업을 중단했습니다.")
        try:
            proc.wait(timeout=0.25)
        except subprocess.TimeoutExpired:
            continue

    if reader_thread is not None:
        reader_thread.join(timeout=1.0)
    err_bytes = proc.stderr.read() if proc.stderr else b""
    err_text = err_bytes.decode("utf-8", errors="replace").strip() if err_bytes else ""
    return proc.returncode, err_text


def extract_wav_16k(
    input_path: Path,
    wav_path: Path,
    audio_stream_index: Optional[int] = None,
    cancel_event: Optional[threading.Event] = None,
    duration_sec: float = 0.0,
    progress_callback: Optional[Callable[[float], None]] = None,
):
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError(
            "ffmpeg를 찾을 수 없습니다. 터미널에서 'winget install Gyan.FFmpeg' 실행 후 다시 시도해 주세요."
        )

    cmd = [ffmpeg_bin, "-y", "-loglevel", "error", "-i", str(input_path)]
    if audio_stream_index is not None:
        cmd.extend(["-map", f"0:a:{audio_stream_index}"])
    cmd.extend(["-vn", "-ac", "1", "-ar", "16000", "-f", "wav", str(wav_path)])

    ret_code, err_msg = run_ffmpeg_with_cancel(
        cmd,
        cancel_event=cancel_event,
        duration_sec=duration_sec,
        progress_callback=progress_callback,
    )
    if ret_code != 0:
        tail_err = err_msg.splitlines()[-1] if err_msg else "알 수 없는 ffmpeg 오류"
        raise RuntimeError(f"ffmpeg 오디오 추출 실패: {tail_err}")


def build_preview_mp3(
    wav_paths: list[Path],
    dest_mp3_path: Path,
    cancel_event: Optional[threading.Event] = None,
    duration_sec: float = 0.0,
    progress_callback: Optional[Callable[[float], None]] = None,
) -> bool:
    """여러 트랙 WAV를 64kbps 경량 MP3 미리듣기 파일로 병합 저장한다."""
    valid_wavs = [p for p in wav_paths if p and p.exists()]
    if not valid_wavs:
        return False
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        return False

    dest_mp3_path.parent.mkdir(parents=True, exist_ok=True)
    if len(valid_wavs) >= 2:
        cmd = [ffmpeg_bin, "-y", "-loglevel", "error"]
        for wp in valid_wavs:
            cmd.extend(["-i", str(wp)])
        cmd.extend(
            [
                "-filter_complex",
                f"amix=inputs={len(valid_wavs)}:duration=longest:normalize=0",
                "-codec:a",
                "libmp3lame",
                "-b:a",
                "64k",
                str(dest_mp3_path),
            ]
        )
    else:
        cmd = [
            ffmpeg_bin,
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(valid_wavs[0]),
            "-codec:a",
            "libmp3lame",
            "-b:a",
            "64k",
            str(dest_mp3_path),
        ]

    ret_code, err_msg = run_ffmpeg_with_cancel(
        cmd,
        cancel_event=cancel_event,
        duration_sec=duration_sec,
        progress_callback=progress_callback,
    )
    if ret_code == 0 and dest_mp3_path.exists() and dest_mp3_path.stat().st_size > 0:
        return True
    dest_mp3_path.unlink(missing_ok=True)
    app_logger.warning(f"미리듣기 MP3 생성 건너뜀: {err_msg}")
    return False
