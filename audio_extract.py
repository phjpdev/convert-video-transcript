"""Extract mono 16 kHz WAV audio from a video file via FFmpeg."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path


class FFmpegNotFoundError(RuntimeError):
    pass


class FFmpegExtractError(RuntimeError):
    pass


def _winget_ffmpeg_candidates() -> list[Path]:
    """Common WinGet install locations for Gyan.FFmpeg on Windows."""
    local = os.environ.get("LOCALAPPDATA")
    if not local:
        return []
    packages = Path(local) / "Microsoft" / "WinGet" / "Packages"
    if not packages.is_dir():
        return []
    return sorted(packages.glob("Gyan.FFmpeg*/**/bin/ffmpeg.exe"))


def _ffmpeg_candidates():
    """Paths to try, in order."""
    env = os.environ.get("FFMPEG_PATH")
    if env:
        yield Path(env)
    which = shutil.which("ffmpeg")
    if which:
        yield Path(which)
    for candidate in (
        Path(r"C:\ffmpeg\bin\ffmpeg.exe"),
        Path(r"C:\Program Files\ffmpeg\bin\ffmpeg.exe"),
    ):
        yield candidate
    yield from _winget_ffmpeg_candidates()


def find_ffmpeg() -> str | None:
    """Return path to ffmpeg binary, or None if not found."""
    for candidate in _ffmpeg_candidates():
        if candidate.is_file():
            return str(candidate.resolve())
    return None


def check_ffmpeg() -> str:
    """Return path to ffmpeg binary or raise if missing."""
    path = find_ffmpeg()
    if path is None:
        raise FFmpegNotFoundError(
            "FFmpeg not found. Install with: winget install Gyan.FFmpeg\n"
            "Then restart the terminal, or set FFMPEG_PATH to the full path of ffmpeg.exe."
        )
    return path


def extract_audio(video_path: Path, output_wav: Path) -> Path:
    """
    Extract mono 16 kHz PCM WAV from video using FFmpeg (streams from disk).

    Returns the path to the written WAV file.
    """
    ffmpeg = check_ffmpeg()
    output_wav.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(video_path),
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        "16000",
        "-ac",
        "1",
        str(output_wav),
    ]

    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )

    if result.returncode != 0:
        stderr = (result.stderr or "").strip()
        raise FFmpegExtractError(
            f"FFmpeg failed (exit {result.returncode}) extracting audio from {video_path}.\n{stderr}"
        )

    if not output_wav.is_file():
        raise FFmpegExtractError(f"FFmpeg did not produce output file: {output_wav}")

    return output_wav
