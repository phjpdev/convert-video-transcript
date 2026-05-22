#!/usr/bin/env python3
"""CLI: convert a video file to a plain-text transcript."""

from __future__ import annotations

import os

# Must be set before huggingface_hub / hf_xet are loaded (Windows stability).
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import argparse
import json
import sys
from pathlib import Path

from audio_extract import FFmpegExtractError, FFmpegNotFoundError, check_ffmpeg, extract_audio
from constants import VIDEO_EXTENSIONS


def _source_meta_path(wav_path: Path) -> Path:
    return wav_path.with_suffix(wav_path.suffix + ".source.json")


def write_source_meta(video_path: Path, wav_path: Path) -> None:
    """Record which video file produced this WAV (for --skip-extract validation)."""
    st = video_path.stat()
    meta = {
        "video": str(video_path.resolve()),
        "video_size": st.st_size,
        "video_mtime": st.st_mtime,
    }
    _source_meta_path(wav_path).write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )


def cached_audio_matches_video(video_path: Path, wav_path: Path) -> bool:
    """True if work/*.wav was extracted from this exact video file."""
    if not wav_path.is_file():
        return False

    meta_path = _source_meta_path(wav_path)
    st = video_path.stat()
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return (
            meta.get("video") == str(video_path.resolve())
            and meta.get("video_size") == st.st_size
            and meta.get("video_mtime") == st.st_mtime
        )

    # Legacy WAV (no sidecar): assume stale if video changed after extract
    return video_path.stat().st_mtime <= wav_path.stat().st_mtime


def prepare_audio(
    video_path: Path,
    wav_path: Path,
    *,
    skip_extract: bool,
) -> None:
    """Extract audio or reuse cached WAV when it matches the current video."""
    wav_path.parent.mkdir(parents=True, exist_ok=True)

    if skip_extract and cached_audio_matches_video(video_path, wav_path):
        print(f"Using cached audio: {wav_path}")
        return

    if skip_extract and wav_path.is_file():
        print(
            "Cached audio does not match this video (file was replaced or updated).",
            file=sys.stderr,
        )
        print(
            f"Re-extracting from {video_path.name} ... "
            "(omit --skip-extract to always refresh audio)",
            file=sys.stderr,
        )

    print("Extracting audio...")
    extract_audio(video_path, wav_path)
    write_source_meta(video_path, wav_path)
    print(f"Audio extracted: {wav_path}")


def project_root() -> Path:
    return Path(__file__).resolve().parent


def find_video_in_root(root: Path) -> Path:
    """Return the single video file in project root, or raise."""
    candidates = sorted(
        p for p in root.iterdir()
        if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
    )
    if not candidates:
        raise FileNotFoundError(
            f"No video found in {root}. Place a video file here "
            f"({', '.join(sorted(VIDEO_EXTENSIONS))}) or pass a path."
        )
    if len(candidates) > 1:
        names = ", ".join(p.name for p in candidates)
        raise FileNotFoundError(
            f"Multiple videos in {root}: {names}. Pass the file path explicitly."
        )
    return candidates[0]


def resolve_video_path(arg: str | None, root: Path) -> Path:
    if arg:
        path = Path(arg)
        if not path.is_absolute():
            path = root / path
        if not path.is_file():
            raise FileNotFoundError(f"Video not found: {path}")
        if path.suffix.lower() not in VIDEO_EXTENSIONS:
            raise ValueError(
                f"Unsupported extension '{path.suffix}'. "
                f"Supported: {', '.join(sorted(VIDEO_EXTENSIONS))}"
            )
        return path.resolve()
    return find_video_in_root(root).resolve()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Transcribe a video file to plain text (local faster-whisper)."
    )
    parser.add_argument(
        "video",
        nargs="?",
        default=None,
        help="Video file path (default: single video in project root)",
    )
    parser.add_argument(
        "--model",
        default="large-v3",
        help="Whisper model size (default: large-v3)",
    )
    parser.add_argument(
        "--language",
        default=None,
        help="Language code (e.g. en). Default: auto-detect",
    )
    parser.add_argument(
        "--output-dir",
        default="output",
        help="Output directory for transcripts (default: output)",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cuda", "cpu"],
        default="auto",
        help="Compute device (default: auto)",
    )
    parser.add_argument(
        "--srt",
        action="store_true",
        help="Also write .srt subtitle file",
    )
    parser.add_argument(
        "--keep-audio",
        action="store_true",
        help="Keep extracted WAV in work/ after run",
    )
    parser.add_argument(
        "--skip-extract",
        action="store_true",
        help="Reuse work/<name>.wav only if it was extracted from this video",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    root = project_root()
    work_dir = root / "work"
    output_dir = root / args.output_dir

    try:
        check_ffmpeg()
        video_path = resolve_video_path(args.video, root)
    except (FFmpegNotFoundError, FileNotFoundError, ValueError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    stem = video_path.stem
    wav_path = work_dir / f"{stem}.wav"

    print(f"Input video: {video_path}")
    print(f"Size: {video_path.stat().st_size / (1024 * 1024):.1f} MB")

    try:
        if args.skip_extract and not wav_path.is_file():
            print(
                f"Error: --skip-extract set but audio not found: {wav_path}",
                file=sys.stderr,
            )
            return 1

        prepare_audio(video_path, wav_path, skip_extract=args.skip_extract)

        from transcriber import load_model, transcribe_audio, warn_if_slow_config

        warn_if_slow_config(args.model, args.device, wav_path)
        model = load_model(args.model, args.device)
        result = transcribe_audio(
            model,
            wav_path,
            output_dir,
            stem,
            language=args.language,
            write_srt=args.srt,
        )

        print("\nDone.")
        print(f"  Language: {result.language} ({result.language_probability:.2f})")
        print(f"  Segments: {result.segment_count}")
        print(f"  Transcript: {result.text_path}")
        if result.srt_path:
            print(f"  Subtitles: {result.srt_path}")

    except FFmpegExtractError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    except Exception as e:
        print(f"Transcription failed: {e}", file=sys.stderr)
        import traceback

        traceback.print_exc()
        return 1
    finally:
        if not args.keep_audio and wav_path.is_file():
            wav_path.unlink()
            meta = _source_meta_path(wav_path)
            if meta.is_file():
                meta.unlink()
            print(f"Removed temporary audio: {wav_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
