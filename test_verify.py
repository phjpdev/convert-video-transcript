"""Lightweight checks that do not require FFmpeg or the Whisper model."""

from __future__ import annotations

import tempfile
from pathlib import Path

from constants import VIDEO_EXTENSIONS
from transcriber import _format_timestamp, _write_srt_line, resolve_device
from transcribe import find_video_in_root, project_root, resolve_video_path


class FakeSegment:
    def __init__(self, start: float, end: float, text: str):
        self.start = start
        self.end = end
        self.text = text


def test_resolve_device():
    dev, ct = resolve_device("cpu")
    assert dev == "cpu" and ct == "int8"
    dev, ct = resolve_device("cuda")
    assert dev == "cuda" and ct == "float16"
    dev, ct = resolve_device("auto")
    assert dev in ("cpu", "cuda")
    print("resolve_device: ok")


def test_srt_format():
    seg = FakeSegment(65.5, 70.25, "Hello world")
    line = _write_srt_line(1, seg)
    assert "00:01:05,500 --> 00:01:10,250" in line
    assert "Hello world" in line
    assert _format_timestamp(3661.5) == "01:01:01,500"
    print("srt_format: ok")


def test_find_video():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "a.mp4").write_bytes(b"x")
        assert find_video_in_root(root).name == "a.mp4"
        (root / "b.mkv").write_bytes(b"y")
        try:
            find_video_in_root(root)
            raise AssertionError("expected error for multiple videos")
        except FileNotFoundError as e:
            assert "Multiple" in str(e)
        (root / "a.mp4").unlink()
        (root / "b.mkv").unlink()
        try:
            find_video_in_root(root)
            raise AssertionError("expected error for no videos")
        except FileNotFoundError as e:
            assert "No video" in str(e)
    print("find_video: ok")


def test_resolve_path():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        vid = root / "clip.mp4"
        vid.write_bytes(b"fake")
        p = resolve_video_path("clip.mp4", root)
        assert p.name == "clip.mp4"
    print("resolve_path: ok")


def test_cached_audio_validation():
    from transcribe import cached_audio_matches_video, write_source_meta

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        video = root / "clip.mp4"
        wav = root / "work" / "clip.wav"
        wav.parent.mkdir(parents=True)
        video.write_bytes(b"video-v1")
        wav.write_bytes(b"audio")
        write_source_meta(video, wav)
        assert cached_audio_matches_video(video, wav)
        video.write_bytes(b"video-v2-replaced")
        assert not cached_audio_matches_video(video, wav)
    print("cached_audio_validation: ok")


def test_audio_extract():
    from audio_extract import check_ffmpeg, extract_audio

    check_ffmpeg()
    root = project_root()
    sample = root / "jfk.mp4"
    if not sample.is_file():
        print("audio_extract: skipped (jfk.mp4 not present)")
        return
    out = root / "work" / "_verify_test.wav"
    extract_audio(sample, out)
    assert out.is_file() and out.stat().st_size > 0
    out.unlink()
    print("audio_extract: ok")


def main():
    test_resolve_device()
    test_srt_format()
    test_find_video()
    test_resolve_path()
    test_cached_audio_validation()
    test_audio_extract()
    print("\nAll lightweight checks passed.")
    print(f"Supported extensions: {', '.join(sorted(VIDEO_EXTENSIONS))}")
    print(f"Project root: {project_root()}")


if __name__ == "__main__":
    main()
