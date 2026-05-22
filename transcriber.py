"""Local speech-to-text using faster-whisper."""

from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from dataclasses import dataclass
from pathlib import Path
@dataclass
class TranscriptionResult:
    text_path: Path
    srt_path: Path | None
    language: str
    language_probability: float
    segment_count: int


def resolve_device(device: str) -> tuple[str, str]:
    """
    Map CLI device flag to (device, compute_type).

    device: 'auto', 'cuda', or 'cpu'
    """
    if device == "cpu":
        return "cpu", "int8"

    if device == "cuda":
        return "cuda", "float16"

    # auto
    try:
        import ctranslate2

        if ctranslate2.get_cuda_device_count() > 0:
            return "cuda", "float16"
    except Exception:
        pass
    return "cpu", "int8"


def warn_if_slow_config(model_size: str, device: str, audio_path: Path) -> None:
    """Warn when CPU + large model on long audio (common user setup)."""
    dev, _ = resolve_device(device)
    if dev != "cpu":
        return
    if model_size not in ("large-v3", "large-v2", "large"):
        return
    try:
        import wave

        with wave.open(str(audio_path), "rb") as w:
            duration_s = w.getnframes() / w.getframerate()
    except Exception:
        return
    if duration_s > 600:
        minutes = duration_s / 60
        print(
            f"\nNote: No GPU detected. Transcribing ~{minutes:.0f} min of audio with "
            f"'{model_size}' on CPU may take many hours.\n"
            "Consider: --model medium  (faster, still good quality)\n"
            "Or install CUDA drivers and use --device cuda\n"
        )


def load_model(model_size: str, device: str):
    from faster_whisper import WhisperModel

    dev, compute_type = resolve_device(device)
    print(f"Loading model '{model_size}' on {dev} ({compute_type})...")
    print("(First run downloads the model; this can take several minutes.)")
    try:
        return WhisperModel(model_size, device=dev, compute_type=compute_type)
    except Exception as e:
        raise RuntimeError(
            f"Failed to load Whisper model '{model_size}'. "
            "If the process crashed during download, run:\n"
            "  pip uninstall hf-xet -y\n"
            "  set HF_HUB_DISABLE_XET=1\n"
            "Then retry."
        ) from e


def _format_timestamp(seconds: float) -> str:
    """SRT timestamp: HH:MM:SS,mmm"""
    total_ms = int(round(seconds * 1000))
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def _write_srt_line(index: int, segment) -> str:
    start = _format_timestamp(segment.start)
    end = _format_timestamp(segment.end)
    text = segment.text.strip()
    return f"{index}\n{start} --> {end}\n{text}\n"


def transcribe_audio(
    model,
    audio_path: Path,
    output_dir: Path,
    stem: str,
    *,
    language: str | None = None,
    write_srt: bool = False,
) -> TranscriptionResult:
    """
    Transcribe audio and write output/<stem>.txt (and optional .srt).

    Consumes the full segment iterator so no tail content is dropped.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    text_path = output_dir / f"{stem}.txt"
    srt_path = output_dir / f"{stem}.srt" if write_srt else None

    print(f"Transcribing {audio_path}...")
    segments, info = model.transcribe(
        str(audio_path),
        beam_size=5,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 500},
        condition_on_previous_text=True,
        word_timestamps=False,
        language=language,
    )

    detected_lang = info.language or "unknown"
    lang_prob = info.language_probability or 0.0
    print(
        f"Detected language: {detected_lang} "
        f"(probability {lang_prob:.2f}), duration {info.duration:.1f}s"
    )

    lines: list[str] = []
    srt_blocks: list[str] = []
    count = 0

    for segment in segments:
        count += 1
        text = segment.text.strip()
        if text:
            lines.append(text)
        if write_srt and srt_path is not None:
            srt_blocks.append(_write_srt_line(count, segment))

        start_m = int(segment.start) // 60
        start_s = int(segment.start) % 60
        end_m = int(segment.end) // 60
        end_s = int(segment.end) % 60
        preview = text[:80] + ("..." if len(text) > 80 else "")
        print(f"  [{start_m:02d}:{start_s:02d} -> {end_m:02d}:{end_s:02d}] {preview}")

    full_text = "\n".join(lines)
    text_path.write_text(full_text, encoding="utf-8")
    print(f"Wrote transcript ({count} segments): {text_path}")

    if write_srt and srt_path is not None:
        srt_path.write_text("\n".join(srt_blocks), encoding="utf-8")
        print(f"Wrote subtitles: {srt_path}")

    return TranscriptionResult(
        text_path=text_path,
        srt_path=srt_path,
        language=detected_lang,
        language_probability=lang_prob,
        segment_count=count,
    )
