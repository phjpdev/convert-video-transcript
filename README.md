# Video Transcription CLI

Convert a video file in the project root to a plain-text transcript using local speech recognition (no cloud upload).

## Requirements

- **Python 3.10+**
- **FFmpeg** on your `PATH` ([download](https://ffmpeg.org/download.html) or `winget install Gyan.FFmpeg`)
- **~5–8 GB free disk** for large videos (source file + extracted audio + model cache)
- **NVIDIA GPU (optional)** — strongly recommended for 500MB–1GB videos; CPU works but can take many hours

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate   # macOS/Linux

pip install -r requirements.txt
pip uninstall hf-xet -y         # recommended on Windows (avoids download crashes)
ffmpeg -version                 # must succeed
```

On first run, the `large-v3` model (~3 GB) is downloaded once from Hugging Face.

## Usage

1. Place your video in the project root (e.g. `video.mp4`).
2. Run:

```bash
python transcribe.py
```

Or pass a path explicitly:

```bash
python transcribe.py video.mp4
python transcribe.py --model large-v3 --language en
python transcribe.py --srt
python transcribe.py --device cuda
python transcribe.py --keep-audio
```

## Output

- `output/<video_name>.txt` — full transcript (plain text)
- `output/<video_name>.srt` — optional subtitles (with `--srt`)

Extracted audio is written to `work/` during processing and removed afterward unless you pass `--keep-audio`.

## CLI options

| Flag | Default | Description |
|------|---------|-------------|
| `video` (positional) | auto-detect in root | Input video file |
| `--model` | `large-v3` | Whisper model size |
| `--language` | auto | e.g. `en` if you know the language |
| `--output-dir` | `output` | Where to write transcripts |
| `--device` | `auto` | `cuda`, `cpu`, or `auto` |
| `--srt` | off | Also write `.srt` subtitles |
| `--keep-audio` | off | Keep `work/*.wav` after run |

## Runtime expectations

| Hardware | ~1 GB / 2 hr video (rough) |
|----------|----------------------------|
| NVIDIA GPU + `large-v3` | Tens of minutes to ~1 hour |
| CPU only + `large-v3` | Many hours |

For faster CPU runs, try `--model medium` or `--model distil-large-v3` (lower accuracy).

## Troubleshooting

- **Process exits during "Loading model..."** — On Windows, uninstall the XET downloader then retry:
  ```powershell
  pip uninstall hf-xet -y
  python transcribe.py 1.mp4 --skip-extract
  ```
  (`--skip-extract` only reuses `work/1.wav` if it was extracted from the same video. If you replaced the video file, run without `--skip-extract` or delete `work/`.)
- **FFmpeg not found** — install FFmpeg and ensure `ffmpeg -version` works in the same terminal.
- **No video found** — place exactly one video in the project root, or pass the file path.
- **CUDA errors** — use `--device cpu` or install NVIDIA drivers + CUDA toolkit compatible with your PyTorch/CTranslate2 build.

Remove-Item work\1.wav, work\1.wav.source.json -ErrorAction SilentlyContinue
python .\transcribe.py 1.mp4 --model medium --keep-audio
