# Amharic ASR Service

Amharic speech-to-text as a REST API, with a Telegram bot as its first client.
Learning project, built in phases. **Status: Phase 1 (core function).**

## Setup

Needs Python 3.11+, [uv](https://docs.astral.sh/uv/) and ffmpeg.

```bash
uv sync                    # core + dev tools
uv sync --extra whisper    # + faster-whisper
uv sync --extra mms        # + transformers and CPU-only torch (large)
```

## Transcribe a file

```bash
uv run python -m app.cli note.ogg --model whisper:small
```

Models: `fake`, `whisper[:size|hf-id|path]`, `mms[:hf-id]`.

## Evaluate models

```bash
uv run python scripts/fetch_fleurs.py --split dev --n 20 --out data/smoke
uv run python eval/evaluate.py --manifest data/smoke/manifest.tsv --models whisper:small mms
```

Writes a summary table to `results/<timestamp>.md` and per-clip transcripts to `results/*.csv`
(gitignored). WER/CER are reported raw and after Amharic normalization (see
[app/normalize.py](app/normalize.py)). RTF = processing time / audio length; under 1.0 is
faster than real time.

## Results

| Model | Data | WER raw | CER raw | WER norm | CER norm | RTF (CPU) |
| --- | --- | --- | --- | --- | --- | --- |
| Whisper small, int8 | FLEURS am_et dev, 20 clips (214 s) | 116.7% | 122.7% | 133.0% | 122.7% | 1.56 |
| MMS-1B, `amh` adapter | same | _pending_ | | | | |
| Amharic fine-tuned Whisper | same | _pending_ | | | | |

Whisper small hears the sounds but writes them in Latin or Hebrew script, not Ge'ez, so it is
not usable as-is. WER above 100% means more inserted words than reference words.

## Development

```bash
uv run pytest --cov=app
uv run ruff check . && uv run ruff format --check .
```

Design choices are logged in [docs/decisions.md](docs/decisions.md).

## Data

Smoke clips come from [Google FLEURS](https://huggingface.co/datasets/google/fleurs) (CC-BY-4.0).
Audio is never committed.
