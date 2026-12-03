# Amharic ASR Service

Amharic speech-to-text as a REST API, with a Telegram bot as its first client.
Learning project, built in phases. **Status: Phase 2 (REST API).**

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

Models: `fake`, `whisper[:size|hf-id|path]`, `mms[:hf-id]`, `mms-int8[:hf-id]`.

## Run the API

Needs Redis for rate limits (without it, requests are allowed and a warning is logged).

```bash
docker run -d --name asr-redis -p 127.0.0.1:6379:6379 redis:7-alpine
uv run python scripts/manage_keys.py create --name me     # prints the key once
uv run uvicorn app.main:app                               # loads MMS int8, about 20 s
```

```bash
curl -X POST localhost:8000/v1/transcribe -H "X-API-Key: amh_..." -F "file=@note.ogg"
```

```json
{"text": "ዛሬ ይህ ...", "segments": [{"start": 0.0, "end": 5.28, "text": "ዛሬ ይህ ..."}],
 "audio_seconds": 5.29, "model": "mms-int8:mms-1b-all:amh"}
```

`/v1/transcribe` takes audio of 30 s or less. Errors always have the shape
`{"error": {"code": "...", "message": "..."}}`. Interactive docs: http://localhost:8000/docs.

| Setting | Default |
| --- | --- |
| `TRANSCRIBER` | `mms-int8` (`fake` for development without a model) |
| `DATABASE_URL` | `sqlite:///data/app.db` |
| `REDIS_URL` | `redis://localhost:6379/0` |
| `RATE_LIMIT_PER_MIN` | `60` (default for new keys) |
| `SYNC_MAX_SECONDS` | `30` |
| `MAX_UPLOAD_BYTES` | `26214400` (25 MB) |

Manage keys with `scripts/manage_keys.py create | list | revoke <id>`.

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
| MMS-1B, `amh` adapter, fp32 | same | 38.7% | 10.4% | 23.7% | 6.6% | 1.51 |
| **MMS-1B, `amh` adapter, int8** | same | **37.7%** | **10.5%** | **23.0%** | **6.8%** | **0.46** |
| Whisper small fine-tuned on Common Voice ([chappM v2](https://huggingface.co/chappM/whisper-amharic-small-v2)), int8 | same | 64.3% | 22.6% | 58.7% | 20.3% | 0.91 |

Whisper small hears the sounds but writes them in Latin or Hebrew script, not Ge'ez, so it is
not usable as-is. WER above 100% means more inserted words than reference words.
MMS is accurate (CER 6.6% normalized) but too slow on CPU in fp32. With int8 dynamic
quantization it is 3.3x faster (RTF 0.46) with no meaningful accuracy change, and needs
about 1.4 GB of real (anonymous) memory once loaded. The fine-tuned Whisper writes Ge'ez and
is light (570 MB), but makes 3x more character errors than MMS.

**Chosen for v1: MMS-1B int8** (`TRANSCRIBER=mms-int8`). See [docs/decisions.md](docs/decisions.md).

## Development

```bash
uv run pytest --cov=app
uv run ruff check . && uv run ruff format --check .
```

Design choices are logged in [docs/decisions.md](docs/decisions.md).

## Data

Smoke clips come from [Google FLEURS](https://huggingface.co/datasets/google/fleurs) (CC-BY-4.0).
Audio is never committed.
