# Amharic ASR Service

Amharic speech-to-text as a REST API, with a Telegram bot as its first client.
Learning project, built in phases. **Status: Phase 5 (package and deploy).**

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

## Run the service

### Full Docker stack

The worker image downloads MMS during its build and stores the Amharic int8 checkpoint
without the original fp32 weights. Prepare the database and bot credentials, then start the
stack:

```bash
cp .env.example .env
docker compose up -d postgres redis
DATABASE_URL=postgresql+psycopg://asr:asr@localhost:5433/asr uv run alembic upgrade head
DATABASE_URL=postgresql+psycopg://asr:asr@localhost:5433/asr \
  uv run python scripts/manage_keys.py create --name telegram-bot
# Put the printed key and your Telegram token in .env, then:
docker compose up --build -d
```

The API container runs Alembic migrations on startup. The bot uses the generated API key.

For a VPS, point your domain's DNS to the server, allow inbound TCP ports 80 and 443,
set `DOMAIN` in `.env`, then enable Caddy:

```bash
docker compose --profile production up --build -d
```

Caddy obtains and renews the TLS certificate and proxies HTTPS traffic to the API.

Run a backup once to check the destination, then schedule it in the VPS user's crontab.
It saves PostgreSQL, the bot's SQLite database and queued audio, and prunes backups older
than 30 days by default:

```bash
BACKUP_DIR=/var/backups/amharic-asr ./scripts/backup.sh
```

Example nightly cron entry (adjust the project path):

```cron
0 2 * * * cd /opt/amharic-asr-service && BACKUP_DIR=/var/backups/amharic-asr ./scripts/backup.sh >> /var/log/amharic-asr-backup.log 2>&1
```

### Run processes from your host

For local development, start only Redis and PostgreSQL in Compose; the API, worker and bot
commands below run in your host Python environment.

```bash
docker compose up -d postgres redis
export DATABASE_URL=postgresql+psycopg://asr:asr@localhost:5433/asr   # required, no default
uv run alembic upgrade head                           # create or update the tables
uv run python scripts/manage_keys.py create --name me # prints the key once

uv run uvicorn app.main:app                           # API on :8000 (no model; starts instantly)
uv run python -m worker.main                          # a worker; loads MMS, about 30 s
uv run python -m worker.maintenance                   # reaps stuck jobs, deletes old data
```

Run more workers for more capacity. Each worker uses `WORKER_THREADS` CPU threads (default 3,
right for 2 workers on 8 cores: cores / workers - 1) at lower priority (`WORKER_NICE`, default
10), so busy workers never starve the API (see [docs/decisions.md](docs/decisions.md)).

### Short audio (30 s or less): wait for the text

```bash
curl -X POST localhost:8000/v1/transcribe -H "X-API-Key: amh_..." -F "file=@note.ogg"
```

```json
{"text": "ዛሬ ይህ ...", "segments": [{"start": 0.0, "end": 5.28, "text": "ዛሬ ይህ ..."}],
 "audio_seconds": 5.29, "model": "mms-int8:mms-1b-all:amh"}
```

If the workers are too busy to finish within 60 s, it returns `202` with a `job_id` to poll.

### Long audio (up to 5 minutes): submit a job, then poll

```bash
curl -X POST localhost:8000/v1/jobs -H "X-API-Key: amh_..." -F "file=@talk.ogg"
# {"job_id": "eeb68855-...", "status": "queued"}

curl localhost:8000/v1/jobs/eeb68855-... -H "X-API-Key: amh_..."
# status: queued -> running (with "partial" text so far) -> done (with "result") or failed
```

`DELETE /v1/jobs/{id}` deletes a job and its audio. `GET /v1/usage` returns completed jobs
and audio seconds for your key. Audio is deleted as soon as it is transcribed; results are
cleared after 24 hours (status `expired`).

Errors always have the shape `{"error": {"code": "...", "message": "..."}}`.
Interactive docs: http://localhost:8000/docs.

| Setting | Default |
| --- | --- |
| `DATABASE_URL` | required: the API, workers, maintenance and scripts refuse to start without it |
| `REDIS_URL` | `redis://localhost:6379/0` |
| `TRANSCRIBER` | `mms-int8` (`fake` for development without a model) |
| `AUDIO_DIR` | `data/audio` |
| `RATE_LIMIT_PER_MIN` | `60`: default for new keys; counts submissions, not status polls |
| `SYNC_MAX_SECONDS` / `SYNC_WAIT_SECONDS` | `30` / `60` |
| `MAX_RETRIES` | `3` (then the job fails with a reason) |
| `WORKER_THREADS` / `WORKER_NICE` | `3` / `10` |
| `STUCK_AFTER_SECONDS` | `300`: a running job with no progress for this long is retried |
| `RETENTION_HOURS` | `24` |

Every field of [app/config.py](app/config.py) can be set by its upper-case name.

### Load test

```bash
uv run python scripts/load_test.py --key amh_... --n 10 data/smoke/audio/*.wav
```

## Telegram bot

A client of the API like any other: it needs an API key, not the database.

```bash
uv run python scripts/manage_keys.py create --name telegram-bot --rate-limit 600
TELEGRAM_TOKEN=123:ABC... API_KEY=amh_... uv run python -m bot.main
```

`/start` shows the Terms of Use and Privacy Policy. No audio is processed until the user
taps "I accept". The bot keeps its own SQLite file (`BOT_DB_PATH`, default
`data/bot.sqlite3`) with only Telegram user IDs, consent times and job IDs.

Send a voice note (or an audio file) of up to 5 minutes. The bot replies with a
placeholder, submits the audio to `POST /v1/jobs`, and edits that message as text
arrives, at most once per second per chat. Long transcripts continue in further messages.

`/help` lists the limits. `/deleteme` asks for confirmation, deletes the user's jobs
through the API, then their rows in the bot's store. If the API is down part-way, what is
left is kept and `/deleteme` can be sent again.

| Setting | Default |
| --- | --- |
| `TELEGRAM_TOKEN` / `API_KEY` | required |
| `API_URL` | `http://localhost:8000`; must be https unless localhost or an internal name like `http://api:8000` |
| `BOT_DB_PATH` | `data/bot.sqlite3` |
| `USER_LIMIT_PER_HOUR` | `10` voice notes per Telegram user |
| `MAX_AUDIO_SECONDS` | `300`, refused before downloading |
| `POLL_INTERVAL_SECONDS` | `1.0` between job polls |
| `JOB_WAIT_SECONDS` | `900` before telling the user to try later |
| `EDIT_INTERVAL_SECONDS` | `1.0` between edits in one chat |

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
uv run pytest --cov=app --cov=worker --cov=bot
uv run ruff check . && uv run ruff format --check .

# Same tests on PostgreSQL (needs `docker compose up -d`; the test database is emptied first)
docker compose exec postgres createdb -U asr asr_test   # once
TEST_DATABASE_URL=postgresql+psycopg://asr:asr@localhost:5433/asr_test uv run pytest
```

Design choices are logged in [docs/decisions.md](docs/decisions.md).

## Data

Smoke clips come from [Google FLEURS](https://huggingface.co/datasets/google/fleurs) (CC-BY-4.0).
Audio is never committed.
