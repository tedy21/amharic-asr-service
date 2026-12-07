import os
import shutil
import subprocess
import uuid
from pathlib import Path

import fakeredis
import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text

from app.auth import create_key
from app.config import Settings
from app.jobs import BATCH_QUEUE, JobQueues, audio_file_for
from app.main import create_app
from app.models import Base, Job, JobStatus, make_engine, make_session_factory
from app.transcriber import FakeTranscriber
from bot.api_client import API_KEY_HEADER, AsrApiClient
from bot.config import BotSettings
from bot.deps import BotDeps
from bot.limits import UserRateLimiter
from bot.store import BotStore
from bot.throttle import EditThrottle
from tests.bot_fakes import FakeApi
from worker import tasks


def make_tone(path: Path, seconds: float, fmt: str | None = None) -> Path:
    """Generate a sine tone with ffmpeg, so tests need no audio files in the repo."""
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency=440:duration={seconds}:sample_rate=44100",
    ]
    if fmt:
        cmd += ["-f", fmt]
    subprocess.run([*cmd, str(path)], check=True)
    return path


@pytest.fixture
def tone(tmp_path):
    def _make(name: str = "tone.ogg", seconds: float = 2.0, fmt: str | None = None) -> Path:
        return make_tone(tmp_path / name, seconds, fmt)

    return _make


# --- Database, API and worker fixtures -------------------------------------------------


def reset_test_database(url: str) -> None:
    """Empty a PostgreSQL test database. Refuses anything not named like a test database."""
    if "test" not in url.rsplit("/", 1)[-1]:
        raise RuntimeError(f"TEST_DATABASE_URL must point at a test database, got {url!r}")
    engine = make_engine(url)
    with engine.begin() as conn:
        conn.execute(text("DROP SCHEMA public CASCADE; CREATE SCHEMA public"))
    engine.dispose()


@pytest.fixture
def db_url(tmp_path):
    """A fresh database with every table (test_migrations checks Alembic matches).

    SQLite by default. Set TEST_DATABASE_URL to run the same tests on PostgreSQL:
        TEST_DATABASE_URL=postgresql+psycopg://asr:asr@localhost:5433/asr_test uv run pytest
    """
    url = os.environ.get("TEST_DATABASE_URL") or f"sqlite:///{tmp_path}/test.db"
    if url.startswith("postgresql"):
        reset_test_database(url)
    engine = make_engine(url)
    Base.metadata.create_all(engine)
    engine.dispose()
    return url


@pytest.fixture
def sessions(db_url):
    return make_session_factory(db_url)


@pytest.fixture
def settings(db_url, tmp_path):
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()
    return Settings(database_url=db_url, audio_dir=audio_dir)


@pytest.fixture
def fake_redis():
    return fakeredis.FakeRedis()


@pytest.fixture
def worker_ctx(settings, sessions, fake_redis):
    """A worker context with a fake model. Set ctx.transcriber to change the model."""
    ctx = tasks.WorkerContext(
        settings=settings,
        sessions=sessions,
        queues=JobQueues(fake_redis, settings.job_timeout_seconds),
        transcriber=FakeTranscriber(),
    )
    tasks.configure(ctx)
    yield ctx
    tasks.configure(None)


@pytest.fixture
def make_client(settings, fake_redis, worker_ctx):
    """API client. By default jobs run inline as soon as they are queued (no worker needed);
    with queue_async=True they wait in fake Redis until a test runs them."""
    clients = []

    def _make(transcriber=None, queue_async: bool = False, **overrides) -> TestClient:
        s = Settings(**{**settings.__dict__, **overrides})
        worker_ctx.settings = s
        if transcriber is not None:
            worker_ctx.transcriber = transcriber
        app = create_app(s, redis_client=fake_redis, queue_async=queue_async)
        client = TestClient(app, raise_server_exceptions=False)
        client.__enter__()  # run the lifespan
        clients.append(client)
        return client

    yield _make
    for c in clients:
        c.__exit__(None, None, None)


@pytest.fixture
def api_key_id(sessions):
    with sessions() as s:
        return create_key(s, "test", 60)[0].id


@pytest.fixture
def make_job(sessions, settings, api_key_id, tone):
    """Insert a job with a real audio file, as the API would. Extra fields override defaults."""

    def _make(seconds: float = 2.0, **values) -> Job:
        job_id = uuid.uuid4()
        path = audio_file_for(settings.audio_dir, job_id)
        shutil.copy(tone(f"{job_id.hex}.ogg", seconds=seconds), path)
        job = Job(
            id=job_id,
            api_key_id=api_key_id,
            status=JobStatus.QUEUED,
            queue=BATCH_QUEUE,
            audio_path=str(path),
            audio_seconds=seconds,
            segments=[],
            attempts=0,
        )
        for name, value in values.items():
            setattr(job, name, value)
        with sessions() as s:
            s.add(job)
            s.commit()
        return job

    return _make


# --- Telegram bot fixtures -----------------------------------------------------------


@pytest.fixture
async def bot_store(tmp_path):
    store = await BotStore.open(tmp_path / "bot" / "bot.sqlite3")
    yield store
    await store.close()


@pytest.fixture
def bot_settings(tmp_path):
    return BotSettings(
        telegram_token="123:test",
        api_key="amh_test",
        bot_db_path=tmp_path / "bot.sqlite3",
        poll_interval_seconds=0,  # Scripted jobs advance on every poll; no need to wait.
    )


@pytest.fixture
def fake_api():
    return FakeApi()


@pytest.fixture
def bot_deps(bot_settings, bot_store, fake_api):
    return BotDeps(
        settings=bot_settings,
        store=bot_store,
        api=fake_api,
        throttle=EditThrottle(interval=0),
        limiter=UserRateLimiter(bot_settings.user_limit_per_hour),
    )


@pytest.fixture
async def asr_api(make_client, sessions):
    """The bot's real API client, talking to the real API app in-process with a valid key.
    Jobs run inline on the fake model, so they are done when submit returns."""
    app = make_client().app
    with sessions() as s:
        plain = create_key(s, "bot", 60)[1]
    client = AsrApiClient(
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://api",
            headers={API_KEY_HEADER: plain},
        )
    )
    yield client
    await client.close()
