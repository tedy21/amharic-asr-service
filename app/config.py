"""Settings come from environment variables only (requirements, section 13: no secrets in code)."""

from __future__ import annotations

import os
from dataclasses import dataclass, fields
from pathlib import Path

from app.audio import MAX_BYTES
from app.chunking import DEFAULT_CHUNK_SECONDS

# Local development only: the database in docker-compose.yml. Never used as a default:
# a deployment that forgot DATABASE_URL must fail at startup, not reach for weak credentials.
DEV_DATABASE_URL = "postgresql+psycopg://asr:asr@localhost:5433/asr"


@dataclass(frozen=True)
class Settings:
    database_url: str = ""  # Required: see check().
    redis_url: str = "redis://localhost:6379/0"
    transcriber: str = "mms-int8"
    audio_dir: Path = Path("data/audio")
    rate_limit_per_min: int = 60
    max_upload_bytes: int = MAX_BYTES
    # POST /v1/transcribe: longest audio accepted, and how long it waits for the worker.
    sync_max_seconds: float = 30.0
    sync_wait_seconds: float = 60.0
    # Worker
    chunk_seconds: float = DEFAULT_CHUNK_SECONDS
    # CPU threads per worker. PyTorch uses every core by default, so two workers fight
    # each other and the API. Rule of thumb: cores / workers - 1 (3 for 2 workers on 8).
    worker_threads: int = 3
    # Lower CPU priority for workers, so the API answers quickly even when they are busy.
    worker_nice: int = 10
    max_retries: int = 3
    job_timeout_seconds: int = 600
    # Maintenance
    stuck_after_seconds: int = 300
    retention_hours: float = 24.0

    @classmethod
    def from_env(cls) -> Settings:
        """Every field can be set by its upper-case name, e.g. MAX_RETRIES=5."""
        values = {}
        for f in fields(cls):
            raw = os.environ.get(f.name.upper())
            if raw is not None:
                values[f.name] = parse_env_value(type(f.default), f.name, raw)
        return cls(**values)

    def check(self) -> None:
        """Refuse to start without the settings that have no safe default."""
        if not self.database_url:
            raise SystemExit(
                "Set DATABASE_URL. For local development with docker-compose.yml:\n"
                f"  export DATABASE_URL={DEV_DATABASE_URL}"
            )


_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}


def parse_env_value(kind: type, name: str, raw: str) -> object:
    """Convert an environment string to the field's type. bool("false") would be True,
    so booleans are parsed explicitly, and anything unclear is an error, not a guess."""
    if kind is bool:
        if raw.strip().lower() in _TRUE:
            return True
        if raw.strip().lower() in _FALSE:
            return False
        raise SystemExit(f"{name.upper()} must be true or false, got {raw!r}")
    try:
        return kind(raw)
    except ValueError:
        raise SystemExit(f"{name.upper()} must be a {kind.__name__}, got {raw!r}") from None
