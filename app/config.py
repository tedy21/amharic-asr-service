"""Settings come from environment variables only (requirements, section 13: no secrets in code)."""

from __future__ import annotations

import os
from dataclasses import dataclass

from app.audio import MAX_BYTES


@dataclass(frozen=True)
class Settings:
    # SQLite until Phase 3 moves the same tables to PostgreSQL; only this URL changes.
    database_url: str = "sqlite:///data/app.db"
    redis_url: str = "redis://localhost:6379/0"
    transcriber: str = "mms-int8"
    rate_limit_per_min: int = 60
    sync_max_seconds: float = 30.0
    max_upload_bytes: int = MAX_BYTES

    @classmethod
    def from_env(cls) -> Settings:
        env = os.environ
        return cls(
            database_url=env.get("DATABASE_URL", cls.database_url),
            redis_url=env.get("REDIS_URL", cls.redis_url),
            transcriber=env.get("TRANSCRIBER", cls.transcriber),
            rate_limit_per_min=int(env.get("RATE_LIMIT_PER_MIN", cls.rate_limit_per_min)),
            sync_max_seconds=float(env.get("SYNC_MAX_SECONDS", cls.sync_max_seconds)),
            max_upload_bytes=int(env.get("MAX_UPLOAD_BYTES", cls.max_upload_bytes)),
        )
