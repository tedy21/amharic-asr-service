"""Database tables (requirements, section 9). Schema changes go through Alembic (migrations/).

Times are stored as naive UTC so SQLite (tests) and PostgreSQL behave the same.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from sqlalchemy import JSON, ForeignKey, Index, String, Text, create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker


def utcnow() -> datetime:
    return datetime.now(UTC).replace(tzinfo=None)


class Base(DeclarativeBase):
    pass


class ApiKey(Base):
    __tablename__ = "api_keys"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(100))
    # First characters of the plain key, so the owner can tell keys apart in a list.
    key_prefix: Mapped[str] = mapped_column(String(16))
    # SHA-256 of the full key. The plain key is shown once at creation and never stored.
    key_hash: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    rate_limit_per_min: Mapped[int]
    is_active: Mapped[bool] = mapped_column(default=True)
    created_at: Mapped[datetime] = mapped_column(default=utcnow)
    revoked_at: Mapped[datetime | None] = mapped_column(default=None)


class JobStatus(StrEnum):
    """Stored as its string value; compares equal to plain strings."""

    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    EXPIRED = "expired"  # finished longer ago than the retention period; result cleared


class Job(Base):
    __tablename__ = "jobs"
    __table_args__ = (Index("ix_jobs_status", "status"),)

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    api_key_id: Mapped[int] = mapped_column(ForeignKey("api_keys.id"), index=True)
    status: Mapped[str] = mapped_column(String(16), default=JobStatus.QUEUED)
    # Which RQ queue the job goes to: "sync" (someone is waiting) or "batch".
    queue: Mapped[str] = mapped_column(String(16))
    audio_path: Mapped[str | None] = mapped_column(String(500))
    audio_seconds: Mapped[float]
    result_text: Mapped[str | None] = mapped_column(Text)
    # Filled in chunk by chunk while running, so clients can show partial text.
    segments: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list)
    model: Mapped[str | None] = mapped_column(String(100))
    error: Mapped[str | None] = mapped_column(Text)
    attempts: Mapped[int] = mapped_column(default=0)
    created_at: Mapped[datetime] = mapped_column(default=utcnow)
    started_at: Mapped[datetime | None]
    # Updated after every chunk; a running job whose heartbeat stops is stuck.
    heartbeat_at: Mapped[datetime | None]
    finished_at: Mapped[datetime | None]


class UsageEvent(Base):
    """One row per completed job; feeds /v1/usage and future billing."""

    __tablename__ = "usage_events"

    id: Mapped[int] = mapped_column(primary_key=True)
    api_key_id: Mapped[int] = mapped_column(ForeignKey("api_keys.id"), index=True)
    # No foreign key: usage stays after the job is deleted.
    job_id: Mapped[uuid.UUID]
    audio_seconds: Mapped[float]
    created_at: Mapped[datetime] = mapped_column(default=utcnow)


def make_session_factory(database_url: str) -> sessionmaker:
    return sessionmaker(make_engine(database_url), expire_on_commit=False)


def make_engine(database_url: str) -> Engine:
    if database_url.startswith("sqlite:///"):
        db_file = database_url.removeprefix("sqlite:///")
        if db_file and db_file != ":memory:":
            Path(db_file).parent.mkdir(parents=True, exist_ok=True)
        # FastAPI runs sync code in a thread pool, so the connection crosses threads.
        return create_engine(database_url, connect_args={"check_same_thread": False})
    return create_engine(database_url, pool_pre_ping=True)
