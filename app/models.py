"""Database tables (requirements, section 9). Phase 2 needs only api_keys."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import String, create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker


def utcnow() -> datetime:
    return datetime.now(UTC)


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


def make_session_factory(database_url: str) -> sessionmaker:
    """Create the engine and the tables. Alembic migrations replace create_all in Phase 3."""
    engine = _make_engine(database_url)
    Base.metadata.create_all(engine)
    return sessionmaker(engine, expire_on_commit=False)


def _make_engine(database_url: str) -> Engine:
    if database_url.startswith("sqlite:///"):
        db_file = database_url.removeprefix("sqlite:///")
        if db_file and db_file != ":memory:":
            Path(db_file).parent.mkdir(parents=True, exist_ok=True)
        # FastAPI runs sync dependencies in a thread pool, so the connection crosses threads.
        return create_engine(database_url, connect_args={"check_same_thread": False})
    return create_engine(database_url)
