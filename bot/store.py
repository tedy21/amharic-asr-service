"""The bot's own SQLite store (requirements, sections 9 and 10).

It holds only the Telegram user ID, the consent time and job IDs: no names, usernames
or phone numbers, and never transcript text. The bot never touches the API's database;
jobs are deleted through the API, and this store only remembers which ones to delete.

Async (aiosqlite) because the bot serves every chat from one event loop: a blocking
query would stall all of them. The schema is versioned with PRAGMA user_version; to
change it, append a migration to MIGRATIONS (never edit one that has shipped).
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import aiosqlite

MIGRATIONS: tuple[str, ...] = (
    # 1: users who opened the bot, and the jobs they submitted.
    """
    CREATE TABLE bot_users (
        telegram_user_id    INTEGER PRIMARY KEY,
        consent_accepted_at TEXT,
        created_at          TEXT NOT NULL
    );
    CREATE TABLE bot_jobs (
        job_id           TEXT PRIMARY KEY,
        telegram_user_id INTEGER NOT NULL
            REFERENCES bot_users (telegram_user_id) ON DELETE CASCADE,
        created_at       TEXT NOT NULL
    );
    CREATE INDEX bot_jobs_user_time ON bot_jobs (telegram_user_id, created_at);
    """,
)

SCHEMA_VERSION = len(MIGRATIONS)


def utcnow() -> datetime:
    return datetime.now(UTC)


def _stamp(moment: datetime | None) -> str:
    # ISO 8601 in UTC: sorts and compares correctly as text.
    return (moment or utcnow()).astimezone(UTC).isoformat()


class BotStore:
    """Repository for the bot's data. Create with ``await BotStore.open(path)``."""

    def __init__(self, conn: aiosqlite.Connection) -> None:
        self._conn = conn

    @classmethod
    async def open(cls, path: Path | str) -> BotStore:
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        # Autocommit: every statement below is a single atomic write.
        conn = await aiosqlite.connect(str(path), isolation_level=None)
        try:
            await conn.execute("PRAGMA foreign_keys = ON")
            await conn.execute("PRAGMA journal_mode = WAL")
            await _migrate(conn)
        except BaseException:
            await conn.close()
            raise
        return cls(conn)

    async def close(self) -> None:
        await self._conn.close()

    # --- Consent ---------------------------------------------------------------------

    async def has_consented(self, user_id: int) -> bool:
        row = await self._fetchone(
            "SELECT consent_accepted_at FROM bot_users WHERE telegram_user_id = ?", user_id
        )
        return bool(row and row[0])

    async def has_data(self, user_id: int) -> bool:
        """Anything stored about this user (their row; jobs cannot exist without it)."""
        row = await self._fetchone("SELECT 1 FROM bot_users WHERE telegram_user_id = ?", user_id)
        return row is not None

    async def accept_terms(self, user_id: int, now: datetime | None = None) -> bool:
        """Record consent. Returns False if already accepted; the first time is kept."""
        stamp = _stamp(now)
        cursor = await self._conn.execute(
            """
            INSERT INTO bot_users (telegram_user_id, consent_accepted_at, created_at)
            VALUES (?, ?, ?)
            ON CONFLICT (telegram_user_id) DO UPDATE
                SET consent_accepted_at = excluded.consent_accepted_at
                WHERE bot_users.consent_accepted_at IS NULL
            """,
            (user_id, stamp, stamp),
        )
        return cursor.rowcount == 1

    # --- Jobs ------------------------------------------------------------------------

    async def add_job(self, user_id: int, job_id: str, now: datetime | None = None) -> bool:
        """Remember a submitted job. Returns False if the user is gone (deleted meanwhile)."""
        cursor = await self._conn.execute(
            """
            INSERT INTO bot_jobs (job_id, telegram_user_id, created_at)
            SELECT ?, ?, ? WHERE EXISTS (SELECT 1 FROM bot_users WHERE telegram_user_id = ?)
            """,
            (job_id, user_id, _stamp(now), user_id),
        )
        return cursor.rowcount == 1

    async def job_ids(self, user_id: int) -> list[str]:
        async with self._conn.execute(
            "SELECT job_id FROM bot_jobs WHERE telegram_user_id = ? ORDER BY created_at",
            (user_id,),
        ) as cursor:
            return [row[0] async for row in cursor]

    # --- Deletion --------------------------------------------------------------------

    async def forget_job(self, job_id: str) -> None:
        """Drop one job row once the API has deleted the job (so a retry skips it)."""
        await self._conn.execute("DELETE FROM bot_jobs WHERE job_id = ?", (job_id,))

    async def delete_user(self, user_id: int) -> None:
        """Remove the user and, by cascade, their job rows. Delete the jobs via the API first."""
        await self._conn.execute("DELETE FROM bot_users WHERE telegram_user_id = ?", (user_id,))

    # --- Helpers ---------------------------------------------------------------------

    async def _fetchone(self, sql: str, *params: object) -> tuple | None:
        async with self._conn.execute(sql, params) as cursor:
            return await cursor.fetchone()


async def _migrate(conn: aiosqlite.Connection) -> None:
    async with conn.execute("PRAGMA user_version") as cursor:
        (version,) = await cursor.fetchone()
    if version > SCHEMA_VERSION:
        raise RuntimeError(
            f"Bot store is at schema version {version}, newer than this code ({SCHEMA_VERSION})"
        )
    for number, sql in enumerate(MIGRATIONS[version:], start=version + 1):
        # One transaction per migration: the schema and its version change together.
        await conn.executescript(f"BEGIN; {sql}; PRAGMA user_version = {number}; COMMIT;")
