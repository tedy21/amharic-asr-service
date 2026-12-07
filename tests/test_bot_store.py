"""The bot's SQLite store: privacy shape, consent, jobs, deletion, schema versioning."""

import sqlite3
from datetime import UTC, datetime, timedelta, timezone

import pytest

from bot.store import SCHEMA_VERSION, BotStore
from tests.bot_fakes import OTHER_USER_ID as OTHER
from tests.bot_fakes import USER_ID as USER

NOW = datetime(2026, 12, 7, 12, 0, tzinfo=UTC)


def table_columns(path, table: str) -> set[str]:
    with sqlite3.connect(path) as conn:
        return {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}


async def test_store_keeps_only_ids_and_times(tmp_path):
    # Privacy rule: no names, usernames or phone numbers, and no transcript text.
    path = tmp_path / "bot.sqlite3"
    await (await BotStore.open(path)).close()
    assert table_columns(path, "bot_users") == {
        "telegram_user_id",
        "consent_accepted_at",
        "created_at",
    }
    assert table_columns(path, "bot_jobs") == {"job_id", "telegram_user_id", "created_at"}


async def test_consent_is_recorded_once(bot_store):
    assert not await bot_store.has_consented(USER)
    assert await bot_store.accept_terms(USER, now=NOW) is True
    assert await bot_store.has_consented(USER)
    assert not await bot_store.has_consented(OTHER)
    # Accepting again changes nothing: the first consent time is the one that counts.
    assert await bot_store.accept_terms(USER, now=NOW + timedelta(hours=1)) is False


async def test_data_survives_reopen(tmp_path):
    path = tmp_path / "bot.sqlite3"
    store = await BotStore.open(path)
    await store.accept_terms(USER)
    await store.add_job(USER, "job-1")
    await store.close()

    store = await BotStore.open(path)
    assert await store.has_consented(USER)
    assert await store.job_ids(USER) == ["job-1"]
    await store.close()


async def test_jobs_need_a_known_user(bot_store):
    # A user who ran /deleteme while their note was being submitted: nothing is recorded.
    assert await bot_store.add_job(USER, "job-1") is False
    assert await bot_store.job_ids(USER) == []


async def test_jobs_are_listed_oldest_first_per_user(bot_store):
    await bot_store.accept_terms(USER)
    await bot_store.accept_terms(OTHER)
    # Stored as UTC text, so a +03:00 (Addis Ababa) time still sorts correctly.
    addis = timezone(timedelta(hours=3))
    assert await bot_store.add_job(USER, "b", now=NOW) is True
    await bot_store.add_job(USER, "a", now=NOW.astimezone(addis) - timedelta(minutes=5))
    await bot_store.add_job(OTHER, "c", now=NOW)
    assert await bot_store.job_ids(USER) == ["a", "b"]


async def test_has_data_follows_the_user_row(bot_store):
    assert not await bot_store.has_data(USER)
    await bot_store.accept_terms(USER)
    assert await bot_store.has_data(USER)
    await bot_store.delete_user(USER)
    assert not await bot_store.has_data(USER)


async def test_forget_job_removes_one_row(bot_store):
    await bot_store.accept_terms(USER)
    await bot_store.add_job(USER, "a")
    await bot_store.add_job(USER, "b")
    await bot_store.forget_job("a")
    assert await bot_store.job_ids(USER) == ["b"]


async def test_delete_user_removes_only_their_rows(bot_store):
    await bot_store.accept_terms(USER)
    await bot_store.accept_terms(OTHER)
    await bot_store.add_job(USER, "a")
    await bot_store.add_job(OTHER, "b")

    await bot_store.delete_user(USER)

    assert not await bot_store.has_consented(USER)
    assert await bot_store.job_ids(USER) == []
    assert await bot_store.has_consented(OTHER)
    assert await bot_store.job_ids(OTHER) == ["b"]


async def test_schema_version_is_recorded(tmp_path):
    path = tmp_path / "bot.sqlite3"
    await (await BotStore.open(path)).close()
    with sqlite3.connect(path) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION


async def test_refuses_a_store_from_newer_code(tmp_path):
    path = tmp_path / "bot.sqlite3"
    with sqlite3.connect(path) as conn:
        conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION + 1}")
    with pytest.raises(RuntimeError, match="newer than this code"):
        await BotStore.open(path)
