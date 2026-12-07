"""Voice note → job → live message edits, with fake Telegram objects and a scripted API."""

import dataclasses
from datetime import timedelta
from unittest.mock import AsyncMock

import pytest
from telegram.error import BadRequest, RetryAfter
from telegram.ext import MessageHandler

from bot import texts
from bot.api_client import ApiError, AsrApiClient, JobState, JobView
from bot.app import build_application
from bot.deps import DEPS_KEY
from bot.handlers import transcribe
from bot.job_watch import JobTimeout
from bot.limits import UserRateLimiter
from bot.live_message import ELLIPSIS, MAX_CHARS, LiveMessage, progress_view, split_text
from bot.throttle import EditThrottle
from tests.bot_fakes import (
    AUDIO_BYTES,
    USER_ID,
    fake_context,
    sent_message,
    shown_texts,
    voice,
    voice_update,
)


def job(state: JobState, text: str = "") -> JobView:
    return JobView("job-1", state, text)


@pytest.fixture
async def consented(bot_deps):
    await bot_deps.store.accept_terms(USER_ID)
    return bot_deps


# --- The happy path ----------------------------------------------------------------------


async def test_voice_note_becomes_text_with_live_edits(consented, fake_api):
    fake_api.script = [
        job(JobState.QUEUED),
        job(JobState.RUNNING),
        job(JobState.RUNNING, "ሰላም"),
        job(JobState.DONE, "ሰላም ለዓለም"),
    ]
    update = voice_update()

    await transcribe.on_audio(update, fake_context(consented))

    update.effective_message.reply_text.assert_awaited_once_with(texts.QUEUED)
    assert fake_api.submitted == [(AUDIO_BYTES, "voice.ogg")]
    assert shown_texts(update.placeholder) == [
        texts.RUNNING,
        f"ሰላም {ELLIPSIS}",
        "ሰላም ለዓለም",
    ]
    assert await consented.store.job_ids(USER_ID) == ["job-1"]


async def test_audio_file_keeps_its_name(consented, fake_api):
    update = voice_update(voice(file_name="note.m4a"), kind="audio")
    await transcribe.on_audio(update, fake_context(consented))
    assert fake_api.submitted == [(AUDIO_BYTES, "note.m4a")]
    assert update.placeholder.text == "ሰላም"


async def test_silence_says_no_speech(consented, fake_api):
    fake_api.script = [job(JobState.DONE, "  ")]
    update = voice_update()
    await transcribe.on_audio(update, fake_context(consented))
    assert update.placeholder.text == texts.NO_SPEECH


# --- Refusals before any work -------------------------------------------------------------


async def test_no_consent_no_download(bot_deps, fake_api):
    media = voice()
    update = voice_update(media)

    await transcribe.on_audio(update, fake_context(bot_deps))

    media.get_file.assert_not_awaited()
    assert fake_api.submitted == []
    assert update.effective_message.reply_text.call_args.args == (texts.NEEDS_CONSENT,)


async def test_too_long_is_refused_before_downloading(consented, fake_api):
    media = voice(seconds=301)
    update = voice_update(media)

    await transcribe.on_audio(update, fake_context(consented))

    media.get_file.assert_not_awaited()
    update.effective_message.reply_text.assert_awaited_once_with(texts.TOO_LONG.format(minutes=5))


async def test_too_large_to_download_is_refused(consented):
    media = voice(size=25_000_000)
    update = voice_update(media)
    await transcribe.on_audio(update, fake_context(consented))
    media.get_file.assert_not_awaited()
    update.effective_message.reply_text.assert_awaited_once_with(texts.TOO_LARGE)


def test_duration_as_timedelta_is_understood(bot_settings):
    # python-telegram-bot is moving durations from int to timedelta.
    assert transcribe.check_media(voice(seconds=timedelta(minutes=6)), bot_settings)
    assert transcribe.check_media(voice(seconds=timedelta(minutes=4)), bot_settings) is None


async def test_per_user_limit(consented, fake_api):
    settings = dataclasses.replace(consented.settings, user_limit_per_hour=2)
    deps = dataclasses.replace(consented, settings=settings, limiter=UserRateLimiter(2))
    for _ in range(2):
        await transcribe.on_audio(voice_update(), fake_context(deps))

    media = voice()
    update = voice_update(media)
    await transcribe.on_audio(update, fake_context(deps))

    media.get_file.assert_not_awaited()
    assert len(fake_api.submitted) == 2
    update.effective_message.reply_text.assert_awaited_once_with(
        texts.RATE_LIMITED.format(limit=2, minutes=60)
    )


async def test_too_long_notes_do_not_use_up_the_limit(consented, fake_api):
    deps = dataclasses.replace(consented, limiter=UserRateLimiter(1))
    await transcribe.on_audio(voice_update(voice(seconds=999)), fake_context(deps))
    await transcribe.on_audio(voice_update(), fake_context(deps))
    assert len(fake_api.submitted) == 1


async def test_user_deleted_during_upload_gets_the_job_deleted(consented, fake_api):
    # /deleteme ran between the consent check and recording the job.
    await consented.store.delete_user(USER_ID)
    update = voice_update()

    await transcribe._transcribe(consented, USER_ID, voice(), _live(update))

    assert fake_api.deleted == ["job-1"]
    assert await consented.store.job_ids(USER_ID) == []


def _live(update) -> LiveMessage:
    return LiveMessage(update.placeholder, EditThrottle(0))


# --- Failures end with a clear message, never a stuck placeholder -------------------------


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        ("file_too_large", texts.TOO_LONG.format(minutes=5)),
        ("invalid_audio", texts.UNREADABLE),
        ("unsupported_format", texts.UNREADABLE),
        ("rate_limited", texts.BUSY),
        ("job_not_found", texts.FAILED),
        ("unauthorized", texts.UNAVAILABLE),
        ("unavailable", texts.UNAVAILABLE),
    ],
)
async def test_api_refusals_are_explained(consented, fake_api, code, expected):
    fake_api.submit_error = ApiError(code, "refused", status=400)
    update = voice_update()
    await transcribe.on_audio(update, fake_context(consented))
    assert update.placeholder.text == expected
    assert await consented.store.job_ids(USER_ID) == []


async def test_failed_job(consented, fake_api):
    fake_api.script = [job(JobState.RUNNING), job(JobState.FAILED)]
    update = voice_update()
    await transcribe.on_audio(update, fake_context(consented))
    assert update.placeholder.text == texts.FAILED


async def test_job_that_never_finishes(consented, monkeypatch):
    async def never(*args, **kwargs):
        raise JobTimeout("job-1")
        yield  # pragma: no cover

    monkeypatch.setattr(transcribe, "watch_job", never)
    update = voice_update()
    await transcribe.on_audio(update, fake_context(consented))
    assert update.placeholder.text == texts.TIMED_OUT


async def test_unexpected_error_still_finishes_the_message(consented):
    media = voice()
    media.get_file.side_effect = OSError("download broke")
    update = voice_update(media)
    await transcribe.on_audio(update, fake_context(consented))
    assert update.placeholder.text == texts.FAILED


async def test_logs_never_contain_the_transcript(consented, fake_api, caplog):
    fake_api.script = [job(JobState.RUNNING, "ሚስጥር"), job(JobState.DONE, "ሚስጥር ቃል")]
    caplog.set_level("DEBUG", logger="bot")
    await transcribe.on_audio(voice_update(), fake_context(consented))
    logged = "\n".join(r.getMessage() for r in caplog.records if r.name.startswith("bot"))
    assert "job-1" in logged
    assert "ሚስጥር" not in logged
    assert str(USER_ID) not in logged


# --- LiveMessage ---------------------------------------------------------------------------


def live(throttle: EditThrottle | None = None) -> tuple[LiveMessage, object]:
    message = sent_message(texts.QUEUED)
    return LiveMessage(message, throttle or EditThrottle(0)), message


async def test_same_text_is_not_edited_twice():
    message_live, message = live()
    await message_live.update("ሰላም")
    await message_live.update("ሰላም")
    await message_live.finish("ሰላም ለዓለም")
    await message_live.finish("ሰላም ለዓለም")
    assert shown_texts(message) == [f"ሰላም {ELLIPSIS}", "ሰላም ለዓለም"]


async def test_flooded_progress_edit_is_skipped_and_backs_off():
    throttle = EditThrottle(0)
    message_live, message = live(throttle)
    message.edit_text.side_effect = RetryAfter(3)

    await message_live.update("ሰላም")

    assert message.text == texts.QUEUED
    assert throttle._next_slot[message.chat_id] > 0


async def test_final_edit_waits_out_a_flood_limit(monkeypatch):
    sleep = AsyncMock()
    monkeypatch.setattr("bot.live_message.asyncio.sleep", sleep)
    message_live, message = live()
    message.edit_text.side_effect = [RetryAfter(2), None]

    await message_live.finish("ሰላም")

    sleep.assert_awaited_once_with(2.0)
    assert message.edit_text.await_count == 2


async def test_not_modified_is_harmless_but_other_bad_requests_raise():
    message_live, message = live()
    message.edit_text.side_effect = BadRequest("Message is not modified: same content")
    await message_live.finish("ሰላም")

    message.edit_text.side_effect = BadRequest("Message to edit not found")
    with pytest.raises(BadRequest):
        await message_live.finish("ሌላ")


async def test_long_transcript_is_split_over_messages():
    message_live, message = live()
    text = " ".join(["ቃል"] * 3000)  # About 9,000 characters.

    await message_live.finish(text)

    parts = [message.text] + [c.args[0] for c in message.reply_text.call_args_list]
    assert len(parts) == 3
    assert all(len(p) <= MAX_CHARS for p in parts)
    assert " ".join(parts) == text


def test_progress_view_shows_the_newest_text_when_too_long():
    view = progress_view("ሀ" * 5000 + "መጨረሻ")
    assert len(view) == MAX_CHARS
    assert view.startswith(ELLIPSIS)
    assert view.endswith(f"መጨረሻ {ELLIPSIS}")


def test_split_text_cuts_a_word_only_when_it_must():
    assert split_text("abc def", limit=5) == ["abc", "def"]
    assert split_text("abcdefgh", limit=5) == ["abcde", "fgh"]
    assert split_text("short") == ["short"]


# --- Wiring ----------------------------------------------------------------------------------


def test_voice_and_audio_route_to_the_handler_without_blocking(bot_settings):
    app = build_application(bot_settings)
    registered = [h for group in app.handlers.values() for h in group]
    (audio,) = [h for h in registered if isinstance(h, MessageHandler)]
    assert audio.callback is transcribe.on_audio
    assert audio.block is False


async def test_lifecycle_opens_and_closes_the_api_client(bot_settings):
    app = build_application(bot_settings)
    await app.post_init(app)
    api = app.bot_data[DEPS_KEY].api
    assert isinstance(api, AsrApiClient)
    await app.post_shutdown(app)
    assert api._http.is_closed
