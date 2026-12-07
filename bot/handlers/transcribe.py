"""Voice note in, transcript out (requirements, section 10, steps 3 and 4).

The handler checks consent and size, posts a placeholder, downloads the audio, submits
it to the API and edits the placeholder as the text arrives. Polling a job takes
minutes, so it is registered with ``block=False``: other chats are served meanwhile.

Logs carry job IDs only: never transcript text, audio, or the Telegram user ID.
"""

from __future__ import annotations

import logging
import math

from telegram import Audio, Update, Voice
from telegram.constants import FileSizeLimit
from telegram.ext import ContextTypes

from bot import texts
from bot.api_client import ApiError, JobState, JobView
from bot.compat import to_seconds
from bot.config import BotSettings
from bot.deps import BotDeps, get_deps
from bot.handlers.consent import require_consent
from bot.job_watch import JobTimeout, watch_job
from bot.live_message import LiveMessage

log = logging.getLogger(__name__)

_STATUS_LINES = {JobState.QUEUED: texts.QUEUED, JobState.RUNNING: texts.RUNNING}


async def on_audio(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """A voice note or an audio file arrived."""
    if not await require_consent(update, context):
        return
    deps = get_deps(context)
    message = update.effective_message
    media = message.voice or message.audio

    if refusal := check_media(media, deps.settings):
        await message.reply_text(refusal)
        return
    # After the size checks: a note refused for its length does not use up the limit.
    if (wait := deps.limiter.try_acquire(update.effective_user.id)) is not None:
        await message.reply_text(limit_text(wait, deps.settings))
        return

    live = await LiveMessage.reply_to(message, texts.QUEUED, deps.throttle)
    try:
        final = await _transcribe(deps, update.effective_user.id, media, live)
    except ApiError as e:
        log.warning("API error: %s (HTTP %s)", e.code, e.status)
        final = error_text(e, deps.settings)
    except JobTimeout as e:
        log.warning("Job %s did not finish in %s s", e, deps.settings.job_wait_seconds)
        final = texts.TIMED_OUT
    except Exception:
        # The placeholder must not say "Transcribing…" forever.
        log.exception("Transcription failed")
        final = texts.FAILED
    await live.finish(final)


def check_media(media: Voice | Audio, settings: BotSettings) -> str | None:
    """Why this audio is refused before downloading it, or None if it may go ahead."""
    if to_seconds(media.duration) > settings.max_audio_seconds:
        return texts.TOO_LONG.format(minutes=settings.max_audio_seconds // 60)
    if media.file_size and media.file_size > FileSizeLimit.FILESIZE_DOWNLOAD:
        return texts.TOO_LARGE
    return None


def limit_text(wait_seconds: float, settings: BotSettings) -> str:
    minutes = max(1, math.ceil(wait_seconds / 60))
    return texts.RATE_LIMITED.format(limit=settings.user_limit_per_hour, minutes=minutes)


def error_text(error: ApiError, settings: BotSettings) -> str:
    """What to tell the user when the API refused or failed."""
    match error.code:
        case "file_too_large":
            return texts.TOO_LONG.format(minutes=settings.max_audio_seconds // 60)
        case "invalid_audio" | "unsupported_format":
            return texts.UNREADABLE
        case "rate_limited":
            return texts.BUSY
        case "job_not_found":
            return texts.FAILED  # Deleted or expired while we were waiting.
        case _:
            return texts.UNAVAILABLE


def final_text(job: JobView) -> str:
    if job.state is JobState.DONE:
        return job.text.strip() or texts.NO_SPEECH
    return texts.FAILED


async def _transcribe(deps: BotDeps, user_id: int, media: Voice | Audio, live: LiveMessage) -> str:
    """Submit the audio and follow the job, updating ``live``. Returns the final text."""
    audio = await (await media.get_file()).download_as_bytearray()
    job_id = await deps.api.submit(bytes(audio), _filename(media))
    # Remembered at once, so /deleteme can delete it even if the user leaves mid-way.
    if not await deps.store.add_job(user_id, job_id):
        # The user ran /deleteme during the upload: honour it for this job too.
        await deps.api.delete_job(job_id)
        log.info("Job %s deleted: its user was deleted during submission", job_id)
        return texts.STOPPED
    log.info("Submitted job %s (%.0f s of audio)", job_id, to_seconds(media.duration))

    async for job in watch_job(
        deps.api,
        job_id,
        poll_interval=deps.settings.poll_interval_seconds,
        timeout=deps.settings.job_wait_seconds,
    ):
        if job.finished:
            if job.state is not JobState.DONE:
                log.warning("Job %s ended as %s", job_id, job.state)
            return final_text(job)
        if job.text:
            await live.update(job.text)
        else:
            await live.update(_STATUS_LINES[job.state], partial=False)
    raise AssertionError("watch_job ends with a finished job or raises")  # pragma: no cover


def _filename(media: Voice | Audio) -> str:
    # The API detects the format from the content; the name is only a label.
    return getattr(media, "file_name", None) or "voice.ogg"
