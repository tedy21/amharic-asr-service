"""The transcription job that RQ workers run.

State changes go through app.job_lifecycle: each one is conditional on this attempt, so
if the job was deleted, or maintenance gave it to another worker, it matches no row and
this worker stops. That makes duplicate RQ messages harmless.
"""

from __future__ import annotations

import logging
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path

import redis
from sqlalchemy.orm import sessionmaker

from app import job_lifecycle as lifecycle
from app.audio import AudioError, InvalidAudio, to_wav_16k_mono
from app.chunking import transcribe_in_chunks
from app.config import Settings
from app.jobs import JobQueues
from app.models import Job, make_session_factory
from app.transcriber import Segment, Transcriber, TranscriptResult, get_transcriber

log = logging.getLogger(__name__)

RETRY_DELAYS_S = (10, 30, 60)


@dataclass
class WorkerContext:
    settings: Settings
    sessions: sessionmaker
    queues: JobQueues
    transcriber: Transcriber


_context: WorkerContext | None = None


def configure(context: WorkerContext) -> None:
    global _context
    _context = context


def build_context(settings: Settings) -> WorkerContext:
    """Load the model once per worker process; every job reuses it."""
    settings.check()
    return WorkerContext(
        settings=settings,
        sessions=make_session_factory(settings.database_url),
        queues=JobQueues(redis.Redis.from_url(settings.redis_url), settings.job_timeout_seconds),
        transcriber=get_transcriber(settings.transcriber),
    )


def run_job(job_id: str) -> None:
    """RQ entry point."""
    global _context
    if _context is None:
        _context = build_context(Settings.from_env())
    process_job(_context, uuid.UUID(job_id))


class JobGone(Exception):
    """The job was deleted or handed to another worker while we were on it."""


def process_job(ctx: WorkerContext, job_id: uuid.UUID) -> None:
    job = lifecycle.claim(ctx.sessions, job_id)
    if job is None:
        log.info("Job %s is not queued any more; skipping", job_id)
        return
    try:
        result = _transcribe(ctx, job)
        if not lifecycle.finish(ctx.sessions, job, _as_rows(result.segments), result.model):
            raise JobGone
    except JobGone:
        log.info("Job %s was deleted or reassigned; stopping", job_id)
    except AudioError as exc:
        # Bad audio will not get better on a retry.
        lifecycle.fail(ctx.sessions, job, str(exc))
    except Exception:
        log.exception("Job %s attempt %d failed", job_id, job.attempts)
        _retry_or_fail(ctx, job)


def _transcribe(ctx: WorkerContext, job: Job) -> TranscriptResult:
    if not job.audio_path or not Path(job.audio_path).is_file():
        raise InvalidAudio("Audio file is missing")

    def save_progress(segments: list[Segment]) -> None:
        # Partial text for clients, and the heartbeat maintenance watches.
        if not lifecycle.save_progress(ctx.sessions, job, _as_rows(segments)):
            raise JobGone

    with tempfile.TemporaryDirectory(prefix="asr-job-") as tmp:
        wav = to_wav_16k_mono(job.audio_path, Path(tmp) / "audio.wav")
        return transcribe_in_chunks(
            ctx.transcriber, wav, ctx.settings.chunk_seconds, on_chunk=save_progress
        )


def _as_rows(segments: list[Segment]) -> list[dict]:
    """Segments as stored in the jobs.segments JSON column."""
    return [{"start": seg.start, "end": seg.end, "text": seg.text} for seg in segments]


def _retry_or_fail(ctx: WorkerContext, job: Job) -> None:
    if not lifecycle.can_retry(job.attempts, ctx.settings.max_retries):
        lifecycle.fail(ctx.sessions, job, f"Transcription failed after {job.attempts} attempts")
        return
    if lifecycle.requeue(ctx.sessions, job, f"Attempt {job.attempts} failed; retrying"):
        retries_used = job.attempts - 1
        delay = RETRY_DELAYS_S[min(retries_used, len(RETRY_DELAYS_S) - 1)]
        try:
            ctx.queues.enqueue(job, delay_s=delay)
        except redis.RedisError:
            # The job is queued in the database; maintenance will re-send it.
            log.warning("Could not schedule retry for job %s", job.id)
