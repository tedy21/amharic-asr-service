"""The transcription job that RQ workers run.

Every state change is a conditional UPDATE on (id, attempts, status). If the job was
deleted, or the maintenance task gave it to another worker, the update matches no row
and this worker stops. That makes duplicate RQ messages harmless.
"""

from __future__ import annotations

import logging
import tempfile
import uuid
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import redis
from sqlalchemy import update
from sqlalchemy.orm import sessionmaker

from app.audio import SAMPLE_RATE, AudioError, InvalidAudio, load_wav, to_wav_16k_mono
from app.chunking import plan_chunks
from app.config import Settings
from app.jobs import JobQueues, remove_audio
from app.models import Job, JobStatus, UsageEvent, make_session_factory, utcnow
from app.transcriber import Transcriber, get_transcriber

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
    job = _claim(ctx, job_id)
    if job is None:
        log.info("Job %s is not queued any more; skipping", job_id)
        return
    attempt = job.attempts
    try:
        segments, model = _transcribe(ctx, job, attempt)
        _finish(ctx, job, attempt, segments, model)
    except JobGone:
        log.info("Job %s was deleted or reassigned; stopping", job_id)
    except AudioError as exc:
        # Bad audio will not get better on a retry.
        _fail(ctx, job, attempt, str(exc))
    except Exception:
        log.exception("Job %s attempt %d failed", job_id, attempt)
        _retry_or_fail(ctx, job, attempt)


def _claim(ctx: WorkerContext, job_id: uuid.UUID) -> Job | None:
    now = utcnow()
    with ctx.sessions() as s:
        claimed = s.execute(
            update(Job)
            .where(Job.id == job_id, Job.status == JobStatus.QUEUED)
            .values(
                status=JobStatus.RUNNING,
                attempts=Job.attempts + 1,
                started_at=now,
                heartbeat_at=now,
                segments=[],
            )
            .returning(Job.id)
        ).first()
        s.commit()
        return s.get(Job, job_id) if claimed else None


def _update_if_mine(ctx: WorkerContext, job: Job, attempt: int, **values) -> bool:
    with ctx.sessions() as s:
        result = s.execute(
            update(Job)
            .where(Job.id == job.id, Job.attempts == attempt, Job.status == JobStatus.RUNNING)
            .values(**values)
        )
        s.commit()
        return result.rowcount == 1


def _transcribe(ctx: WorkerContext, job: Job, attempt: int) -> tuple[list[dict], str]:
    if not job.audio_path or not Path(job.audio_path).is_file():
        raise InvalidAudio("Audio file is missing")
    segments: list[dict] = []
    with tempfile.TemporaryDirectory(prefix="asr-job-") as tmp:
        wav = to_wav_16k_mono(job.audio_path, Path(tmp) / "audio.wav")
        samples = load_wav(wav)
        chunk_wav = Path(tmp) / "chunk.wav"
        for start, end in plan_chunks(samples, target_s=ctx.settings.chunk_seconds):
            _write_wav(chunk_wav, samples[start:end])
            result = ctx.transcriber.transcribe(chunk_wav)
            offset = start / SAMPLE_RATE
            segments += [
                {
                    "start": round(seg.start + offset, 2),
                    "end": round(seg.end + offset, 2),
                    "text": seg.text,
                }
                for seg in result.segments
                if seg.text.strip()
            ]
            # Partial result and heartbeat in one write.
            if not _update_if_mine(ctx, job, attempt, segments=segments, heartbeat_at=utcnow()):
                raise JobGone
    return segments, ctx.transcriber.name


def _write_wav(path: Path, samples: np.ndarray) -> None:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes((np.clip(samples, -1, 1) * 32767).astype(np.int16).tobytes())


def _finish(ctx: WorkerContext, job: Job, attempt: int, segments: list[dict], model: str) -> None:
    now = utcnow()
    with ctx.sessions() as s:
        result = s.execute(
            update(Job)
            .where(Job.id == job.id, Job.attempts == attempt, Job.status == JobStatus.RUNNING)
            .values(
                status=JobStatus.DONE,
                result_text=" ".join(seg["text"] for seg in segments),
                segments=segments,
                model=model,
                error=None,
                audio_path=None,
                finished_at=now,
                heartbeat_at=now,
            )
        )
        if result.rowcount != 1:
            s.rollback()
            raise JobGone
        s.add(UsageEvent(api_key_id=job.api_key_id, job_id=job.id, audio_seconds=job.audio_seconds))
        s.commit()
    remove_audio(job.audio_path)  # privacy: audio is deleted as soon as it is transcribed


def _fail(ctx: WorkerContext, job: Job, attempt: int, reason: str) -> None:
    now = utcnow()
    if _update_if_mine(
        ctx,
        job,
        attempt,
        status=JobStatus.FAILED,
        error=reason,
        audio_path=None,
        finished_at=now,
        heartbeat_at=now,
    ):
        remove_audio(job.audio_path)


def _retry_or_fail(ctx: WorkerContext, job: Job, attempt: int) -> None:
    retries_used = attempt - 1
    if retries_used >= ctx.settings.max_retries:
        _fail(ctx, job, attempt, f"Transcription failed after {attempt} attempts")
        return
    if _update_if_mine(
        ctx, job, attempt, status=JobStatus.QUEUED, error=f"Attempt {attempt} failed; retrying"
    ):
        job.attempts = attempt
        delay = RETRY_DELAYS_S[min(retries_used, len(RETRY_DELAYS_S) - 1)]
        try:
            ctx.queues.enqueue(job, delay_s=delay)
        except redis.RedisError:
            # The job is queued in the database; maintenance will re-send it.
            log.warning("Could not schedule retry for job %s", job.id)
