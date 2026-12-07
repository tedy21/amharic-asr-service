"""Every change to a job's status, in one place.

    queued -> running -> done | failed      (worker)
    running -> queued | failed              (retry, or maintenance rescuing a stuck job)
    done | failed -> expired                (maintenance, after the retention period)

The API creates jobs as queued (app/jobs.py); after that, only these functions write
``Job.status``. Each transition is a conditional UPDATE naming the attempt it belongs
to, so a deleted job or a worker that lost its job to another is detected by "no row
matched" instead of by locks. Functions return whether the change happened.

Audio files are deleted only after the database says the job no longer needs them.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import select, update
from sqlalchemy.orm import sessionmaker
from sqlalchemy.sql.elements import ColumnElement

from app.jobs import remove_audio
from app.models import Job, JobStatus, UsageEvent, utcnow


def can_retry(attempts: int, max_retries: int) -> bool:
    """The retry rule. ``attempts`` counts the first try; ``max_retries`` the extra ones."""
    return attempts - 1 < max_retries


def claim(sessions: sessionmaker, job_id: uuid.UUID) -> Job | None:
    """Take a queued job: it becomes running, as a new attempt. None if not queued."""
    now = utcnow()
    with sessions() as s:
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


def save_progress(sessions: sessionmaker, job: Job, segments: list[dict[str, Any]]) -> bool:
    """Partial text and heartbeat in one write. False: the job is no longer ours."""
    return _update_running(sessions, job, segments=segments, heartbeat_at=utcnow())


def finish(sessions: sessionmaker, job: Job, segments: list[dict[str, Any]], model: str) -> bool:
    """Done: store the result, record usage, then delete the audio (privacy)."""
    now = utcnow()
    with sessions() as s:
        result = s.execute(
            update(Job)
            .where(*_still_running(job))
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
            return False
        s.add(UsageEvent(api_key_id=job.api_key_id, job_id=job.id, audio_seconds=job.audio_seconds))
        s.commit()
    remove_audio(job.audio_path)
    return True


def fail(
    sessions: sessionmaker,
    job: Job,
    reason: str,
    *,
    stale_before: datetime | None = None,
    now: datetime | None = None,
) -> bool:
    """Failed for good: keep the reason, delete the audio.

    ``stale_before``: only if the heartbeat is older (maintenance, for stuck jobs).
    """
    now = now or utcnow()
    changed = _update_running(
        sessions,
        job,
        stale_before=stale_before,
        status=JobStatus.FAILED,
        error=reason,
        audio_path=None,
        finished_at=now,
        heartbeat_at=now,
    )
    if changed:
        remove_audio(job.audio_path)
    return changed


def requeue(
    sessions: sessionmaker, job: Job, reason: str, *, stale_before: datetime | None = None
) -> bool:
    """Back to queued for another attempt. The caller sends the queue message."""
    return _update_running(
        sessions, job, stale_before=stale_before, status=JobStatus.QUEUED, error=reason
    )


def expire_finished(sessions: sessionmaker, finished_before: datetime) -> int:
    """Clear the results of jobs finished before the cutoff. Returns how many."""
    old = (
        Job.status.in_((JobStatus.DONE, JobStatus.FAILED)),
        Job.finished_at < finished_before,
    )
    with sessions() as s:
        # Paths first: RETURNING would give the values after the update (None).
        # A job cannot newly match "finished before the cutoff" between the two statements.
        paths = s.scalars(select(Job.audio_path).where(*old)).all()
        expired = s.execute(
            update(Job)
            .where(*old)
            .values(status=JobStatus.EXPIRED, result_text=None, segments=[], audio_path=None)
        ).rowcount
        s.commit()
    for path in paths:
        remove_audio(path)
    return expired


def _still_running(job: Job, stale_before: datetime | None = None) -> list[ColumnElement[bool]]:
    """Same job, same attempt, still running (and still silent, if ``stale_before``)."""
    conditions = [Job.id == job.id, Job.attempts == job.attempts, Job.status == JobStatus.RUNNING]
    if stale_before is not None:
        conditions.append(Job.heartbeat_at < stale_before)
    return conditions


def _update_running(
    sessions: sessionmaker, job: Job, *, stale_before: datetime | None = None, **values: Any
) -> bool:
    with sessions() as s:
        result = s.execute(update(Job).where(*_still_running(job, stale_before)).values(**values))
        s.commit()
        return result.rowcount == 1
