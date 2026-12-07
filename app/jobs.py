"""Jobs: create, look up, delete, and hand to the RQ workers. Status changes after
creation live in app.job_lifecycle.

The database is the source of truth for a job. Redis only carries "work on job X" messages,
so if Redis loses them, the maintenance task finds queued jobs with no message and re-sends.
"""

from __future__ import annotations

import logging
import shutil
import uuid
from datetime import timedelta
from pathlib import Path
from typing import BinaryIO

import redis
from rq import Queue
from rq.job import Job as RqJob
from rq.job import JobStatus as RqStatus
from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

from app.audio import MAX_SECONDS, AudioTooLarge, validate
from app.config import Settings
from app.models import Job, JobStatus, UsageEvent

log = logging.getLogger(__name__)

SYNC_QUEUE = "sync"  # someone is waiting on POST /v1/transcribe: workers take these first
BATCH_QUEUE = "batch"
QUEUE_NAMES = (SYNC_QUEUE, BATCH_QUEUE)
TASK = "worker.tasks.run_job"  # by name, so the API never imports the model code

ALIVE = {RqStatus.QUEUED, RqStatus.SCHEDULED, RqStatus.STARTED, RqStatus.DEFERRED}


class JobQueues:
    def __init__(self, client: redis.Redis, job_timeout: int, is_async: bool = True) -> None:
        self.client = client
        self.job_timeout = job_timeout
        self.queues = {
            name: Queue(name, connection=client, is_async=is_async) for name in QUEUE_NAMES
        }

    @staticmethod
    def message_id(job: Job) -> str:
        """One RQ message per attempt, so a retry never collides with the attempt before it."""
        return f"{job.id}_{job.attempts + 1}"

    def enqueue(self, job: Job, delay_s: float = 0) -> None:
        queue = self.queues[job.queue]
        kwargs = {
            "job_id": self.message_id(job),
            "job_timeout": self.job_timeout,
            "result_ttl": 0,  # results live in the database, not in Redis
            "failure_ttl": 24 * 3600,
        }
        if delay_s > 0:
            queue.enqueue_in(timedelta(seconds=delay_s), TASK, str(job.id), **kwargs)
        else:
            queue.enqueue(TASK, str(job.id), **kwargs)

    def is_pending(self, job: Job) -> bool:
        """True if Redis still holds a live message for the job's next attempt."""
        rq_id = self.message_id(job)
        if not RqJob.exists(rq_id, connection=self.client):
            return False
        return RqJob.fetch(rq_id, connection=self.client).get_status() in ALIVE

    def cancel(self, job: Job) -> None:
        rq_id = self.message_id(job)
        if RqJob.exists(rq_id, connection=self.client):
            RqJob.fetch(rq_id, connection=self.client).delete()


def audio_file_for(audio_dir: Path, job_id: uuid.UUID) -> Path:
    # Our own name from the job ID, never anything from the client.
    return audio_dir / job_id.hex


def submit_job(
    sessions: sessionmaker,
    queues: JobQueues,
    settings: Settings,
    api_key_id: int,
    upload: BinaryIO,
    queue: str,
) -> Job:
    """Save the upload under our own name, validate it, record the job and queue it.

    Raises AudioError (with the API error code) if the audio is refused.
    """
    job_id = uuid.uuid4()
    path = audio_file_for(settings.audio_dir, job_id)
    try:
        with path.open("wb") as out:
            shutil.copyfileobj(upload, out, length=1024 * 1024)
        info = validate(path, max_bytes=settings.max_upload_bytes, max_seconds=MAX_SECONDS)
        if queue == SYNC_QUEUE and info.duration_s > settings.sync_max_seconds:
            raise AudioTooLarge(
                f"Audio is {info.duration_s:.0f} s; /v1/transcribe accepts up to "
                f"{settings.sync_max_seconds:.0f} s. Use POST /v1/jobs for longer audio"
            )
    except BaseException:
        path.unlink(missing_ok=True)
        raise

    job = Job(
        id=job_id,
        api_key_id=api_key_id,
        status=JobStatus.QUEUED,
        queue=queue,
        audio_path=str(path),
        audio_seconds=info.duration_s,
        segments=[],
        attempts=0,
    )
    with sessions() as s:
        s.add(job)
        s.commit()
    try:
        queues.enqueue(job)
    except redis.RedisError:
        # The job is safe in the database; the maintenance task will send it later.
        log.warning("Redis unavailable; job %s will be queued by maintenance", job.id)
    return job


def get_job(session: Session, job_id: str, api_key_id: int) -> Job | None:
    """The job, if it exists and belongs to this key. Bad IDs are simply not found."""
    try:
        parsed = uuid.UUID(job_id)
    except ValueError:
        return None
    job = session.get(Job, parsed)
    return job if job is not None and job.api_key_id == api_key_id else None


def delete_job(session: Session, job: Job, queues: JobQueues) -> None:
    """Delete the row and the audio. A worker busy with it notices and stops."""
    try:
        queues.cancel(job)
    except redis.RedisError:
        log.warning("Could not cancel queued message for job %s", job.id)
    remove_audio(job.audio_path)
    session.delete(job)
    session.commit()


def remove_audio(path: str | None) -> None:
    if path:
        Path(path).unlink(missing_ok=True)


def usage_for(session: Session, api_key_id: int) -> tuple[int, float]:
    count, seconds = session.execute(
        select(
            func.count(UsageEvent.id), func.coalesce(func.sum(UsageEvent.audio_seconds), 0.0)
        ).where(UsageEvent.api_key_id == api_key_id)
    ).one()
    return int(count), float(seconds)


def is_finished(job: Job) -> bool:
    return job.status in (JobStatus.DONE, JobStatus.FAILED, JobStatus.EXPIRED)
