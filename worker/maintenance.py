"""Housekeeping, run every minute by one process:

    uv run python -m worker.maintenance

1. Stuck jobs: running, but no heartbeat for STUCK_AFTER_SECONDS (the worker died).
   Re-queued as a new attempt, or failed if the retries are used up.
2. Lost jobs: queued in the database, but Redis holds no message for them (Redis
   restarted, or the API could not reach Redis). Re-sent.
3. Retention: finished jobs older than RETENTION_HOURS lose their text and become
   "expired"; audio files with no job are deleted.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path

import redis
from sqlalchemy import select, update
from sqlalchemy.orm import sessionmaker

from app.config import Settings
from app.jobs import JobQueues, remove_audio
from app.models import Job, JobStatus, make_session_factory, utcnow

log = logging.getLogger(__name__)

INTERVAL_S = 60
LOST_GRACE_S = 60  # between the API saving a job and sending its message


@dataclass
class Report:
    requeued_stuck: int = 0
    failed_stuck: int = 0
    resent_lost: int = 0
    expired: int = 0
    orphan_files: int = 0
    errors: list[str] = field(default_factory=list)


def run_once(
    settings: Settings, sessions: sessionmaker, queues: JobQueues, now: datetime | None = None
) -> Report:
    now = now or utcnow()
    report = Report()
    _reap_stuck(settings, sessions, queues, now, report)
    _resend_lost(sessions, queues, now, report)
    _expire_old(settings, sessions, now, report)
    _remove_orphan_audio(settings, sessions, now, report)
    return report


def _reap_stuck(settings, sessions, queues, now, report: Report) -> None:
    cutoff = now - timedelta(seconds=settings.stuck_after_seconds)
    with sessions() as s:
        stuck = s.scalars(
            select(Job).where(Job.status == JobStatus.RUNNING, Job.heartbeat_at < cutoff)
        ).all()
        for job in stuck:
            audio_path = job.audio_path  # read now: the UPDATE below also clears it on `job`
            out_of_retries = job.attempts - 1 >= settings.max_retries
            values = (
                {
                    "status": JobStatus.FAILED,
                    "error": f"Worker stopped responding; failed after {job.attempts} attempts",
                    "audio_path": None,
                    "finished_at": now,
                }
                if out_of_retries
                else {"status": JobStatus.QUEUED, "error": "Worker stopped responding; retrying"}
            )
            # Same attempt and still stale: the worker did not come back in the meantime.
            result = s.execute(
                update(Job)
                .where(
                    Job.id == job.id,
                    Job.attempts == job.attempts,
                    Job.status == JobStatus.RUNNING,
                    Job.heartbeat_at < cutoff,
                )
                .values(**values)
            )
            s.commit()
            if result.rowcount != 1:
                continue
            if out_of_retries:
                remove_audio(audio_path)
                report.failed_stuck += 1
            else:
                _send(queues, job, report)
                report.requeued_stuck += 1


def _resend_lost(sessions, queues, now, report: Report) -> None:
    cutoff = now - timedelta(seconds=LOST_GRACE_S)
    with sessions() as s:
        queued = s.scalars(
            select(Job).where(Job.status == JobStatus.QUEUED, Job.created_at < cutoff)
        ).all()
    for job in queued:
        try:
            if queues.is_pending(job):
                continue
        except redis.RedisError as exc:
            report.errors.append(f"redis: {exc}")
            return
        if _send(queues, job, report):
            report.resent_lost += 1


def _send(queues: JobQueues, job: Job, report: Report) -> bool:
    try:
        queues.enqueue(job)
        return True
    except redis.RedisError as exc:
        report.errors.append(f"redis: {exc}")
        return False


def _expire_old(settings, sessions, now, report: Report) -> None:
    cutoff = now - timedelta(hours=settings.retention_hours)
    with sessions() as s:
        old = s.scalars(
            select(Job).where(
                Job.status.in_((JobStatus.DONE, JobStatus.FAILED)), Job.finished_at < cutoff
            )
        ).all()
        for job in old:
            remove_audio(job.audio_path)
            job.status = JobStatus.EXPIRED
            job.result_text = None
            job.segments = []
            job.audio_path = None
        s.commit()
        report.expired = len(old)


def _remove_orphan_audio(settings, sessions, now, report: Report) -> None:
    """Delete audio files that no job points to, once they are older than the grace period."""
    audio_dir = settings.audio_dir
    if not audio_dir.is_dir():
        return
    with sessions() as s:
        in_use = {
            Path(p).name
            for p in s.scalars(select(Job.audio_path).where(Job.audio_path.isnot(None)))
        }
    cutoff = now.replace(tzinfo=UTC).timestamp() - LOST_GRACE_S  # now is naive UTC
    for path in audio_dir.iterdir():
        if path.is_file() and path.name not in in_use and path.stat().st_mtime < cutoff:
            path.unlink(missing_ok=True)
            report.orphan_files += 1


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    settings = Settings.from_env()
    sessions = make_session_factory(settings.database_url)
    queues = JobQueues(redis.Redis.from_url(settings.redis_url), settings.job_timeout_seconds)
    while True:
        try:
            report = run_once(settings, sessions, queues)
            if any(v for k, v in vars(report).items()):
                log.info("maintenance: %s", report)
        except Exception:
            log.exception("Maintenance run failed")
        time.sleep(INTERVAL_S)


if __name__ == "__main__":
    main()
