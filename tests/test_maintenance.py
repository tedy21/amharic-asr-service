"""Maintenance: reap stuck jobs, re-send lost ones, expire old results, remove orphan audio."""

import os
import time
from datetime import timedelta
from pathlib import Path

import redis

from app.jobs import JobQueues
from app.models import Job, JobStatus, utcnow
from worker.maintenance import run_once


def load(sessions, job_id) -> Job:
    with sessions() as s:
        return s.get(Job, job_id)


def ago(**kw):
    return utcnow() - timedelta(**kw)


def run(worker_ctx, queues=None):
    return run_once(worker_ctx.settings, worker_ctx.sessions, queues or worker_ctx.queues)


def test_stuck_job_is_requeued(worker_ctx, sessions, make_job):
    job = make_job(
        status=JobStatus.RUNNING,
        attempts=1,
        created_at=ago(minutes=20),
        heartbeat_at=ago(minutes=10),
    )
    report = run(worker_ctx)
    assert report.requeued_stuck == 1
    requeued = load(sessions, job.id)
    assert requeued.status == JobStatus.QUEUED
    assert "stopped responding" in requeued.error
    assert worker_ctx.queues.is_pending(requeued)  # message for attempt 2 is in Redis


def test_stuck_job_out_of_retries_fails(worker_ctx, sessions, make_job):
    job = make_job(status=JobStatus.RUNNING, attempts=4, heartbeat_at=ago(minutes=10))
    report = run(worker_ctx)
    assert report.failed_stuck == 1
    failed = load(sessions, job.id)
    assert failed.status == JobStatus.FAILED
    assert failed.finished_at is not None
    assert not Path(job.audio_path).exists()


def test_job_with_recent_heartbeat_is_left_alone(worker_ctx, sessions, make_job):
    job = make_job(status=JobStatus.RUNNING, attempts=1, heartbeat_at=ago(seconds=30))
    report = run(worker_ctx)
    assert report.requeued_stuck == report.failed_stuck == 0
    assert load(sessions, job.id).status == JobStatus.RUNNING


def test_lost_job_is_resent(worker_ctx, sessions, make_job):
    # Queued in the database, but Redis has no message (e.g. Redis was down at submit).
    job = make_job(created_at=ago(minutes=5))
    assert not worker_ctx.queues.is_pending(job)
    assert run(worker_ctx).resent_lost == 1
    assert worker_ctx.queues.is_pending(load(sessions, job.id))
    assert run(worker_ctx).resent_lost == 0  # now it has a message: not sent twice


def test_new_queued_job_gets_a_grace_period(worker_ctx, make_job):
    make_job()  # just created; the API may be about to send its message
    assert run(worker_ctx).resent_lost == 0


def test_lost_jobs_wait_when_redis_is_down(worker_ctx, make_job):
    make_job(created_at=ago(minutes=5))
    broken = JobQueues(redis.Redis(port=1, socket_connect_timeout=0.1), 600)
    report = run(worker_ctx, queues=broken)
    assert report.resent_lost == 0
    assert report.errors and report.errors[0].startswith("redis")


def test_old_results_expire(worker_ctx, sessions, make_job):
    old = make_job(
        status=JobStatus.DONE,
        result_text="old text",
        audio_path=None,
        segments=[{"start": 0, "end": 1, "text": "old text"}],
        finished_at=ago(hours=25),
    )
    recent = make_job(status=JobStatus.DONE, result_text="recent", finished_at=ago(hours=1))
    assert run(worker_ctx).expired == 1

    expired = load(sessions, old.id)
    assert expired.status == JobStatus.EXPIRED
    assert (expired.result_text, expired.segments) == (None, [])
    assert load(sessions, recent.id).result_text == "recent"


def test_orphan_audio_files_are_removed(worker_ctx, make_job, settings):
    job = make_job()
    orphan = settings.audio_dir / "leftover"
    orphan.write_bytes(b"x")
    old = time.time() - 3600
    os.utime(orphan, (old, old))
    os.utime(job.audio_path, (old, old))  # old but still used by a job: kept
    fresh = settings.audio_dir / "just-uploaded"
    fresh.write_bytes(b"x")  # no job yet, but within the grace period: kept

    assert run(worker_ctx).orphan_files == 1
    assert not orphan.exists()
    assert Path(job.audio_path).exists() and fresh.exists()
