"""The real path: API -> Redis -> RQ SimpleWorker -> database.

Other tests run jobs inline (is_async=False) for speed. These go through RQ itself: the
task is imported by name, delayed retries come back through RQ's scheduler, the sync queue
is served before batch, and a job survives Redis being down at submit time.
"""

import threading
import time
import uuid
from datetime import timedelta

import pytest
import redis
from fastapi.testclient import TestClient
from rq import SimpleWorker

from app import job_lifecycle
from app.auth import create_key
from app.jobs import QUEUE_NAMES, SYNC_QUEUE
from app.main import create_app
from app.models import Job, JobStatus, utcnow
from app.transcriber import FakeTranscriber
from worker import tasks
from worker.maintenance import run_once


class FlakyTranscriber(FakeTranscriber):
    """Fails the first `failures` calls, then works."""

    def __init__(self, failures: int) -> None:
        super().__init__()
        self.failures = failures

    def transcribe(self, wav_path):
        if self.failures > 0:
            self.failures -= 1
            raise RuntimeError("temporary failure")
        return super().transcribe(wav_path)


def drain(ctx, max_jobs: int | None = None) -> None:
    """Run a worker until the queues are empty (like `python -m worker.main`, but stops)."""
    queues = [ctx.queues.queues[name] for name in QUEUE_NAMES]
    SimpleWorker(queues, connection=ctx.queues.client).work(
        burst=True, with_scheduler=True, max_jobs=max_jobs
    )


@pytest.fixture
def client(make_client):
    return make_client(queue_async=True)


@pytest.fixture
def headers(client):
    with client.app.state.sessions() as s:
        return {"X-API-Key": create_key(s, "test", 60)[1]}


def submit(client, headers, path, url="/v1/jobs"):
    return client.post(url, headers=headers, files={"file": ("a.ogg", path.read_bytes())})


def status(client, headers, job_id) -> dict:
    return client.get(f"/v1/jobs/{job_id}", headers=headers).json()


def test_job_goes_through_rq(client, headers, tone, worker_ctx):
    job_id = submit(client, headers, tone()).json()["job_id"]
    assert status(client, headers, job_id)["status"] == "queued"

    drain(worker_ctx)
    job = status(client, headers, job_id)
    assert job["status"] == "done"
    assert job["result"]["text"] == "ሰላም ለዓለም"


def test_sync_queue_is_served_first(client, headers, tone, worker_ctx, make_job):
    batch_ids = [submit(client, headers, tone()).json()["job_id"] for _ in range(2)]
    sync_job = make_job(queue=SYNC_QUEUE)
    worker_ctx.queues.enqueue(sync_job)

    drain(worker_ctx, max_jobs=1)
    with worker_ctx.sessions() as s:  # make_job uses its own key, so read the row
        assert s.get(Job, sync_job.id).status == JobStatus.DONE
    assert [status(client, headers, j)["status"] for j in batch_ids] == ["queued", "queued"]


def test_retry_comes_back_through_the_scheduler(client, headers, tone, worker_ctx, monkeypatch):
    monkeypatch.setattr(tasks, "RETRY_DELAYS_S", (1,))
    worker_ctx.transcriber = FlakyTranscriber(failures=1)
    job_id = submit(client, headers, tone()).json()["job_id"]

    drain(worker_ctx)
    first = status(client, headers, job_id)
    assert (first["status"], first["attempts"]) == ("queued", 1)

    time.sleep(1.2)  # the retry is due
    drain(worker_ctx)
    second = status(client, headers, job_id)
    assert (second["status"], second["attempts"], second["error"]) == ("done", 2, None)


def test_job_survives_redis_outage_at_submit(settings, worker_ctx, tone):
    """API cannot reach Redis: the job is still accepted, and maintenance sends it later."""
    down = redis.Redis(host="127.0.0.1", port=1, socket_connect_timeout=0.1)
    app = create_app(settings, redis_client=down)
    with TestClient(app) as client:
        with app.state.sessions() as s:
            headers = {"X-API-Key": create_key(s, "test", 60)[1]}
        resp = submit(client, headers, tone())
        assert resp.status_code == 202  # rate limiter and queue both fail open
        job_id = resp.json()["job_id"]

        report = run_once(
            worker_ctx.settings,
            worker_ctx.sessions,
            worker_ctx.queues,
            now=utcnow() + timedelta(minutes=2),
        )
        assert report.resent_lost == 1
        drain(worker_ctx)
        assert status(client, headers, job_id)["status"] == "done"


def test_only_one_of_two_racing_workers_claims_a_job(worker_ctx, make_job):
    job = make_job()
    barrier = threading.Barrier(2)
    claims = []

    def claim():
        barrier.wait()
        claims.append(job_lifecycle.claim(worker_ctx.sessions, job.id))

    threads = [threading.Thread(target=claim) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    winners = [c for c in claims if c is not None]
    assert len(winners) == 1
    assert winners[0].attempts == 1
    with worker_ctx.sessions() as s:
        assert s.get(Job, job.id).status == JobStatus.RUNNING


def test_unknown_job_message_is_ignored(worker_ctx):
    tasks.run_job(str(uuid.uuid4()))  # e.g. the job was deleted: no error
