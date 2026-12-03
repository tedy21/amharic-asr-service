"""POST/GET/DELETE /v1/jobs and GET /v1/usage."""

import uuid
from pathlib import Path

import pytest

from app.auth import create_key
from app.models import Job, JobStatus
from worker.tasks import process_job


@pytest.fixture
def client(make_client):
    return make_client()


def key_for(client, rate_limit: int = 60) -> dict[str, str]:
    with client.app.state.sessions() as s:
        return {"X-API-Key": create_key(s, "test", rate_limit)[1]}


def submit(client, headers, path: Path):
    return client.post("/v1/jobs", headers=headers, files={"file": ("a.ogg", path.read_bytes())})


def test_create_and_fetch_job(client, tone):
    headers = key_for(client)
    resp = submit(client, headers, tone(seconds=2))
    assert resp.status_code == 202
    job_id = resp.json()["job_id"]
    assert resp.json()["status"] == "queued"

    # Jobs run inline in tests, so it is already done.
    job = client.get(f"/v1/jobs/{job_id}", headers=headers).json()
    assert job["status"] == "done"
    assert job["result"]["text"] == "ሰላም ለዓለም"
    assert job["result"]["segments"][0]["start"] == 0.0
    assert job["partial"] is None
    assert job["audio_seconds"] == pytest.approx(2, abs=0.1)
    assert job["attempts"] == 1
    assert job["created_at"].endswith("+00:00")


def test_queued_then_running_shows_partial(make_client, tone, worker_ctx):
    client = make_client(queue_async=True)  # no inline worker: the job waits in Redis
    headers = key_for(client)
    job_id = submit(client, headers, tone(seconds=2)).json()["job_id"]

    queued = client.get(f"/v1/jobs/{job_id}", headers=headers).json()
    assert (queued["status"], queued["result"], queued["partial"]) == ("queued", None, None)

    with client.app.state.sessions() as s:
        job = s.get(Job, uuid.UUID(job_id))
        job.status = JobStatus.RUNNING
        job.segments = [{"start": 0.0, "end": 1.0, "text": "ሰላም"}]
        s.commit()
    running = client.get(f"/v1/jobs/{job_id}", headers=headers).json()
    assert running["partial"]["text"] == "ሰላም"
    assert running["result"] is None


def test_long_audio_is_accepted_for_jobs(client, tone):
    headers = key_for(client)
    resp = submit(client, headers, tone("long.ogg", seconds=45))  # over the 30 s sync limit
    assert resp.status_code == 202
    job = client.get(f"/v1/jobs/{resp.json()['job_id']}", headers=headers).json()
    assert job["status"] == "done"
    segments = job["result"]["segments"]
    assert len(segments) >= 2  # transcribed in chunks of 20 +/- 5 s
    assert all(seg["end"] - seg["start"] <= 25 for seg in segments)
    assert segments[-1]["end"] == pytest.approx(45, abs=0.1)


def test_job_validation_errors_are_immediate(client):
    headers = key_for(client)
    resp = client.post("/v1/jobs", headers=headers, files={"file": ("a.ogg", b"junk" * 50)})
    assert resp.status_code == 400
    assert resp.json()["error"]["code"] == "invalid_audio"


@pytest.mark.parametrize("job_id", ["7f3c2e1a-9b4d-4c8e-a1f2-3d5b6c7e8f90", "not-a-uuid"])
def test_unknown_job(client, job_id):
    resp = client.get(f"/v1/jobs/{job_id}", headers=key_for(client))
    assert resp.status_code == 404
    assert resp.json()["error"]["code"] == "job_not_found"


def test_other_keys_jobs_are_not_visible(client, tone):
    owner, other = key_for(client), key_for(client)
    job_id = submit(client, owner, tone()).json()["job_id"]
    for method in (client.get, client.delete):
        resp = method(f"/v1/jobs/{job_id}", headers=other)
        assert resp.status_code == 404
        assert resp.json()["error"]["code"] == "job_not_found"
    assert client.get(f"/v1/jobs/{job_id}", headers=owner).status_code == 200


def test_delete_job_removes_row_and_audio(make_client, tone, settings):
    client = make_client(queue_async=True)
    headers = key_for(client)
    job_id = submit(client, headers, tone()).json()["job_id"]
    assert len(list(settings.audio_dir.iterdir())) == 1

    resp = client.delete(f"/v1/jobs/{job_id}", headers=headers)
    assert resp.status_code == 204
    assert resp.content == b""
    assert list(settings.audio_dir.iterdir()) == []
    assert client.get(f"/v1/jobs/{job_id}", headers=headers).status_code == 404
    assert client.delete(f"/v1/jobs/{job_id}", headers=headers).status_code == 404


def test_deleted_job_is_skipped_by_worker(make_client, tone, worker_ctx):
    client = make_client(queue_async=True)
    headers = key_for(client)
    job_id = submit(client, headers, tone()).json()["job_id"]
    client.delete(f"/v1/jobs/{job_id}", headers=headers)
    process_job(worker_ctx, uuid.UUID(job_id))  # a stale message: no error


def test_usage_counts_completed_jobs(client, tone):
    headers = key_for(client)
    assert client.get("/v1/usage", headers=headers).json() == {
        "jobs_completed": 0,
        "audio_seconds": 0.0,
    }
    submit(client, headers, tone(seconds=2))
    client.post("/v1/transcribe", headers=headers, files={"file": ("a.ogg", tone().read_bytes())})
    usage = client.get("/v1/usage", headers=headers).json()
    assert usage["jobs_completed"] == 2
    assert usage["audio_seconds"] == pytest.approx(4, abs=0.2)


def test_usage_needs_a_key(client):
    assert client.get("/v1/usage").status_code == 401


def test_polling_does_not_count_against_the_rate_limit(client, tone):
    headers = key_for(client, rate_limit=1)
    job_id = submit(client, headers, tone()).json()["job_id"]
    for _ in range(5):
        assert client.get(f"/v1/jobs/{job_id}", headers=headers).status_code == 200
    resp = submit(client, headers, tone())
    assert resp.status_code == 429
