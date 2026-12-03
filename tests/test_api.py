"""API tests: every endpoint and every error code from section 8 that Phase 2 can return."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.auth import create_key, revoke_key


def new_key(client: TestClient, rate_limit: int = 60) -> str:
    with client.app.state.sessions() as s:
        return create_key(s, "test", rate_limit)[1]


@pytest.fixture
def client(make_client):
    return make_client()


@pytest.fixture
def key(client):
    return new_key(client)


def post_file(client, key, path: Path | None = None, data: bytes | None = None, field="file"):
    body = path.read_bytes() if path else data
    headers = {"X-API-Key": key} if key else {}
    return client.post("/v1/transcribe", headers=headers, files={field: ("note.ogg", body)})


def assert_error(resp, status: int, code: str):
    assert resp.status_code == status, resp.text
    assert resp.json()["error"]["code"] == code
    assert resp.json()["error"]["message"]


def test_health_needs_no_key(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}
    assert len(resp.headers["X-Request-ID"]) == 32


def test_transcribe_ok(client, key, tone):
    resp = post_file(client, key, tone("note.ogg", seconds=2))
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["text"] == "ሰላም ለዓለም"
    assert body["model"] == "fake"
    assert body["audio_seconds"] == pytest.approx(2.0, abs=0.1)
    assert body["segments"][0]["start"] == 0.0


@pytest.mark.parametrize("fmt,name", [("mp3", "a.mp3"), ("wav", "a.wav"), ("ipod", "a.m4a")])
def test_transcribe_other_formats(client, key, tone, fmt, name):
    assert post_file(client, key, tone(name, seconds=1, fmt=fmt)).status_code == 200


def test_missing_key(client, tone):
    assert_error(post_file(client, None, tone()), 401, "unauthorized")


def test_wrong_key(client, key, tone):
    assert_error(post_file(client, key + "x", tone()), 401, "unauthorized")


def test_revoked_key(client, key, tone):
    with client.app.state.sessions() as s:
        revoke_key(s, 1)
    assert_error(post_file(client, key, tone()), 401, "unauthorized")


def test_key_is_checked_before_the_upload_is_read(client, tone):
    # A huge body with no key still gets 401, not 413: auth runs first.
    resp = client.post("/v1/transcribe", content=b"x" * 1000, headers={"X-API-Key": "nope"})
    assert_error(resp, 401, "unauthorized")


def test_garbage_is_invalid_audio(client, key):
    assert_error(post_file(client, key, data=b"not audio at all" * 100), 400, "invalid_audio")


def test_empty_file_is_invalid_audio(client, key):
    assert_error(post_file(client, key, data=b""), 400, "invalid_audio")


def test_unsupported_format(client, key, tone):
    assert_error(post_file(client, key, tone("a.flac", fmt="flac")), 415, "unsupported_format")


def test_too_long_for_sync_endpoint(client, key, tone):
    resp = post_file(client, key, tone("long.ogg", seconds=31))
    assert_error(resp, 413, "file_too_large")
    assert "30 s" in resp.json()["error"]["message"]


def test_too_large_by_content_length(make_client):
    client = make_client(max_upload_bytes=1024)
    resp = post_file(client, new_key(client), data=b"x" * 200_000)
    assert_error(resp, 413, "file_too_large")


def test_too_large_while_streaming(make_client):
    # No Content-Length (chunked upload): the limit must still stop the read.
    client = make_client(max_upload_bytes=1024)
    key = new_key(client)
    chunks_sent = 0

    def body():
        nonlocal chunks_sent
        for _ in range(100):
            chunks_sent += 1
            yield b"x" * 10_000

    resp = client.post(
        "/v1/transcribe",
        content=body(),
        headers={"X-API-Key": key, "Content-Type": "multipart/form-data; boundary=abc"},
    )
    assert_error(resp, 413, "file_too_large")
    assert "content-length" not in resp.request.headers


def test_file_just_over_limit_after_parsing(make_client, tone):
    # Body fits the limit + multipart overhead, but the file itself is over the limit.
    client = make_client(max_upload_bytes=10_000)
    resp = post_file(client, new_key(client), data=b"x" * 20_000)
    assert_error(resp, 413, "file_too_large")


def test_missing_file_field(client, key, tone):
    assert_error(post_file(client, key, tone(), field="audio"), 422, "validation_error")


def test_not_multipart(client, key):
    resp = client.post("/v1/transcribe", headers={"X-API-Key": key}, json={"file": "x"})
    assert_error(resp, 422, "validation_error")


def test_too_many_files(client, key, tone):
    path = tone()
    resp = client.post(
        "/v1/transcribe",
        headers={"X-API-Key": key},
        files=[("file", ("a.ogg", path.read_bytes())), ("file", ("b.ogg", path.read_bytes()))],
    )
    assert_error(resp, 422, "validation_error")


def test_rate_limited(client, tone):
    key = new_key(client, rate_limit=2)
    path = tone()
    assert [post_file(client, key, path).status_code for _ in range(2)] == [200, 200]
    resp = post_file(client, key, path)
    assert_error(resp, 429, "rate_limited")
    assert 1 <= int(resp.headers["Retry-After"]) <= 60


def test_internal_error_includes_request_id(make_client, tone):
    class Broken:
        name = "broken"

        def transcribe(self, wav_path):
            raise RuntimeError("model crashed")

    client = make_client(transcriber=Broken(), max_retries=0)
    resp = post_file(client, new_key(client), tone())
    assert_error(resp, 500, "internal_error")
    rid = resp.headers["X-Request-ID"]
    assert rid in resp.json()["error"]["message"]
    assert "model crashed" not in resp.text  # internals stay in the logs


def test_sync_returns_202_with_job_id_when_worker_is_slow(make_client, tone):
    # No worker runs (queue_async=True), so the wait times out.
    client = make_client(queue_async=True, sync_wait_seconds=0.3)
    resp = post_file(client, new_key(client), tone())
    assert resp.status_code == 202
    assert resp.json()["status"] == "queued"
    job_id = resp.json()["job_id"]
    assert client.get(f"/v1/jobs/{job_id}", headers=resp.request.headers).status_code == 200


def test_uploads_are_deleted_after_transcription(client, key, tone, settings):
    assert post_file(client, key, tone()).status_code == 200
    assert list(settings.audio_dir.iterdir()) == []


def test_rejected_uploads_are_not_kept(client, key, settings):
    post_file(client, key, data=b"garbage" * 100)
    assert list(settings.audio_dir.iterdir()) == []


def test_unknown_path_uses_error_shape(client):
    assert_error(client.get("/nope"), 404, "not_found")


def test_wrong_method_uses_error_shape(client):
    assert_error(client.get("/v1/transcribe"), 405, "method_not_allowed")


def test_openapi_documents_the_upload(client):
    spec = client.get("/openapi.json").json()
    body = spec["paths"]["/v1/transcribe"]["post"]["requestBody"]
    assert "file" in body["content"]["multipart/form-data"]["schema"]["properties"]
