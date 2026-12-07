"""The bot's API client: against the real API app, and against scripted HTTP failures."""

import httpx
import pytest

from bot.api_client import API_KEY_HEADER, UNAVAILABLE, ApiError, AsrApiClient, JobState

# --- Against the real API (fake model, jobs run inline) -------------------------------


async def test_submit_then_read_the_finished_job(asr_api, tone):
    job_id = await asr_api.submit(tone().read_bytes(), "voice.ogg")

    job = await asr_api.job(job_id)

    assert job.job_id == job_id
    assert job.state is JobState.DONE
    assert job.finished
    assert job.text == "ሰላም ለዓለም"


async def test_delete_job_then_it_is_gone(asr_api, tone):
    job_id = await asr_api.submit(tone().read_bytes(), "voice.ogg")

    await asr_api.delete_job(job_id)
    await asr_api.delete_job(job_id)  # Already gone: still fine.

    with pytest.raises(ApiError) as e:
        await asr_api.job(job_id)
    assert (e.value.code, e.value.status) == ("job_not_found", 404)
    assert not e.value.transient


async def test_bad_audio_comes_back_as_the_api_error_code(asr_api):
    with pytest.raises(ApiError) as e:
        await asr_api.submit(b"not audio at all", "voice.ogg")
    assert e.value.code == "invalid_audio"


async def test_wrong_key_is_unauthorized(make_client):
    client = AsrApiClient(
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=make_client().app),
            base_url="http://api",
            headers={API_KEY_HEADER: "amh_wrong"},
        )
    )
    with pytest.raises(ApiError) as e:
        await client.job("00000000-0000-0000-0000-000000000000")
    await client.close()
    assert e.value.code == "unauthorized"


# --- Scripted HTTP responses ----------------------------------------------------------


def scripted(handler) -> AsrApiClient:
    return AsrApiClient(
        httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://api")
    )


async def test_running_job_shows_the_partial_text():
    body = {
        "job_id": "j",
        "status": "running",
        "partial": {"text": "ሰላም", "segments": []},
        "result": None,
    }
    api = scripted(lambda request: httpx.Response(200, json=body))
    job = await api.job("j")
    assert (job.state, job.text, job.finished) == (JobState.RUNNING, "ሰላም", False)


async def test_failed_job_carries_its_reason():
    body = {"job_id": "j", "status": "failed", "error": "decode error"}
    job = await scripted(lambda request: httpx.Response(200, json=body)).job("j")
    assert (job.state, job.text, job.error, job.finished) == (
        JobState.FAILED,
        "",
        "decode error",
        True,
    )


async def test_rate_limit_keeps_retry_after():
    error = {"error": {"code": "rate_limited", "message": "slow down"}}
    api = scripted(lambda r: httpx.Response(429, json=error, headers={"Retry-After": "12"}))
    with pytest.raises(ApiError) as e:
        await api.submit(b"x", "voice.ogg")
    assert (e.value.code, e.value.status, e.value.retry_after) == ("rate_limited", 429, 12)


async def test_network_error_is_unavailable_and_transient():
    def refuse(request):
        raise httpx.ConnectError("connection refused", request=request)

    with pytest.raises(ApiError) as e:
        await scripted(refuse).job("j")
    assert (e.value.code, e.value.status, e.value.transient) == (UNAVAILABLE, None, True)


async def test_a_proxy_error_page_is_unavailable():
    api = scripted(lambda request: httpx.Response(502, text="<html>Bad Gateway</html>"))
    with pytest.raises(ApiError) as e:
        await api.job("j")
    assert (e.value.code, e.value.status, e.value.transient) == (UNAVAILABLE, 502, True)


async def test_delete_passes_on_errors_other_than_not_found():
    error = {"error": {"code": "internal_error", "message": "boom"}}
    with pytest.raises(ApiError, match="internal_error"):
        await scripted(lambda request: httpx.Response(500, json=error)).delete_job("j")


def test_create_sends_the_key_and_targets_the_api():
    client = AsrApiClient.create("http://api:8000", "amh_secret")
    assert client._http.headers[API_KEY_HEADER] == "amh_secret"
    assert str(client._http.base_url) == "http://api:8000"
