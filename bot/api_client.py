"""HTTP client for the ASR API: the bot's only way to reach transcription.

The bot is a separate client (requirements, section 10), so it imports nothing from
``app/`` and maps responses into its own small types. Every failure, including network
errors, surfaces as one ``ApiError`` with the API's error code, so callers handle a
single exception type.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Protocol

import httpx

API_KEY_HEADER = "X-API-Key"

UNAVAILABLE = "unavailable"  # Network error or a response that is not the API's JSON.


class JobState(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    EXPIRED = "expired"


FINISHED_STATES = frozenset({JobState.DONE, JobState.FAILED, JobState.EXPIRED})


@dataclass(frozen=True)
class JobView:
    """What the bot needs from ``GET /v1/jobs/{id}``."""

    job_id: str
    state: JobState
    # The full text when done; the chunks finished so far while running.
    text: str = ""
    error: str | None = None

    @property
    def finished(self) -> bool:
        return self.state in FINISHED_STATES


class ApiError(Exception):
    """The API refused a request or could not be reached."""

    def __init__(
        self, code: str, message: str, status: int | None = None, retry_after: int | None = None
    ) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message
        self.status = status
        self.retry_after = retry_after

    @property
    def transient(self) -> bool:
        """Worth retrying: the API was unreachable or had an internal error."""
        return self.status is None or self.status >= 500


class TranscriptionApi(Protocol):
    """What handlers need from the API; tests pass a fake with the same methods."""

    async def submit(self, audio: bytes, filename: str) -> str: ...
    async def job(self, job_id: str) -> JobView: ...
    async def delete_job(self, job_id: str) -> None: ...
    async def close(self) -> None: ...


class AsrApiClient:
    """Async client for the job endpoints. Create with ``AsrApiClient.create(...)``."""

    def __init__(self, http: httpx.AsyncClient) -> None:
        self._http = http

    @classmethod
    def create(cls, base_url: str, api_key: str, timeout_seconds: float = 30.0) -> AsrApiClient:
        http = httpx.AsyncClient(
            base_url=base_url,
            headers={API_KEY_HEADER: api_key},
            # Uploads of up to 25 MB need the full timeout; a dead host should fail fast.
            timeout=httpx.Timeout(timeout_seconds, connect=5.0),
        )
        return cls(http)

    async def close(self) -> None:
        await self._http.aclose()

    async def submit(self, audio: bytes, filename: str) -> str:
        """Queue audio for transcription and return the job ID (``POST /v1/jobs``)."""
        body = await self._request("POST", "/v1/jobs", files={"file": (filename, audio)})
        return body["job_id"]

    async def job(self, job_id: str) -> JobView:
        body = await self._request("GET", f"/v1/jobs/{job_id}")
        transcript = body.get("result") or body.get("partial") or {}
        return JobView(
            job_id=body["job_id"],
            state=JobState(body["status"]),
            text=transcript.get("text", ""),
            error=body.get("error"),
        )

    async def delete_job(self, job_id: str) -> None:
        """Delete a job and its audio. A job that is already gone counts as deleted."""
        try:
            await self._request("DELETE", f"/v1/jobs/{job_id}")
        except ApiError as e:
            if e.status != 404:
                raise

    async def _request(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        try:
            response = await self._http.request(method, path, **kwargs)
        except httpx.HTTPError as e:
            # The exception type only: messages can carry the request URL.
            raise ApiError(UNAVAILABLE, type(e).__name__) from e
        if response.is_success:
            return response.json() if response.content else {}
        raise _error_from(response)


def _error_from(response: httpx.Response) -> ApiError:
    """Parse the API's error shape: {"error": {"code": ..., "message": ...}}."""
    try:
        detail = response.json()["error"]
        code, message = detail["code"], detail["message"]
    except (ValueError, KeyError, TypeError):
        # Not the API talking: a proxy error page, for example.
        code, message = UNAVAILABLE, f"HTTP {response.status_code}"
    retry_after = response.headers.get("Retry-After")
    return ApiError(
        code,
        message,
        status=response.status_code,
        retry_after=int(retry_after) if retry_after and retry_after.isdigit() else None,
    )
