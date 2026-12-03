"""REST API (requirements, section 8).

uv run uvicorn app.main:app

The API never runs the model. It validates and saves the upload, records a job in the
database and queues it; RQ workers (worker/) do the transcription.
"""

from __future__ import annotations

import asyncio
import logging
import shutil
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated, Any

import redis
from fastapi import Depends, FastAPI, Header, Request, Response
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import FormData, UploadFile
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.audio import MAX_SECONDS, validate
from app.auth import RateLimiter, find_active_key
from app.config import Settings
from app.errors import ApiError, error_response, install_error_handlers, request_id
from app.jobs import (
    BATCH_QUEUE,
    SYNC_QUEUE,
    JobQueues,
    audio_file_for,
    delete_job,
    get_job,
    usage_for,
)
from app.models import ApiKey, Job, JobStatus, make_session_factory
from app.schemas import (
    ErrorResponse,
    Health,
    JobCreated,
    JobOut,
    TranscribeResponse,
    Transcript,
    Usage,
)

log = logging.getLogger(__name__)

# Room for the multipart headers around the file, so a file of exactly the limit fits.
MULTIPART_OVERHEAD = 64 * 1024
POLL_INTERVAL_S = 0.25

UPLOAD_BODY: dict[str, Any] = {
    "requestBody": {
        "required": True,
        "content": {
            "multipart/form-data": {
                "schema": {
                    "type": "object",
                    "required": ["file"],
                    "properties": {"file": {"type": "string", "format": "binary"}},
                }
            }
        },
    }
}
UPLOAD_ERRORS: dict[int | str, dict[str, Any]] = {
    400: {"model": ErrorResponse, "description": "File cannot be decoded or is empty"},
    413: {"model": ErrorResponse, "description": "Over 25 MB or too long"},
    415: {"model": ErrorResponse, "description": "Format not OGG, MP3, WAV or M4A"},
    422: {"model": ErrorResponse, "description": "Missing file field"},
    429: {"model": ErrorResponse, "description": "Rate limit exceeded"},
}
NOT_FOUND: dict[int | str, dict[str, Any]] = {
    404: {"model": ErrorResponse, "description": "Unknown job, or it belongs to another key"}
}


def create_app(
    settings: Settings | None = None,
    *,
    redis_client: redis.Redis | None = None,
    queue_async: bool = True,
) -> FastAPI:
    """Build the app. Tests pass fake Redis and queue_async=False (jobs run inline)."""
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        client = redis_client or redis.Redis.from_url(settings.redis_url)
        settings.audio_dir.mkdir(parents=True, exist_ok=True)
        app.state.settings = settings
        app.state.sessions = make_session_factory(settings.database_url)
        app.state.limiter = RateLimiter(client)
        app.state.queues = JobQueues(client, settings.job_timeout_seconds, is_async=queue_async)
        yield

    app = FastAPI(
        title="Amharic ASR Service",
        version="0.3.0",
        lifespan=lifespan,
        responses={401: {"model": ErrorResponse, "description": "Missing, wrong or revoked key"}},
    )
    install_error_handlers(app)
    # Added last = runs first: every response, the 413 included, gets a request ID.
    app.add_middleware(BodySizeLimitMiddleware, max_bytes=settings.max_upload_bytes)
    app.add_middleware(RequestIdMiddleware)

    @app.get("/health", response_model=Health, tags=["ops"])
    def health() -> Health:
        return Health()

    @app.post(
        "/v1/jobs",
        status_code=202,
        response_model=JobCreated,
        tags=["jobs"],
        summary="Queue audio of up to 5 minutes; poll GET /v1/jobs/{id} for the result",
        openapi_extra=UPLOAD_BODY,
        responses=UPLOAD_ERRORS,
    )
    async def create_job(request: Request, api_key: LimitedKey) -> JobCreated:
        job = await _submit_upload(request, api_key, BATCH_QUEUE)
        return JobCreated(job_id=str(job.id), status=job.status)

    @app.get("/v1/jobs/{job_id}", response_model=JobOut, tags=["jobs"], responses=NOT_FOUND)
    def read_job(job_id: str, request: Request, api_key: AuthKey) -> JobOut:
        with request.app.state.sessions() as s:
            job = get_job(s, job_id, api_key.id)
        if job is None:
            raise ApiError(404, "job_not_found", f"No job {job_id}")
        return job_out(job)

    @app.delete("/v1/jobs/{job_id}", status_code=204, tags=["jobs"], responses=NOT_FOUND)
    def remove_job(job_id: str, request: Request, api_key: AuthKey) -> Response:
        with request.app.state.sessions() as s:
            job = get_job(s, job_id, api_key.id)
            if job is None:
                raise ApiError(404, "job_not_found", f"No job {job_id}")
            delete_job(s, job, request.app.state.queues)
        return Response(status_code=204)

    @app.get("/v1/usage", response_model=Usage, tags=["usage"])
    def usage(request: Request, api_key: AuthKey) -> Usage:
        with request.app.state.sessions() as s:
            count, seconds = usage_for(s, api_key.id)
        return Usage(jobs_completed=count, audio_seconds=round(seconds, 2))

    @app.post(
        "/v1/transcribe",
        response_model=TranscribeResponse,
        tags=["transcription"],
        summary="Transcribe short audio (30 s or less) and wait for the text",
        description=(
            "Queues a job ahead of batch jobs and waits for it. If it is not done within "
            "SYNC_WAIT_SECONDS, returns 202 with the job ID to poll instead."
        ),
        openapi_extra=UPLOAD_BODY,
        responses={**UPLOAD_ERRORS, 202: {"model": JobCreated, "description": "Still running"}},
    )
    async def transcribe(request: Request, api_key: LimitedKey) -> Any:
        job = await _submit_upload(request, api_key, SYNC_QUEUE)
        loop = asyncio.get_running_loop()
        deadline = loop.time() + settings.sync_wait_seconds
        while True:
            job = await run_in_threadpool(_load_job, request, job.id)
            if job is None:
                raise ApiError(404, "job_not_found", "The job was deleted while waiting")
            if job.status == JobStatus.DONE:
                return TranscribeResponse(
                    text=job.result_text or "",
                    segments=job.segments,
                    audio_seconds=round(job.audio_seconds, 2),
                    model=job.model,
                )
            if job.status in (JobStatus.FAILED, JobStatus.EXPIRED):
                raise ApiError(
                    500,
                    "internal_error",
                    f"{job.error or 'Transcription failed'}. Request ID: {request_id(request)}",
                )
            if loop.time() >= deadline:
                created = JobCreated(job_id=str(job.id), status=job.status)
                return JSONResponse(created.model_dump(), status_code=202)
            await asyncio.sleep(POLL_INTERVAL_S)

    return app


def authenticate(
    request: Request, x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None
) -> ApiKey:
    """Check the X-API-Key header."""
    if not x_api_key:
        raise ApiError(401, "unauthorized", "Missing X-API-Key header")
    with request.app.state.sessions() as session:
        key = find_active_key(session, x_api_key)
    if key is None:
        raise ApiError(401, "unauthorized", "Invalid or revoked API key")
    return key


AuthKey = Annotated[ApiKey, Depends(authenticate)]


def rate_limited(request: Request, key: AuthKey) -> ApiKey:
    """Count the request against the key's limit. Only submissions count: polling a job's
    status is a cheap read, and a client polling once a second would use up 60/min alone."""
    retry_after = request.app.state.limiter.hit(key.id, key.rate_limit_per_min)
    if retry_after is not None:
        raise ApiError(
            429,
            "rate_limited",
            f"Rate limit of {key.rate_limit_per_min} requests per minute exceeded",
            headers={"Retry-After": str(retry_after)},
        )
    return key


LimitedKey = Annotated[ApiKey, Depends(rate_limited)]


def job_out(job: Job) -> JobOut:
    transcript = Transcript(text=" ".join(s["text"] for s in job.segments), segments=job.segments)
    return JobOut(
        job_id=str(job.id),
        status=job.status,
        audio_seconds=round(job.audio_seconds, 2),
        attempts=job.attempts,
        created_at=job.created_at,
        started_at=job.started_at,
        finished_at=job.finished_at,
        result=transcript if job.status == JobStatus.DONE else None,
        partial=transcript if job.status == JobStatus.RUNNING else None,
        model=job.model,
        error=job.error,
    )


async def _submit_upload(request: Request, api_key: ApiKey, queue: str) -> Job:
    # The form is read here, after the key check, rather than declared as a parameter:
    # FastAPI reads declared bodies before dependencies run, so an unauthenticated
    # client could make us receive 25 MB before getting a 401.
    form = await _read_form(request)
    try:
        upload = form.get("file")
        if not isinstance(upload, UploadFile):
            raise ApiError(422, "validation_error", "Form field 'file' (the audio) is missing")
        return await run_in_threadpool(_save_and_queue, request, api_key, upload, queue)
    finally:
        await form.close()


async def _read_form(request: Request) -> FormData:
    try:
        return await request.form(max_files=1, max_fields=1)
    except StarletteHTTPException as exc:
        raise ApiError(422, "validation_error", str(exc.detail)) from exc


def _save_and_queue(request: Request, api_key: ApiKey, upload: UploadFile, queue: str) -> Job:
    """Save the upload under our own name, validate it, record the job and queue it."""
    settings: Settings = request.app.state.settings
    job_id = uuid.uuid4()
    path = audio_file_for(settings.audio_dir, job_id)
    try:
        with path.open("wb") as out:
            shutil.copyfileobj(upload.file, out, length=1024 * 1024)
        info = validate(path, max_bytes=settings.max_upload_bytes, max_seconds=MAX_SECONDS)
        if queue == SYNC_QUEUE and info.duration_s > settings.sync_max_seconds:
            raise ApiError(
                413,
                "file_too_large",
                f"Audio is {info.duration_s:.0f} s; /v1/transcribe accepts up to "
                f"{settings.sync_max_seconds:.0f} s. Use POST /v1/jobs for longer audio",
            )
    except BaseException:
        path.unlink(missing_ok=True)
        raise

    job = Job(
        id=job_id,
        api_key_id=api_key.id,
        status=JobStatus.QUEUED,
        queue=queue,
        audio_path=str(path),
        audio_seconds=info.duration_s,
        segments=[],
        attempts=0,
    )
    with request.app.state.sessions() as s:
        s.add(job)
        s.commit()
    try:
        request.app.state.queues.enqueue(job)
    except redis.RedisError:
        # The job is safe in the database; the maintenance task will send it later.
        log.warning("Redis unavailable; job %s will be queued by maintenance", job.id)
    return job


def _load_job(request: Request, job_id: uuid.UUID) -> Job | None:
    with request.app.state.sessions() as s:
        return s.get(Job, job_id)


class RequestIdMiddleware:
    """Give every request an ID: in request.state, the X-Request-ID header and 500 messages."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        rid = uuid.uuid4().hex
        scope.setdefault("state", {})["request_id"] = rid

        async def send_with_id(message: Message) -> None:
            if message["type"] == "http.response.start":
                message.setdefault("headers", [])
                message["headers"] = [*message["headers"], (b"x-request-id", rid.encode())]
            await send(message)

        await self.app(scope, receive, send_with_id)


class BodySizeLimitMiddleware:
    """Reject uploads over the limit while they stream in, not after they are fully received.

    A Content-Length over the limit is refused before reading anything. Otherwise (chunked
    uploads, or a lying header) bytes are counted as they arrive and reading stops at the limit.
    """

    def __init__(self, app: ASGIApp, max_bytes: int) -> None:
        self.app = app
        self.max_body = max_bytes + MULTIPART_OVERHEAD
        self.message = f"File is over {max_bytes // (1024 * 1024)} MB"

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        length = dict(scope["headers"]).get(b"content-length")
        if length is not None and length.isdigit() and int(length) > self.max_body:
            await error_response(413, "file_too_large", self.message)(scope, receive, send)
            return

        received = 0

        async def limited_receive() -> Message:
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.max_body:
                    # Handled by the ApiError handler like any other error.
                    raise ApiError(413, "file_too_large", self.message)
            return message

        await self.app(scope, limited_receive, send)


app = create_app()
