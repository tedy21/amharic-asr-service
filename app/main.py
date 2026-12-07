"""REST API (requirements, section 8).

uv run uvicorn app.main:app

The API never runs the model. It validates and saves the upload, records a job in the
database and queues it; RQ workers (worker/) do the transcription.
"""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import redis
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import FormData, UploadFile
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.auth import RateLimiter
from app.config import Settings
from app.dependencies import AuthKey, LimitedKey
from app.errors import ApiError, install_error_handlers, request_id
from app.jobs import BATCH_QUEUE, SYNC_QUEUE, JobQueues, delete_job, get_job, submit_job, usage_for
from app.middleware import BodySizeLimitMiddleware, RequestIdMiddleware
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
        settings.check()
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
                    **transcript_of(job).model_dump(),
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


def transcript_of(job: Job) -> Transcript:
    """The one way the API turns a job into text. A finished job's text is the stored
    result_text; a running job's partial text is built from the segments so far."""
    if job.status == JobStatus.DONE:
        text = job.result_text or ""
    else:
        text = " ".join(seg["text"] for seg in job.segments)
    return Transcript(text=text, segments=job.segments)


def job_out(job: Job) -> JobOut:
    transcript = transcript_of(job)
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
        state = request.app.state
        return await run_in_threadpool(
            submit_job, state.sessions, state.queues, state.settings, api_key.id, upload.file, queue
        )
    finally:
        await form.close()


async def _read_form(request: Request) -> FormData:
    try:
        return await request.form(max_files=1, max_fields=1)
    except StarletteHTTPException as exc:
        raise ApiError(422, "validation_error", str(exc.detail)) from exc


def _load_job(request: Request, job_id: uuid.UUID) -> Job | None:
    with request.app.state.sessions() as s:
        return s.get(Job, job_id)


app = create_app()
