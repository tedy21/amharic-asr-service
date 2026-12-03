"""REST API (requirements, section 8).

uv run uvicorn app.main:app

Phase 2: POST /v1/transcribe runs the model inside the API process. Phase 3 moves the
model to a worker behind a queue and this endpoint becomes queue-and-wait.
"""

from __future__ import annotations

import shutil
import tempfile
import threading
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import redis
from fastapi import Depends, FastAPI, Header, Request
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.audio import MAX_SECONDS, to_wav_16k_mono, validate
from app.auth import RateLimiter, find_active_key
from app.config import Settings
from app.errors import ApiError, error_response, install_error_handlers
from app.models import ApiKey, make_session_factory
from app.schemas import ErrorResponse, Health, TranscribeResponse
from app.transcriber import Transcriber, TranscriptResult, get_transcriber

# Room for the multipart headers around the file, so a file of exactly the limit fits.
MULTIPART_OVERHEAD = 64 * 1024


def create_app(
    settings: Settings | None = None,
    *,
    transcriber: Transcriber | None = None,
    redis_client: redis.Redis | None = None,
) -> FastAPI:
    """Build the app. Tests pass a fake transcriber and fake Redis; production reads env vars."""
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.settings = settings
        app.state.sessions = make_session_factory(settings.database_url)
        app.state.limiter = RateLimiter(redis_client or redis.Redis.from_url(settings.redis_url))
        # Load the model once at startup (about 20 s for MMS), not on the first request.
        app.state.transcriber = transcriber or get_transcriber(settings.transcriber)
        # One transcription at a time: the model is CPU-bound and not known to be thread-safe.
        app.state.model_lock = threading.Lock()
        yield

    app = FastAPI(
        title="Amharic ASR Service",
        version="0.2.0",
        lifespan=lifespan,
        responses={
            401: {"model": ErrorResponse, "description": "Missing, wrong or revoked API key"},
            429: {"model": ErrorResponse, "description": "Rate limit exceeded"},
        },
    )
    install_error_handlers(app)
    # Added last = runs first: every response, the 413 included, gets a request ID.
    app.add_middleware(BodySizeLimitMiddleware, max_bytes=settings.max_upload_bytes)
    app.add_middleware(RequestIdMiddleware)

    @app.get("/health", response_model=Health, tags=["ops"])
    def health() -> Health:
        return Health()

    @app.post(
        "/v1/transcribe",
        response_model=TranscribeResponse,
        tags=["transcription"],
        summary="Transcribe short audio (30 s or less) and wait for the text",
        openapi_extra={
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
        },
        responses={
            400: {"model": ErrorResponse, "description": "File cannot be decoded or is empty"},
            413: {"model": ErrorResponse, "description": "Over 25 MB or over 30 s"},
            415: {"model": ErrorResponse, "description": "Format not OGG, MP3, WAV or M4A"},
            422: {"model": ErrorResponse, "description": "Missing file field"},
        },
    )
    async def transcribe(
        request: Request, api_key: Annotated[ApiKey, Depends(require_api_key)]
    ) -> TranscribeResponse:
        # The form is read here, after the key check, rather than declared as a parameter:
        # FastAPI reads declared bodies before dependencies run, so an unauthenticated
        # client could make us receive 25 MB before getting a 401.
        try:
            form = await request.form(max_files=1, max_fields=1)
        except StarletteHTTPException as exc:
            raise ApiError(422, "validation_error", str(exc.detail)) from exc
        try:
            upload = form.get("file")
            if not isinstance(upload, UploadFile):
                raise ApiError(422, "validation_error", "Form field 'file' (the audio) is missing")
            result, seconds = await run_in_threadpool(_transcribe_upload, request.app, upload)
        finally:
            await form.close()

        return TranscribeResponse(
            text=result.text,
            segments=[{"start": s.start, "end": s.end, "text": s.text} for s in result.segments],
            audio_seconds=round(seconds, 2),
            model=result.model,
        )

    return app


def require_api_key(
    request: Request, x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None
) -> ApiKey:
    """Check the X-API-Key header, then count the request against the key's rate limit."""
    if not x_api_key:
        raise ApiError(401, "unauthorized", "Missing X-API-Key header")
    with request.app.state.sessions() as session:
        key = find_active_key(session, x_api_key)
    if key is None:
        raise ApiError(401, "unauthorized", "Invalid or revoked API key")

    retry_after = request.app.state.limiter.hit(key.id, key.rate_limit_per_min)
    if retry_after is not None:
        raise ApiError(
            429,
            "rate_limited",
            f"Rate limit of {key.rate_limit_per_min} requests per minute exceeded",
            headers={"Retry-After": str(retry_after)},
        )
    return key


def _transcribe_upload(app: FastAPI, upload: UploadFile) -> tuple[TranscriptResult, float]:
    """Save, validate, convert and transcribe. Runs in a worker thread (it blocks)."""
    settings: Settings = app.state.settings
    with tempfile.TemporaryDirectory(prefix="asr-") as tmp:
        # Our own file name, never the client's (NFR security: no path from user input).
        src = Path(tmp) / "upload"
        with src.open("wb") as out:
            shutil.copyfileobj(upload.file, out, length=1024 * 1024)

        info = validate(src, max_bytes=settings.max_upload_bytes, max_seconds=MAX_SECONDS)
        if info.duration_s > settings.sync_max_seconds:
            raise ApiError(
                413,
                "file_too_large",
                f"Audio is {info.duration_s:.0f} s; /v1/transcribe accepts up to "
                f"{settings.sync_max_seconds:.0f} s",
            )
        wav = to_wav_16k_mono(src, Path(tmp) / "audio.wav")
        with app.state.model_lock:
            result = app.state.transcriber.transcribe(wav)
    return result, info.duration_s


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
