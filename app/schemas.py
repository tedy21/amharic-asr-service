"""Response bodies. FastAPI uses these for validation and the /docs page."""

from __future__ import annotations

from datetime import UTC, datetime

from pydantic import BaseModel, field_serializer


class Health(BaseModel):
    status: str = "ok"


class SegmentOut(BaseModel):
    start: float
    end: float
    text: str


class Transcript(BaseModel):
    text: str
    segments: list[SegmentOut]


class TranscribeResponse(Transcript):
    audio_seconds: float
    model: str | None


class JobCreated(BaseModel):
    job_id: str
    status: str


class JobOut(BaseModel):
    job_id: str
    status: str  # queued, running, done, failed or expired
    audio_seconds: float
    attempts: int
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    result: Transcript | None = None  # when done
    partial: Transcript | None = None  # while running: the chunks finished so far
    model: str | None = None
    error: str | None = None

    @field_serializer("created_at", "started_at", "finished_at")
    def _utc(self, value: datetime | None) -> str | None:
        # Stored as naive UTC; say so explicitly in the output.
        return value.replace(tzinfo=UTC).isoformat() if value else None


class Usage(BaseModel):
    jobs_completed: int
    audio_seconds: float


class ErrorDetail(BaseModel):
    code: str
    message: str


class ErrorResponse(BaseModel):
    error: ErrorDetail
