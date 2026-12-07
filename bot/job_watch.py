"""Follow one job until it finishes. Knows the API client, not Telegram.

``watch_job`` yields the job each time something the user can see changes (its state or
its text), so the caller only edits the message when there is news. A few failed polls
in a row are tolerated: a restarting API should not cost the user their transcript.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Protocol

from bot.api_client import ApiError, JobView

# Consecutive failed polls tolerated before giving up (transient errors only).
MAX_POLL_FAILURES = 3


class JobReader(Protocol):
    async def job(self, job_id: str) -> JobView: ...


class JobTimeout(Exception):
    """The job did not finish in time. It stays on the server until retention removes it."""


async def watch_job(
    api: JobReader,
    job_id: str,
    *,
    poll_interval: float,
    timeout: float,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> AsyncIterator[JobView]:
    """Yield the job whenever its state or text changes; the last one yielded is finished."""
    deadline = clock() + timeout
    last: JobView | None = None
    failures = 0
    while True:
        try:
            job = await api.job(job_id)
            failures = 0
        except ApiError as e:
            failures += 1
            if not e.transient or failures >= MAX_POLL_FAILURES:
                raise
        else:
            if last is None or (job.state, job.text) != (last.state, last.text):
                last = job
                yield job
            if job.finished:
                return
        if clock() >= deadline:
            raise JobTimeout(job_id)
        await sleep(poll_interval)
