"""FastAPI dependencies: who is calling (API key) and whether they are over their limit."""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, Header, Request

from app.auth import find_active_key
from app.errors import ApiError
from app.models import ApiKey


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
