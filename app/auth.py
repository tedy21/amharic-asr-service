"""API keys and per-key rate limits (FR-6, FR-7, FR-13)."""

from __future__ import annotations

import hashlib
import logging
import secrets
import time

import redis
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import ApiKey, utcnow

log = logging.getLogger(__name__)

KEY_PREFIX = "amh_"
SHOWN_PREFIX_LEN = 12  # "amh_" + 8 random characters


def generate_key() -> str:
    """A new random key: 'amh_' + 43 URL-safe characters (256 bits)."""
    return KEY_PREFIX + secrets.token_urlsafe(32)


def hash_key(plain: str) -> str:
    # A fast hash is enough: keys are 256-bit random, so they cannot be guessed or
    # brute-forced the way passwords can. Bcrypt-style slowness would only add latency.
    return hashlib.sha256(plain.encode()).hexdigest()


def create_key(session: Session, name: str, rate_limit_per_min: int) -> tuple[ApiKey, str]:
    """Store a new key and return it with its plain text, which is never stored."""
    plain = generate_key()
    key = ApiKey(
        name=name,
        key_prefix=plain[:SHOWN_PREFIX_LEN],
        key_hash=hash_key(plain),
        rate_limit_per_min=rate_limit_per_min,
    )
    session.add(key)
    session.commit()
    return key, plain


def find_active_key(session: Session, plain: str) -> ApiKey | None:
    key = session.scalar(select(ApiKey).where(ApiKey.key_hash == hash_key(plain)))
    return key if key is not None and key.is_active else None


def list_keys(session: Session) -> list[ApiKey]:
    return list(session.scalars(select(ApiKey).order_by(ApiKey.id)))


def revoke_key(session: Session, key_id: int) -> bool:
    key = session.get(ApiKey, key_id)
    if key is None or not key.is_active:
        return False
    key.is_active = False
    key.revoked_at = utcnow()
    session.commit()
    return True


class RateLimiter:
    """Fixed one-minute window per key, counted in Redis so every API process shares it.

    A fixed window lets a client send up to 2x the limit across a window boundary.
    That is acceptable here; a sliding window is the upgrade if it ever matters.
    """

    def __init__(self, client: redis.Redis, window_s: int = 60) -> None:
        self.client = client
        self.window_s = window_s

    def hit(self, key_id: int, limit: int, now: float | None = None) -> int | None:
        """Count one request. Return None if allowed, else seconds until the window resets."""
        now = time.time() if now is None else now
        window = int(now // self.window_s)
        counter = f"ratelimit:{key_id}:{window}"
        try:
            pipe = self.client.pipeline()
            pipe.incr(counter)
            pipe.expire(counter, self.window_s * 2)
            count, _ = pipe.execute()
        except redis.RedisError as exc:
            # Fail open: a Redis outage should not take the whole API down.
            log.warning("Rate limiter unavailable, allowing request: %s", exc)
            return None
        if count <= limit:
            return None
        return max(1, int((window + 1) * self.window_s - now))
