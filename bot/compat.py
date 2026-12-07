"""Shims for python-telegram-bot changes between versions."""

from __future__ import annotations

from datetime import timedelta


def to_seconds(value: int | float | timedelta) -> float:
    """Durations (``Voice.duration``, ``RetryAfter.retry_after``) are moving from int to
    timedelta in python-telegram-bot; accept both."""
    if isinstance(value, timedelta):
        return value.total_seconds()
    return float(value)
