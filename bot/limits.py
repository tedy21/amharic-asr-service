"""Per-user limit on voice notes: at most N per rolling hour (requirements, FR-15).

Kept in memory on purpose, separate from the store:
- /deleteme empties the store, so a count kept there would let a user reset their limit
  by deleting and accepting again. This count survives /deleteme.
- Nothing about a deleted user stays on disk: only the times of their recent notes,
  in memory, and only for the length of the window.
A restart resets the counts. Users cannot trigger one, and the API key's own rate limit
still caps the bot as a whole.
"""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable

# Above this many tracked users, forget those with no notes left in the window.
_PRUNE_AT = 4096


class UserRateLimiter:
    def __init__(
        self,
        limit: int,
        window_seconds: float = 3600.0,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._limit = limit
        self._window = window_seconds
        self._clock = clock
        self._times: dict[int, deque[float]] = {}

    def try_acquire(self, user_id: int) -> float | None:
        """Count one voice note. Returns None if allowed, else seconds until one is.

        No await inside, so two notes arriving together cannot both take the last slot.
        """
        now = self._clock()
        times = self._times.setdefault(user_id, deque())
        while times and times[0] <= now - self._window:
            times.popleft()
        if len(times) >= self._limit:
            return times[0] + self._window - now
        times.append(now)
        if len(self._times) > _PRUNE_AT:
            self._prune(now)
        return None

    def _prune(self, now: float) -> None:
        cutoff = now - self._window
        self._times = {u: t for u, t in self._times.items() if t and t[-1] > cutoff}
