"""Per-chat pacing for message edits (requirements, sections 10 and 14).

Telegram rejects bursts of edits in one chat with a RetryAfter error. Every edit in a
chat first awaits ``EditThrottle.wait``, which hands out time slots at least ``interval``
apart. Slots are shared by all jobs in the chat, so two voice notes sent together still
produce at most one edit per interval. Chats never wait on each other.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable

# Above this many tracked chats, forget those whose slots have passed.
_PRUNE_AT = 1024


class EditThrottle:
    def __init__(
        self,
        interval: float = 1.0,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._interval = interval
        self._clock = clock
        self._sleep = sleep
        self._next_slot: dict[int, float] = {}

    async def wait(self, chat_id: int) -> None:
        """Return when this chat may make its next edit."""
        now = self._clock()
        # Reserve the slot before sleeping, so concurrent callers queue up behind it.
        slot = max(now, self._next_slot.get(chat_id, now))
        self._next_slot[chat_id] = slot + self._interval
        if len(self._next_slot) > _PRUNE_AT:
            self._prune(now)
        if slot > now:
            await self._sleep(slot - now)

    def back_off(self, chat_id: int, seconds: float) -> None:
        """Telegram asked this chat to wait (RetryAfter): push its next slot back."""
        later = self._clock() + seconds
        self._next_slot[chat_id] = max(self._next_slot.get(chat_id, later), later)

    def _prune(self, now: float) -> None:
        self._next_slot = {chat: t for chat, t in self._next_slot.items() if t > now}
