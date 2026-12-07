"""A bot message that grows as the transcript arrives (requirements, section 10, step 4).

Progress edits are best effort: one that Telegram refuses for flooding is skipped,
since the next poll brings newer text anyway. The final text must arrive, so ``finish``
waits out a flood limit once and retries. Texts longer than Telegram's limit are shown
by their tail while running and split over several messages at the end.
"""

from __future__ import annotations

import asyncio

from telegram import Message
from telegram.constants import MessageLimit
from telegram.error import BadRequest, RetryAfter

from bot.compat import to_seconds
from bot.throttle import EditThrottle

MAX_CHARS = MessageLimit.MAX_TEXT_LENGTH
ELLIPSIS = "…"


class LiveMessage:
    def __init__(self, message: Message, throttle: EditThrottle) -> None:
        self._message = message
        self._throttle = throttle
        self._shown = message.text

    @classmethod
    async def reply_to(cls, message: Message, text: str, throttle: EditThrottle) -> LiveMessage:
        """Post the placeholder as a reply, and return it as a live message."""
        return cls(await message.reply_text(text), throttle)

    @property
    def _chat_id(self) -> int:
        return self._message.chat_id

    async def update(self, text: str, *, partial: bool = True) -> None:
        """Progress update. ``partial`` text is marked as unfinished; a status line is not."""
        if partial:
            text = progress_view(text)
        if text == self._shown:
            return
        await self._throttle.wait(self._chat_id)
        try:
            await self._edit(text)
        except RetryAfter as e:
            self._throttle.back_off(self._chat_id, to_seconds(e.retry_after))

    async def finish(self, text: str) -> None:
        """Final text. Edits the message, and sends any overflow as further messages."""
        first, *rest = split_text(text)
        if first != self._shown:
            await self._throttle.wait(self._chat_id)
            try:
                await self._edit(first)
            except RetryAfter as e:
                delay = to_seconds(e.retry_after)
                self._throttle.back_off(self._chat_id, delay)
                await asyncio.sleep(delay)
                await self._edit(first)
        for part in rest:
            await self._throttle.wait(self._chat_id)
            await self._message.reply_text(part)

    async def _edit(self, text: str) -> None:
        try:
            await self._message.edit_text(text)
        except BadRequest as e:
            # Same text as shown: harmless (say, the user's app edited nothing).
            if "not modified" not in str(e).lower():
                raise
        self._shown = text


def progress_view(text: str) -> str:
    """Text plus a trailing ellipsis; the newest part if it is too long for one message."""
    view = f"{text} {ELLIPSIS}" if text else ELLIPSIS
    if len(view) <= MAX_CHARS:
        return view
    return ELLIPSIS + view[-(MAX_CHARS - len(ELLIPSIS)) :]


def split_text(text: str, limit: int = MAX_CHARS) -> list[str]:
    """Split into messages of at most ``limit`` characters, between words where possible."""
    parts: list[str] = []
    rest = text.strip()
    while len(rest) > limit:
        cut = rest.rfind(" ", 0, limit + 1)
        if cut <= 0:
            cut = limit  # One very long "word": split inside it.
        parts.append(rest[:cut].rstrip())
        rest = rest[cut:].lstrip()
    parts.append(rest)
    return parts
