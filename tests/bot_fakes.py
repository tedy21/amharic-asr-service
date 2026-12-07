"""Stand-ins for the Telegram objects bot handlers touch. No network and no token needed.

Only the attributes the handlers use exist, so a handler that reaches for something new
fails loudly here instead of passing on a permissive mock.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

from bot.api_client import ApiError, JobState, JobView
from bot.deps import DEPS_KEY, BotDeps

USER_ID = 1001
OTHER_USER_ID = 2002


def fake_context(deps: BotDeps) -> SimpleNamespace:
    return SimpleNamespace(bot_data={DEPS_KEY: deps})


def message_update(user_id: int = USER_ID) -> SimpleNamespace:
    """A user sent a message or command. Replies land in ``effective_message.reply_text``."""
    return SimpleNamespace(
        effective_user=SimpleNamespace(id=user_id),
        effective_message=SimpleNamespace(reply_text=AsyncMock()),
        callback_query=None,
    )


def button_update(data: str, user_id: int = USER_ID) -> SimpleNamespace:
    """A user tapped an inline button with this callback data."""
    query = SimpleNamespace(
        data=data,
        answer=AsyncMock(),
        edit_message_text=AsyncMock(),
        message=SimpleNamespace(reply_text=AsyncMock()),
    )
    return SimpleNamespace(effective_user=SimpleNamespace(id=user_id), callback_query=query)


def button_labels(markup) -> list[str]:
    return [button.text for row in markup.inline_keyboard for button in row]


# --- Audio messages ------------------------------------------------------------------

CHAT_ID = 5005
AUDIO_BYTES = b"OggS fake voice note"


def sent_message(text: str) -> SimpleNamespace:
    """A message the bot sent: it can be edited and replied to."""
    message = SimpleNamespace(text=text, chat_id=CHAT_ID, reply_text=AsyncMock())

    async def edit_text(new_text: str) -> None:
        message.text = new_text

    message.edit_text = AsyncMock(side_effect=edit_text)
    return message


def voice(seconds: int = 5, size: int = 20_000, file_name: str | None = None) -> SimpleNamespace:
    file = SimpleNamespace(download_as_bytearray=AsyncMock(return_value=bytearray(AUDIO_BYTES)))
    return SimpleNamespace(
        duration=seconds, file_size=size, file_name=file_name, get_file=AsyncMock(return_value=file)
    )


def voice_update(media: SimpleNamespace | None = None, user_id: int = USER_ID, kind="voice"):
    """A user sent a voice note (or, with kind="audio", an audio file).

    The bot's placeholder reply is ``update.placeholder``; its edits land on it.
    """
    placeholder = sent_message("")
    media = media or voice()
    message = SimpleNamespace(
        chat_id=CHAT_ID,
        voice=media if kind == "voice" else None,
        audio=media if kind == "audio" else None,
        reply_text=AsyncMock(side_effect=lambda text, **_: _sent(placeholder, text)),
    )
    return SimpleNamespace(
        effective_user=SimpleNamespace(id=user_id),
        effective_message=message,
        callback_query=None,
        placeholder=placeholder,
    )


def _sent(message: SimpleNamespace, text: str) -> SimpleNamespace:
    message.text = text
    return message


def shown_texts(message: SimpleNamespace) -> list[str]:
    """Every text an edited message showed, in order."""
    return [c.args[0] for c in message.edit_text.call_args_list]


# --- The API -------------------------------------------------------------------------


class FakeApi:
    """Plays a scripted job: each poll returns the next state, the last one repeats.

    Set ``submit_error`` or put an ``ApiError`` in the script to fail at that point.
    """

    def __init__(self, script: list | None = None) -> None:
        self.script = list(script or [JobView("job-1", JobState.DONE, "ሰላም")])
        self.submitted: list[tuple[bytes, str]] = []
        self.deleted: list[str] = []
        self.submit_error: ApiError | None = None
        self.delete_errors: dict[str, ApiError] = {}
        self.closed = False

    async def submit(self, audio: bytes, filename: str) -> str:
        if self.submit_error:
            raise self.submit_error
        self.submitted.append((audio, filename))
        return "job-1"

    async def job(self, job_id: str) -> JobView:
        step = self.script.pop(0) if len(self.script) > 1 else self.script[0]
        if isinstance(step, Exception):
            raise step
        return step

    async def delete_job(self, job_id: str) -> None:
        if job_id in self.delete_errors:
            raise self.delete_errors[job_id]
        self.deleted.append(job_id)

    async def close(self) -> None:
        self.closed = True
