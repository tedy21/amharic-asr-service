"""What handlers depend on, as one typed object instead of loose bot_data keys.

Handlers call ``get_deps(context)``; tests build a ``BotDeps`` with fakes. New shared
services are added here as fields.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from telegram.ext import ContextTypes

from bot.api_client import TranscriptionApi
from bot.config import BotSettings
from bot.limits import UserRateLimiter
from bot.store import BotStore
from bot.throttle import EditThrottle

DEPS_KEY = "deps"


@dataclass(frozen=True)
class BotDeps:
    settings: BotSettings
    store: BotStore
    api: TranscriptionApi
    # One per bot: edit pacing is per chat, across all of that chat's jobs.
    throttle: EditThrottle
    # In memory, so /deleteme cannot reset it (see bot/limits.py).
    limiter: UserRateLimiter


def get_deps(context: ContextTypes.DEFAULT_TYPE) -> BotDeps:
    return deps_from(context.bot_data)


def deps_from(bot_data: Mapping[str, Any]) -> BotDeps:
    try:
        return bot_data[DEPS_KEY]
    except KeyError:
        raise RuntimeError("BotDeps missing: build the bot with build_application()") from None
