"""Bot settings, from environment variables like the API's (no secrets in code)."""

from __future__ import annotations

import os
from dataclasses import dataclass, fields
from pathlib import Path


@dataclass(frozen=True)
class BotSettings:
    telegram_token: str = ""
    # The bot is a client of the API: one key shared by all bot users.
    api_url: str = "http://localhost:8000"
    api_key: str = ""
    # The bot's own store. Never the API's database.
    bot_db_path: Path = Path("data/bot.sqlite3")
    # Voice notes per Telegram user per hour (FR-15).
    user_limit_per_hour: int = 10
    # The API's own limit; checked here too so long notes are refused before downloading.
    max_audio_seconds: int = 300
    # How often a running job is polled, and how long to wait for it in total.
    poll_interval_seconds: float = 1.0
    job_wait_seconds: int = 900
    # At most one message edit per chat per interval (requirements, section 10).
    edit_interval_seconds: float = 1.0

    @classmethod
    def from_env(cls) -> BotSettings:
        """Every field can be set by its upper-case name, e.g. TELEGRAM_TOKEN=..."""
        values = {}
        for f in fields(cls):
            raw = os.environ.get(f.name.upper())
            if raw is not None:
                values[f.name] = type(f.default)(raw)
        return cls(**values)

    def check(self) -> None:
        missing = [n for n in ("telegram_token", "api_key") if not getattr(self, n)]
        if missing:
            raise SystemExit(f"Set {', '.join(m.upper() for m in missing)} to run the bot.")
