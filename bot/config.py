"""Bot settings, from environment variables like the API's (no secrets in code)."""

from __future__ import annotations

import os
from dataclasses import dataclass, fields
from pathlib import Path
from urllib.parse import urlsplit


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
                values[f.name] = parse_env_value(type(f.default), f.name, raw)
        return cls(**values)

    def check(self) -> None:
        missing = [n for n in ("telegram_token", "api_key") if not getattr(self, n)]
        if missing:
            raise SystemExit(f"Set {', '.join(m.upper() for m in missing)} to run the bot.")
        if not is_safe_api_url(self.api_url):
            raise SystemExit(
                "API_URL must use https unless it is a local or internal host, "
                f"got {self.api_url!r}"
            )


def is_safe_api_url(url: str) -> bool:
    """The API key and the users' audio travel to API_URL. Plain http is allowed only
    where traffic never crosses the internet: localhost, or an internal host name
    without dots (a docker-compose service such as "api")."""
    parts = urlsplit(url)
    if parts.scheme == "https":
        return True
    host = parts.hostname or ""
    return parts.scheme == "http" and (
        host in ("localhost", "::1") or host.startswith("127.") or (host != "" and "." not in host)
    )


# Same rules as app/config.py, kept separate on purpose: the bot must not import app/.
_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}


def parse_env_value(kind: type, name: str, raw: str) -> object:
    """Convert an environment string to the field's type; booleans parsed explicitly."""
    if kind is bool:
        if raw.strip().lower() in _TRUE:
            return True
        if raw.strip().lower() in _FALSE:
            return False
        raise SystemExit(f"{name.upper()} must be true or false, got {raw!r}")
    try:
        return kind(raw)
    except ValueError:
        raise SystemExit(f"{name.upper()} must be a {kind.__name__}, got {raw!r}") from None
