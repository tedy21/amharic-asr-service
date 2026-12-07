"""Start the Telegram bot (long polling).

    TELEGRAM_TOKEN=... API_KEY=amh_... uv run python -m bot.main

The bot is a client of the API: it never loads the model or touches the API's database.
Run one instance per token: Telegram gives each update to a single poller.
"""

from __future__ import annotations

import logging

from bot.app import build_application
from bot.config import BotSettings


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    # httpx logs every request URL at INFO, and Telegram URLs contain the bot token.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    # aiosqlite logs each SQL statement with its parameters (Telegram user IDs) at DEBUG.
    logging.getLogger("aiosqlite").setLevel(logging.WARNING)
    settings = BotSettings.from_env()
    settings.check()
    build_application(settings).run_polling()


if __name__ == "__main__":
    main()
