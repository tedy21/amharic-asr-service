"""Builds the bot: settings in, a ready Application out.

Resources that need the event loop (the store and the API client) are opened in
post_init and closed in post_shutdown, so they live exactly as long as the bot runs.
"""

from __future__ import annotations

from telegram.ext import Application

from bot import handlers
from bot.api_client import AsrApiClient
from bot.config import BotSettings
from bot.deps import DEPS_KEY, BotDeps, deps_from
from bot.limits import UserRateLimiter
from bot.store import BotStore
from bot.throttle import EditThrottle


def build_application(settings: BotSettings) -> Application:
    async def open_resources(app: Application) -> None:
        store = await BotStore.open(settings.bot_db_path)
        app.bot_data[DEPS_KEY] = BotDeps(
            settings=settings,
            store=store,
            api=AsrApiClient.create(settings.api_url, settings.api_key),
            throttle=EditThrottle(settings.edit_interval_seconds),
            limiter=UserRateLimiter(settings.user_limit_per_hour),
        )

    async def close_resources(app: Application) -> None:
        if DEPS_KEY in app.bot_data:
            deps = deps_from(app.bot_data)
            await deps.api.close()
            await deps.store.close()

    app = (
        Application.builder()
        .token(settings.telegram_token)
        .post_init(open_resources)
        .post_shutdown(close_resources)
        .build()
    )
    handlers.register(app)
    return app
