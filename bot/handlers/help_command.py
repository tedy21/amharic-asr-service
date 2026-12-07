"""/help: how to use the bot and its limits (requirements, section 10)."""

from __future__ import annotations

from telegram import Update
from telegram.ext import ContextTypes

from bot import texts
from bot.config import BotSettings
from bot.deps import get_deps


def help_text(settings: BotSettings) -> str:
    return texts.HELP.format(
        minutes=settings.max_audio_seconds // 60, limit=settings.user_limit_per_hour
    )


async def show_help(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Works with or without consent: it processes nothing."""
    await update.effective_message.reply_text(help_text(get_deps(context).settings))
