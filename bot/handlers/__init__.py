"""All Telegram routing in one place. One module per feature; this file only wires them."""

from __future__ import annotations

from telegram.ext import Application, CallbackQueryHandler, CommandHandler, MessageHandler, filters

from bot.handlers import consent, deletion, help_command, transcribe

AUDIO = filters.VOICE | filters.AUDIO


def register(app: Application) -> None:
    app.add_handler(CommandHandler("start", consent.start))
    app.add_handler(CallbackQueryHandler(consent.on_button, pattern=consent.CALLBACK_PATTERN))
    app.add_handler(CommandHandler("help", help_command.show_help))
    app.add_handler(CommandHandler("deleteme", deletion.ask))
    app.add_handler(CallbackQueryHandler(deletion.on_button, pattern=deletion.CALLBACK_PATTERN))
    # block=False: a job is followed for minutes, and other updates must not wait for it.
    app.add_handler(MessageHandler(AUDIO, transcribe.on_audio, block=False))
