"""/deleteme: delete everything stored about the user (requirements, FR-10).

Destructive, so it asks first. On confirm, each job is deleted through the API (its
audio and transcript live there), then the user's row here. A job row is dropped only
after the API confirms, so if the API is down part-way, nothing is forgotten and
/deleteme can simply be sent again.

The in-memory per-user limit is kept on purpose (see bot/limits.py).
"""

from __future__ import annotations

import logging
from enum import StrEnum

from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.ext import ContextTypes

from bot import texts
from bot.api_client import ApiError
from bot.deps import BotDeps, get_deps

log = logging.getLogger(__name__)


class DeleteAction(StrEnum):
    """Callback data of the confirmation buttons."""

    CONFIRM = "deleteme:confirm"
    KEEP = "deleteme:keep"


CALLBACK_PATTERN = r"^deleteme:"

KEYBOARD = InlineKeyboardMarkup(
    [
        [
            InlineKeyboardButton(texts.BUTTON_DELETE, callback_data=DeleteAction.CONFIRM),
            InlineKeyboardButton(texts.BUTTON_KEEP, callback_data=DeleteAction.KEEP),
        ]
    ]
)


async def ask(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/deleteme: ask for confirmation, unless there is nothing to delete."""
    # A user row exists only after consent, and jobs need a user row.
    if await get_deps(context).store.has_consented(update.effective_user.id):
        await update.effective_message.reply_text(texts.DELETE_CONFIRM, reply_markup=KEYBOARD)
    else:
        await update.effective_message.reply_text(texts.NOTHING_STORED)


async def on_button(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    query = update.callback_query
    await query.answer()
    if query.data == DeleteAction.CONFIRM:
        # Replacing the message drops the buttons, so the deletion cannot start twice.
        await query.edit_message_text(texts.DELETING)
        done = await delete_user_data(get_deps(context), update.effective_user.id)
        await query.edit_message_text(texts.DELETED if done else texts.DELETE_FAILED)
    elif query.data == DeleteAction.KEEP:
        await query.edit_message_text(texts.DELETE_KEPT)


async def delete_user_data(deps: BotDeps, user_id: int) -> bool:
    """Delete the user's jobs on the server, then their rows here. False if interrupted."""
    for job_id in await deps.store.job_ids(user_id):
        try:
            await deps.api.delete_job(job_id)
        except ApiError as e:
            log.warning("Could not delete job %s: %s (HTTP %s)", job_id, e.code, e.status)
            return False
        await deps.store.forget_job(job_id)
    await deps.store.delete_user(user_id)
    log.info("Deleted a user's data on request")
    return True
