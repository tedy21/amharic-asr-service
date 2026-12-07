"""Consent flow (requirements, section 10).

/start shows the terms with three buttons. Nothing processes audio until the user taps
"I accept"; other handlers call ``require_consent`` first.
"""

from __future__ import annotations

from enum import StrEnum

from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.ext import ContextTypes

from bot import texts
from bot.deps import get_deps


class ConsentAction(StrEnum):
    """Callback data of the consent buttons."""

    SHOW_TERMS = "consent:terms"
    SHOW_PRIVACY = "consent:privacy"
    ACCEPT = "consent:accept"


CALLBACK_PATTERN = r"^consent:"

KEYBOARD = InlineKeyboardMarkup(
    [
        [
            InlineKeyboardButton(texts.BUTTON_TERMS, callback_data=ConsentAction.SHOW_TERMS),
            InlineKeyboardButton(texts.BUTTON_PRIVACY, callback_data=ConsentAction.SHOW_PRIVACY),
        ],
        [InlineKeyboardButton(texts.BUTTON_ACCEPT, callback_data=ConsentAction.ACCEPT)],
    ]
)

_DOCUMENTS = {ConsentAction.SHOW_TERMS: texts.TERMS, ConsentAction.SHOW_PRIVACY: texts.PRIVACY}


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/start: show the terms, or confirm the user already accepted them."""
    store = get_deps(context).store
    if await store.has_consented(update.effective_user.id):
        await update.effective_message.reply_text(texts.ALREADY_ACCEPTED)
    else:
        await update.effective_message.reply_text(texts.WELCOME, reply_markup=KEYBOARD)


async def on_button(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """One of the consent buttons was tapped."""
    query = update.callback_query
    # Always answer, or the button keeps spinning in the user's app.
    await query.answer()

    if query.data == ConsentAction.ACCEPT:
        await get_deps(context).store.accept_terms(update.effective_user.id)
        # Replacing the message drops its buttons, so it cannot be tapped again.
        await query.edit_message_text(texts.ACCEPTED)
    elif document := _DOCUMENTS.get(query.data):
        # A new message, so the buttons above stay in view.
        await query.message.reply_text(document)


async def require_consent(update: Update, context: ContextTypes.DEFAULT_TYPE) -> bool:
    """Gate for anything that processes audio. Shows the terms and returns False if needed."""
    if await get_deps(context).store.has_consented(update.effective_user.id):
        return True
    await update.effective_message.reply_text(texts.NEEDS_CONSENT, reply_markup=KEYBOARD)
    return False
