"""Consent flow handlers, settings and application wiring."""

from types import SimpleNamespace

import pytest
from telegram.ext import CallbackQueryHandler, CommandHandler

from bot import texts
from bot.app import build_application
from bot.config import BotSettings
from bot.deps import DEPS_KEY, get_deps
from bot.handlers import consent, deletion
from bot.handlers.consent import ConsentAction
from bot.handlers.deletion import DeleteAction
from tests.bot_fakes import USER_ID, button_labels, button_update, fake_context, message_update

# --- /start and the buttons ----------------------------------------------------------


async def test_start_shows_terms_with_three_buttons(bot_deps):
    update = message_update()
    await consent.start(update, fake_context(bot_deps))

    update.effective_message.reply_text.assert_awaited_once()
    args, kwargs = update.effective_message.reply_text.call_args
    assert args == (texts.WELCOME,)
    assert button_labels(kwargs["reply_markup"]) == [
        texts.BUTTON_TERMS,
        texts.BUTTON_PRIVACY,
        texts.BUTTON_ACCEPT,
    ]
    assert not await bot_deps.store.has_consented(USER_ID)


@pytest.mark.parametrize(
    ("action", "document"),
    [(ConsentAction.SHOW_TERMS, texts.TERMS), (ConsentAction.SHOW_PRIVACY, texts.PRIVACY)],
)
async def test_document_buttons_send_text_without_consenting(bot_deps, action, document):
    update = button_update(action)
    await consent.on_button(update, fake_context(bot_deps))

    query = update.callback_query
    query.answer.assert_awaited_once()
    query.message.reply_text.assert_awaited_once_with(document)
    query.edit_message_text.assert_not_awaited()
    assert not await bot_deps.store.has_consented(USER_ID)


async def test_accept_records_consent_and_removes_buttons(bot_deps):
    update = button_update(ConsentAction.ACCEPT)
    await consent.on_button(update, fake_context(bot_deps))

    assert await bot_deps.store.has_consented(USER_ID)
    update.callback_query.answer.assert_awaited_once()
    update.callback_query.edit_message_text.assert_awaited_once_with(texts.ACCEPTED)


async def test_start_after_accepting(bot_deps):
    await bot_deps.store.accept_terms(USER_ID)
    update = message_update()
    await consent.start(update, fake_context(bot_deps))
    update.effective_message.reply_text.assert_awaited_once_with(texts.ALREADY_ACCEPTED)


async def test_unknown_button_is_answered_and_ignored(bot_deps):
    update = button_update("consent:something-else")
    await consent.on_button(update, fake_context(bot_deps))

    update.callback_query.answer.assert_awaited_once()
    update.callback_query.message.reply_text.assert_not_awaited()
    assert not await bot_deps.store.has_consented(USER_ID)


# --- The gate used by audio handlers -------------------------------------------------


async def test_require_consent_blocks_and_shows_terms(bot_deps):
    update = message_update()
    assert await consent.require_consent(update, fake_context(bot_deps)) is False
    update.effective_message.reply_text.assert_awaited_once_with(
        texts.NEEDS_CONSENT, reply_markup=consent.KEYBOARD
    )


async def test_require_consent_passes_after_accepting(bot_deps):
    await bot_deps.store.accept_terms(USER_ID)
    update = message_update()
    assert await consent.require_consent(update, fake_context(bot_deps)) is True
    update.effective_message.reply_text.assert_not_awaited()


# --- Settings and wiring -------------------------------------------------------------


def test_settings_from_env(monkeypatch, tmp_path):
    monkeypatch.setenv("TELEGRAM_TOKEN", "123:abc")
    monkeypatch.setenv("API_KEY", "amh_x")
    monkeypatch.setenv("BOT_DB_PATH", str(tmp_path / "b.sqlite3"))
    monkeypatch.setenv("USER_LIMIT_PER_HOUR", "3")
    monkeypatch.setenv("POLL_INTERVAL_SECONDS", "0.5")

    settings = BotSettings.from_env()

    assert settings.telegram_token == "123:abc"
    assert settings.api_key == "amh_x"
    assert settings.bot_db_path == tmp_path / "b.sqlite3"
    assert settings.user_limit_per_hour == 3
    assert settings.poll_interval_seconds == 0.5
    settings.check()


def test_settings_parse_booleans_and_refuse_bad_numbers():
    from bot.config import parse_env_value

    assert parse_env_value(bool, "x", "false") is False
    assert parse_env_value(bool, "x", "Yes") is True
    with pytest.raises(SystemExit, match="POLL_INTERVAL_SECONDS must be a float"):
        parse_env_value(float, "poll_interval_seconds", "fast")
    with pytest.raises(SystemExit, match="X must be true or false"):
        parse_env_value(bool, "x", "maybe")


@pytest.mark.parametrize(
    ("url", "ok"),
    [
        ("https://asr.example.com", True),
        ("http://localhost:8000", True),
        ("http://127.0.0.1:8000", True),
        ("http://api:8000", True),  # docker-compose service name
        ("http://asr.example.com", False),  # key and audio in clear over the internet
        ("http://10.0.0.5:8000", False),  # an IP could be anywhere: use https or a name
        ("ftp://api", False),
    ],
)
def test_api_url_must_be_https_unless_internal(url, ok):
    settings = BotSettings(telegram_token="t", api_key="k", api_url=url)
    if ok:
        settings.check()
    else:
        with pytest.raises(SystemExit, match="API_URL must use https"):
            settings.check()


def test_settings_check_names_missing_values():
    with pytest.raises(SystemExit, match="TELEGRAM_TOKEN, API_KEY"):
        BotSettings().check()


def test_get_deps_explains_a_missing_setup():
    with pytest.raises(RuntimeError, match="build_application"):
        get_deps(SimpleNamespace(bot_data={}))


def test_routes_start_and_consent_buttons(bot_settings):
    app = build_application(bot_settings)
    registered = [h for group in app.handlers.values() for h in group]

    commands = {c for h in registered if isinstance(h, CommandHandler) for c in h.commands}
    assert commands == {"start", "help", "deleteme"}
    buttons = {h.callback: h.pattern for h in registered if isinstance(h, CallbackQueryHandler)}
    assert buttons[consent.on_button].match(ConsentAction.ACCEPT)
    # Each button handler only sees its own buttons.
    assert not buttons[consent.on_button].match(DeleteAction.CONFIRM)
    assert not buttons[deletion.on_button].match(ConsentAction.ACCEPT)


async def test_lifecycle_opens_and_closes_the_store(bot_settings):
    app = build_application(bot_settings)
    await app.post_init(app)
    store = app.bot_data[DEPS_KEY].store
    await store.accept_terms(USER_ID)
    await app.post_shutdown(app)

    # The file outlives the process: consent is still there after a restart.
    app = build_application(bot_settings)
    await app.post_init(app)
    assert await app.bot_data[DEPS_KEY].store.has_consented(USER_ID)
    await app.post_shutdown(app)
