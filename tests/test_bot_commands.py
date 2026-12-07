"""/help and /deleteme."""

import dataclasses

from bot import texts
from bot.api_client import ApiError
from bot.handlers import deletion, help_command
from bot.handlers.deletion import DeleteAction
from tests.bot_fakes import (
    OTHER_USER_ID,
    USER_ID,
    button_labels,
    button_update,
    fake_context,
    message_update,
)

# --- /help -------------------------------------------------------------------------------


async def test_help_states_the_limits_from_settings(bot_deps):
    deps = dataclasses.replace(
        bot_deps,
        settings=dataclasses.replace(
            bot_deps.settings, max_audio_seconds=120, user_limit_per_hour=4
        ),
    )
    update = message_update()

    await help_command.show_help(update, fake_context(deps))

    (shown,) = update.effective_message.reply_text.call_args.args
    assert "up to 2 minutes per voice note, 4 voice notes per hour" in shown
    assert "/deleteme" in shown


# --- /deleteme: asking -----------------------------------------------------------------------


async def test_deleteme_asks_before_deleting(bot_deps):
    await bot_deps.store.accept_terms(USER_ID)
    update = message_update()

    await deletion.ask(update, fake_context(bot_deps))

    args, kwargs = update.effective_message.reply_text.call_args
    assert args == (texts.DELETE_CONFIRM,)
    assert button_labels(kwargs["reply_markup"]) == [texts.BUTTON_DELETE, texts.BUTTON_KEEP]
    assert await bot_deps.store.has_consented(USER_ID)


async def test_deleteme_with_nothing_stored(bot_deps):
    update = message_update()
    await deletion.ask(update, fake_context(bot_deps))
    update.effective_message.reply_text.assert_awaited_once_with(texts.NOTHING_STORED)


async def test_cancel_keeps_everything(bot_deps):
    await bot_deps.store.accept_terms(USER_ID)
    update = button_update(DeleteAction.KEEP)

    await deletion.on_button(update, fake_context(bot_deps))

    update.callback_query.answer.assert_awaited_once()
    update.callback_query.edit_message_text.assert_awaited_once_with(texts.DELETE_KEPT)
    assert await bot_deps.store.has_consented(USER_ID)


# --- /deleteme: deleting ---------------------------------------------------------------------


async def test_confirm_deletes_jobs_on_the_server_then_the_user(bot_deps, fake_api):
    store = bot_deps.store
    for user in (USER_ID, OTHER_USER_ID):
        await store.accept_terms(user)
    await store.add_job(USER_ID, "a")
    await store.add_job(USER_ID, "b")
    await store.add_job(OTHER_USER_ID, "c")
    update = button_update(DeleteAction.CONFIRM)

    await deletion.on_button(update, fake_context(bot_deps))

    assert fake_api.deleted == ["a", "b"]
    assert not await store.has_consented(USER_ID)
    assert await store.job_ids(USER_ID) == []
    assert await store.job_ids(OTHER_USER_ID) == ["c"]  # Nobody else's data.
    shown = [c.args[0] for c in update.callback_query.edit_message_text.call_args_list]
    assert shown == [texts.DELETING, texts.DELETED]


async def test_api_down_midway_keeps_what_is_left_for_a_retry(bot_deps, fake_api):
    store = bot_deps.store
    await store.accept_terms(USER_ID)
    for job_id in ("a", "b", "c"):
        await store.add_job(USER_ID, job_id)
    fake_api.delete_errors["b"] = ApiError("unavailable", "ConnectError")
    update = button_update(DeleteAction.CONFIRM)

    await deletion.on_button(update, fake_context(bot_deps))

    update.callback_query.edit_message_text.assert_awaited_with(texts.DELETE_FAILED)
    assert await store.job_ids(USER_ID) == ["b", "c"]  # "a" is gone on both sides.
    assert await store.has_consented(USER_ID)

    # The API is back: sending /deleteme again finishes the job.
    del fake_api.delete_errors["b"]
    await deletion.on_button(button_update(DeleteAction.CONFIRM), fake_context(bot_deps))
    assert fake_api.deleted == ["a", "b", "c"]
    assert not await store.has_consented(USER_ID)


async def test_deleteme_removes_the_job_from_the_real_api(bot_deps, asr_api, tone):
    deps = dataclasses.replace(bot_deps, api=asr_api)
    await deps.store.accept_terms(USER_ID)
    job_id = await asr_api.submit(tone().read_bytes(), "voice.ogg")
    await deps.store.add_job(USER_ID, job_id)

    assert await deletion.delete_user_data(deps, USER_ID) is True

    try:
        await asr_api.job(job_id)
    except ApiError as e:
        assert e.code == "job_not_found"
    else:
        raise AssertionError("the job should be gone from the API")


async def test_unknown_delete_button_is_answered_and_ignored(bot_deps):
    await bot_deps.store.accept_terms(USER_ID)
    update = button_update("deleteme:other")
    await deletion.on_button(update, fake_context(bot_deps))
    update.callback_query.answer.assert_awaited_once()
    update.callback_query.edit_message_text.assert_not_awaited()
    assert await bot_deps.store.has_consented(USER_ID)
