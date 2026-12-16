"""Telegram bot glue for the Mini App: hooks, menu button, prompts and commands."""

from __future__ import annotations

import asyncio
import hashlib
import logging
from collections.abc import Iterator
from pathlib import Path
from typing import cast
from unittest.mock import MagicMock, create_autospec

import pytest

from blacki.container import AppContainer
from blacki.features.gmail.config import GmailConfig
from blacki.features.gmail.oauth import GmailOAuthService
from blacki.features.health.config import GoogleHealthConfig
from blacki.features.health.service import GoogleHealthService
from blacki.features.wiki.storage import WikiStore
from blacki.runtime.adk import AdkRuntime
from blacki.surfaces.miniapp.freshness import SourceSettings
from blacki.surfaces.miniapp.service import hooks
from blacki.surfaces.telegram import TelegramConfig
from blacki.surfaces.telegram.access import TelegramAccessStorage
from blacki.surfaces.telegram.api import TelegramApiClient
from blacki.surfaces.telegram.bot import TelegramBot
from blacki.surfaces.telegram.tasks import Tasks
from blacki.surfaces.telegram.types import ChatType, Message

LAUNCH_URL = "https://app.example.test/miniapp/"
ACCESS_CODE = "open-sesame"


@pytest.fixture(autouse=True)
def restore_miniapp_hooks() -> Iterator[None]:
    orig_auth, orig_prompt, orig_id = (
        hooks.authorize,
        hooks.send_prompt,
        hooks.control_bot_id,
    )
    original_sources = hooks.source_settings
    yield
    hooks.authorize, hooks.send_prompt, hooks.control_bot_id = (
        orig_auth,
        orig_prompt,
        orig_id,
    )
    hooks.source_settings = original_sources


def _message(chat_id: int = 42, command: str = "/app") -> Message:
    return Message.model_validate(
        {
            "message_id": 1,
            "date": "2026-08-16T00:00:00Z",
            "chat": {"id": chat_id, "type": ChatType.PRIVATE.value},
            "from": {"id": chat_id, "first_name": "Test", "is_bot": False},
            "text": command,
        }
    )


def _bot(
    *,
    access_code: str | None = None,
    access_storage: TelegramAccessStorage | None = None,
    runtime: MagicMock | None = None,
) -> tuple[TelegramBot, MagicMock]:
    cfg: dict[str, object] = {
        "TELEGRAM_ENABLED": True,
        "TELEGRAM_BOT_TOKEN": "123:test-token",
    }
    if access_code is not None:
        cfg["TELEGRAM_ACCESS_CODE"] = access_code
    rt = runtime or create_autospec(AdkRuntime, instance=True, spec_set=True)
    bot = TelegramBot(
        TelegramConfig.model_validate(cfg),
        cast(AdkRuntime, rt),
        access_storage=access_storage,
    )
    api = create_autospec(TelegramApiClient, instance=True, spec_set=True)
    bot._api = api
    return bot, api


async def _drain(bot: TelegramBot) -> None:
    while bot._background_tasks:
        await asyncio.gather(*list(bot._background_tasks), return_exceptions=True)
        await asyncio.sleep(0)


async def test_source_settings_follow_the_running_bot(tmp_path: Path) -> None:
    bot, _ = _bot()
    db = await AppContainer.create(tmp_path / "app.db")
    bot.google_health_service = GoogleHealthService(
        GoogleHealthConfig("id", "hidden", "", "", sync_interval_hours=5),
        db.google_health_storage,
    )
    bot.gmail_oauth_service = GmailOAuthService(
        GmailConfig("id", "hidden", "", ""), db.gmail_storage
    )
    bot.wiki_store = WikiStore(tmp_path / "wiki.db")
    try:
        bot.attach_miniapp(None)
        assert hooks.source_settings == SourceSettings(5, True, bot.wiki_store.path)
    finally:
        await bot.google_health_service.close()
        await bot.gmail_oauth_service.close()
        await db.close()


async def test_control_center_uses_active_bot_scope(tmp_path: Path) -> None:
    bot, _ = _bot()
    container = await AppContainer.create(tmp_path / "control.db")
    try:
        bot._tasks = Tasks(container.conn, container.lock)
        bot.attach_miniapp(None)
        assert hooks.control_bot_id == bot._bot_id
        bot._tasks = None
        bot.attach_miniapp(None)
        assert hooks.control_bot_id is None
    finally:
        await container.close()


async def test_attach_and_menu_button(caplog: pytest.LogCaptureFixture) -> None:
    bot, api = _bot()
    bot.attach_miniapp(None)
    await _drain(bot)
    assert hooks.authorize == bot.miniapp_user_authorized
    assert hooks.send_prompt == bot.submit_miniapp_prompt
    assert hooks.source_settings == SourceSettings()
    api.set_chat_menu_button.assert_not_awaited()

    bot.attach_miniapp(LAUNCH_URL)
    await _drain(bot)
    api.set_chat_menu_button.assert_awaited_once_with(
        menu_button={
            "type": "web_app",
            "text": "Open app",
            "web_app": {"url": LAUNCH_URL},
        }
    )
    assert bot._miniapp_url == LAUNCH_URL

    api.set_chat_menu_button.side_effect = RuntimeError("Telegram refused")
    with caplog.at_level(logging.ERROR):
        bot.attach_miniapp(LAUNCH_URL)
        await _drain(bot)
    assert "Could not set the Mini App menu button" in caplog.text


async def test_access_checks(caplog: pytest.LogCaptureFixture) -> None:
    storage = create_autospec(TelegramAccessStorage, instance=True, spec_set=True)
    bot, _ = _bot(access_storage=storage)
    assert await bot.miniapp_user_authorized(42) is True
    storage.is_authorized.assert_not_awaited()

    fp = hashlib.sha256(ACCESS_CODE.encode()).hexdigest()
    for allowed in (True, False):
        storage.is_authorized.reset_mock()
        storage.is_authorized.return_value = allowed
        bot2, _ = _bot(access_code=ACCESS_CODE, access_storage=storage)
        assert await bot2.miniapp_user_authorized(42) is allowed
        storage.is_authorized.assert_awaited_once_with(42, fp)

    storage.is_authorized.side_effect = RuntimeError("database locked")
    bot3, _ = _bot(access_code=ACCESS_CODE, access_storage=storage)
    with caplog.at_level(logging.ERROR):
        assert await bot3.miniapp_user_authorized(42) is False
    assert "Mini App access check failed closed" in caplog.text


async def test_submit_prompt_success_failure_and_cancel(
    caplog: pytest.LogCaptureFixture,
) -> None:
    runtime = create_autospec(AdkRuntime, instance=True, spec_set=True)
    runtime.run_user_turn.return_value = "Here is the answer"
    bot, api = _bot(runtime=runtime)
    await bot.submit_miniapp_prompt(42, "plan my week")
    await _drain(bot)
    api.send_message.assert_any_await(chat_id=42, text="From the app: plan my week")
    kw = runtime.run_user_turn.call_args.kwargs
    assert kw["message_text"].endswith("plan my week")
    assert "Sent from the Blacki Mini App" in kw["message_text"]
    assert kw["state"]["temp:origin"] == "miniapp"
    assert any(
        "Here is the answer" in c.kwargs.get("text", "")
        for c in api.send_message.await_args_list
    )

    runtime.run_user_turn.side_effect = RuntimeError("model unavailable")
    with caplog.at_level(logging.ERROR):
        await bot.submit_miniapp_prompt(42, "hello")
        await _drain(bot)
    assert "Mini App prompt turn failed" in caplog.text

    caplog.clear()
    runtime.run_user_turn.side_effect = asyncio.CancelledError()
    with caplog.at_level(logging.INFO):
        await bot.submit_miniapp_prompt(42, "hello")
        await _drain(bot)
    assert "Mini App prompt superseded by a newer message" in caplog.text
    assert "Mini App prompt turn failed" not in caplog.text


async def test_app_command_and_menu_registration() -> None:
    bot, api = _bot()
    await bot._handle_command(_message(), "/app")
    assert "isn't set up yet" in api.send_message.call_args.kwargs["text"]

    bot.attach_miniapp(LAUNCH_URL)
    await _drain(bot)
    await bot._handle_command(_message(), "/app")
    kw = api.send_message.call_args.kwargs
    btn = kw["reply_markup"].inline_keyboard[0][0]
    assert (kw["chat_id"], btn.text, btn.web_app.url) == (42, "Open app", LAUNCH_URL)

    await bot._register_commands()
    assert "app" in {c.command for c in api.set_my_commands.call_args.args[0]}
