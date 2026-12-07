"""Telegram command and callback tests for the Gmail API connector."""

from __future__ import annotations

from typing import cast
from unittest.mock import AsyncMock, MagicMock, create_autospec, patch

import pytest

from blacki.features.gmail import (
    GmailAlreadyConnectedError,
    GmailCredentialError,
    GmailOAuthService,
)
from blacki.runtime.adk import AdkRuntime
from blacki.surfaces.telegram import TelegramConfig
from blacki.surfaces.telegram.api import TelegramApiClient
from blacki.surfaces.telegram.bot import TelegramBot
from blacki.surfaces.telegram.types import CallbackQuery, ChatType, Message


def _config() -> TelegramConfig:
    return TelegramConfig.model_validate(
        {"TELEGRAM_ENABLED": True, "TELEGRAM_BOT_TOKEN": "123:test-token"}
    )


def _message(
    chat_id: int = 42,
    chat_type: ChatType = ChatType.PRIVATE,
    command: str = "/connect_gmail",
) -> Message:
    return Message.model_validate(
        {
            "message_id": 1,
            "date": "2026-08-16T00:00:00Z",
            "chat": {"id": chat_id, "type": chat_type.value},
            "from": {"id": chat_id, "first_name": "Test", "is_bot": False},
            "text": command,
        }
    )


def _callback(
    query_id: str,
    *,
    user_id: int = 42,
    data: str = "gmail:disconnect",
    message: Message | None = None,
) -> CallbackQuery:
    return CallbackQuery.model_validate(
        {
            "id": query_id,
            "from": {"id": user_id, "first_name": "Test", "is_bot": False},
            "message": message.model_dump(by_alias=True)
            if message is not None
            else None,
            "chat_instance": "chat",
            "data": data,
        }
    )


def _bot(*, configured: bool = True) -> tuple[TelegramBot, MagicMock, MagicMock]:
    service = create_autospec(GmailOAuthService, instance=True, spec_set=True)
    service.begin_authorization = AsyncMock(
        return_value="https://accounts.google.com/o/oauth2/v2/auth?state=state"
    )
    service.disconnect = AsyncMock(return_value=True)
    bot = TelegramBot(
        _config(),
        cast(AdkRuntime, MagicMock()),
        gmail_oauth_service=service if configured else None,
    )
    api = create_autospec(TelegramApiClient, instance=True, spec_set=True)
    api.send_message = AsyncMock()
    api.answer_callback_query = AsyncMock()
    api.set_my_commands = AsyncMock()
    bot._api = api
    return bot, service, api


async def test_gmail_commands_reject_group_chats_and_unconfigured() -> None:
    bot, service, api = _bot()
    group_msg = _message(chat_id=-100, chat_type=ChatType.SUPERGROUP)
    await bot._handle_command(group_msg, "/connect_gmail")
    await bot._handle_command(
        group_msg.model_copy(update={"text": "/disconnect_gmail"}), "/disconnect_gmail"
    )
    service.begin_authorization.assert_not_awaited()
    service.disconnect.assert_not_awaited()
    assert api.send_message.await_count == 2
    assert all(
        "private Telegram chat" in c.kwargs["text"]
        for c in api.send_message.await_args_list
    )

    unconfigured, _, unconfigured_api = _bot(configured=False)
    await unconfigured._handle_command(_message(), "/connect_gmail")
    assert "not configured" in unconfigured_api.send_message.call_args.kwargs["text"]


async def test_connect_gmail_link_and_error_handling() -> None:
    bot, service, api = _bot()
    await bot._handle_command(_message(), "/connect_gmail")
    service.begin_authorization.assert_awaited_once_with("telegram-chat-42")
    kwargs = api.send_message.call_args.kwargs
    assert kwargs["protect_content"] is True
    assert "Gmail API" in kwargs["text"]
    assert "configured LLM and conversation storage" in kwargs["text"]
    assert (
        kwargs["reply_markup"]
        .inline_keyboard[0][0]
        .url.startswith("https://accounts.google.com/")
    )

    service.begin_authorization.side_effect = GmailAlreadyConnectedError("connected")
    await bot._handle_command(_message(), "/connect_gmail")
    assert "disconnect_gmail" in api.send_message.call_args.kwargs["text"]

    service.begin_authorization.side_effect = GmailCredentialError("secret details")
    await bot._handle_command(_message(), "/connect_gmail")
    text = api.send_message.call_args.kwargs["text"]
    assert "not available" in text and "secret details" not in text


async def test_disconnect_gmail_inline_confirmation_and_callbacks() -> None:
    bot, service, api = _bot()
    message = _message(command="/disconnect_gmail")
    await bot._handle_command(message, "/disconnect_gmail")
    markup = api.send_message.call_args.kwargs["reply_markup"]
    assert markup.inline_keyboard[0][0].callback_data == "gmail:disconnect"
    assert service.disconnect.await_count == 0

    await bot._handle_callback_query(_callback("unauth", user_id=99, message=message))
    service.disconnect.assert_not_awaited()
    assert api.answer_callback_query.call_args.kwargs["text"] == "Not authorized"

    await bot._handle_callback_query(
        _callback("cancel", data="gmail:cancel", message=message)
    )
    service.disconnect.assert_not_awaited()

    await bot._handle_callback_query(_callback("confirm", message=message))
    service.disconnect.assert_awaited_once_with("telegram-chat-42")
    assert "remote revocation" in api.send_message.call_args.kwargs["text"]

    service.disconnect.return_value = False
    await bot._handle_callback_query(_callback("already", message=message))
    assert "already disconnected" in api.send_message.call_args.kwargs["text"]

    await bot._handle_callback_query(_callback("expired", message=None))
    assert api.answer_callback_query.call_args.kwargs["text"] == "Confirmation expired"

    unconfigured, _, unconfigured_api = _bot(configured=False)
    await unconfigured._handle_callback_query(_callback("no-svc", message=message))
    assert unconfigured_api.answer_callback_query.call_args.kwargs["text"] in {
        "Not authorized",
        "Not configured",
    }

    service.disconnect.side_effect = RuntimeError("provider")
    await bot._handle_callback_query(_callback("fail", message=message))
    assert "couldn't finish" in api.send_message.call_args.kwargs["text"]


@pytest.mark.parametrize("cleanup_fails", [False, True])
async def test_disconnect_gmail_clears_temporary_sandbox_artifacts(
    cleanup_fails: bool,
) -> None:
    bot, _, api = _bot()
    session = MagicMock(state={"__sandbox_id__": "sandbox-1"})
    manager = MagicMock()
    manager.clear_gmail_artifacts = AsyncMock(
        side_effect=RuntimeError("cleanup details") if cleanup_fails else None
    )
    query = _callback("confirm", message=_message(command="/disconnect_gmail"))
    with (
        patch.object(
            bot.runtime,
            "get_or_create_session",
            new_callable=AsyncMock,
            return_value=session,
        ) as get_session,
        patch(
            "blacki.features.sandbox.manager.get_sandbox_manager", return_value=manager
        ),
    ):
        await bot._handle_callback_query(query)
    get_session.assert_awaited_once()
    manager.clear_gmail_artifacts.assert_awaited_once()
    assert "Gmail was disconnected" in api.send_message.call_args.kwargs["text"]


async def test_gmail_notifications_and_command_registration() -> None:
    bot, _, api = _bot()
    await bot.notify_gmail_connected("telegram-chat-42", connected=True)
    await bot.notify_gmail_connected("telegram-chat-42", connected=False)
    await bot.notify_gmail_connected(42)
    await bot.notify_gmail_connected("not-a-telegram-user")
    assert api.send_message.await_count == 3
    assert "Gmail API" in api.send_message.await_args_list[0].kwargs["text"]
    assert "cancelled" in api.send_message.await_args_list[1].kwargs["text"]

    await bot._register_commands()
    commands = {cmd.command for cmd in api.set_my_commands.call_args.args[0]}
    assert {"connect_gmail", "disconnect_gmail"} <= commands
