"""Telegram command and confirmation tests for Connect Google Health."""

from __future__ import annotations

from types import SimpleNamespace
from typing import cast
from unittest.mock import AsyncMock, MagicMock, create_autospec

from blacki.features.health.service import (
    GoogleHealthOAuthError,
    GoogleHealthService,
    SyncResult,
)
from blacki.runtime.adk import AdkRuntime
from blacki.surfaces.telegram import TelegramConfig
from blacki.surfaces.telegram.api import TelegramApiClient
from blacki.surfaces.telegram.bot import (
    TelegramBot,
    _format_google_health_sync_counts,
    _format_health_sync_result,
)
from blacki.surfaces.telegram.types import CallbackQuery, ChatType, Message


def _config() -> TelegramConfig:
    return TelegramConfig.model_validate(
        {"TELEGRAM_ENABLED": True, "TELEGRAM_BOT_TOKEN": "123:test-token"}
    )


def _message(chat_id: int = 42, chat_type: ChatType = ChatType.PRIVATE) -> Message:
    return Message.model_validate(
        {
            "message_id": 1,
            "date": "2026-08-16T00:00:00Z",
            "chat": {"id": chat_id, "type": chat_type.value},
            "from": {"id": chat_id, "first_name": "Test", "is_bot": False},
            "text": "/health_summary",
        }
    )


def _callback(
    cid: str, user_id: int, data: str, message: Message | None
) -> CallbackQuery:
    return CallbackQuery.model_validate(
        {
            "id": cid,
            "from": {"id": user_id, "first_name": "Test", "is_bot": False},
            "message": message.model_dump(by_alias=True) if message else None,
            "chat_instance": "chat",
            "data": data,
        }
    )


def _bot() -> tuple[TelegramBot, MagicMock, MagicMock]:
    service = create_autospec(GoogleHealthService, instance=True, spec_set=True)
    service.begin_authorization = AsyncMock(
        return_value="https://accounts.google.com/o/oauth2/v2/auth?state=state"
    )
    service.summary = AsyncMock(
        return_value={"status": "success", "days": [], "trends": {}}
    )
    service.refresh_user = AsyncMock(
        return_value=SyncResult(
            status="success", telegram_user_id="telegram-chat-42", days_upserted=1
        )
    )
    service.disconnect = AsyncMock(return_value=True)
    bot = TelegramBot(
        _config(), cast(AdkRuntime, MagicMock()), google_health_service=service
    )
    api = create_autospec(TelegramApiClient, instance=True, spec_set=True)
    api.send_message = AsyncMock()
    api.answer_callback_query = AsyncMock()
    api.set_my_commands = AsyncMock()
    bot._api = api
    return bot, service, api


async def test_health_commands_registration_and_group_rejection() -> None:
    bot, service, api = _bot()
    await bot._register_commands()
    assert "connect_health" in {
        c.command for c in api.set_my_commands.call_args.args[0]
    }
    await bot._send_start_message(42)
    await bot._send_help_message(42)
    assert "connect\\_health" in api.send_message.await_args_list[0].kwargs["text"]
    assert "health_refresh" in api.send_message.await_args_list[1].kwargs["text"]

    api.send_message.reset_mock()
    await bot._handle_command(_message(), "/connect_health")
    service.begin_authorization.assert_awaited_once_with("telegram-chat-42")
    kwargs = api.send_message.call_args.kwargs
    assert kwargs["protect_content"] is True
    assert (
        kwargs["reply_markup"]
        .inline_keyboard[0][0]
        .url.startswith("https://accounts.google.com/")
    )
    for phrase in (
        "future meal logs, edits, and deletions",
        "meals already saved",
        "verify records it created",
        "stores it privately on this server",
        "until you disconnect or change the linked account",
        "Read-only summaries remain available",
        "Apple ID",
    ):
        assert phrase in kwargs["text"]

    api.send_message.reset_mock()
    group = _message(chat_id=-100, chat_type=ChatType.SUPERGROUP)
    for cmd in (
        "/connect_health",
        "/health_summary",
        "/health_refresh",
        "/disconnect_health",
    ):
        await bot._handle_command(group, cmd)
    assert api.send_message.await_count == 4
    assert all(
        "private Telegram chat" in c.kwargs["text"]
        for c in api.send_message.await_args_list
    )


async def test_health_summary_refresh_and_failures() -> None:
    bot, service, api = _bot()
    await bot._handle_command(_message(), "/health_summary")
    service.refresh_user.return_value = SyncResult(
        status="success",
        telegram_user_id="telegram-chat-42",
        days_upserted=1,
        records_fetched=2,
        google_health_sync={"pending": 1, "synced": 3},
    )
    await bot._handle_command(_message(), "/health_refresh")
    assert all(c.kwargs["protect_content"] for c in api.send_message.await_args_list)
    assert "1 pending" in api.send_message.call_args.kwargs["text"]
    assert "3 synced" in api.send_message.call_args.kwargs["text"]

    for status in (
        "not_connected",
        "reauthorization_required",
        "rate_limited",
        "failed",
    ):
        service.refresh_user.return_value = SyncResult(
            status=status, telegram_user_id="telegram-chat-42"
        )
        await bot._handle_command(_message(), "/health_refresh")
        assert "telegram-chat-42" not in api.send_message.call_args.kwargs["text"]

    for attr, exc, cmd in (
        ("begin_authorization", ValueError("bad config"), "/connect_health"),
        ("summary", RuntimeError("database"), "/health_summary"),
        ("refresh_user", RuntimeError("provider"), "/health_refresh"),
        ("summary", GoogleHealthOAuthError("private chat"), "/health_summary"),
        ("refresh_user", GoogleHealthOAuthError("private chat"), "/health_refresh"),
    ):
        getattr(service, attr).side_effect = exc
        await bot._handle_command(_message(), cmd)
    assert all(
        "database" not in c.kwargs["text"] for c in api.send_message.await_args_list
    )

    unconfigured = TelegramBot(_config(), cast(AdkRuntime, MagicMock()))
    unconfigured._api = api
    await unconfigured._handle_command(_message(), "/health_summary")
    assert "not configured" in api.send_message.call_args.kwargs["text"]


async def test_disconnect_callbacks_notifications_and_state() -> None:
    bot, service, api = _bot()
    msg = _message()
    await bot._handle_command(msg, "/disconnect_health")
    assert (
        api.send_message.call_args.kwargs["reply_markup"]
        .inline_keyboard[0][0]
        .callback_data
        == "health:disconnect"
    )
    assert service.disconnect.await_count == 0

    await bot._handle_callback_query(_callback("unauth", 99, "health:disconnect", msg))
    assert api.answer_callback_query.call_args.kwargs["text"] == "Not authorized"
    await bot._handle_callback_query(_callback("cancel", 42, "health:cancel", msg))
    await bot._handle_callback_query(_callback("no-msg", 42, "health:disconnect", None))
    assert api.answer_callback_query.call_args.kwargs["text"] == "Confirmation expired"
    service.disconnect.assert_not_awaited()

    unconfigured = TelegramBot(_config(), cast(AdkRuntime, MagicMock()))
    unconfigured._api = api
    confirm = _callback("confirm", 42, "health:disconnect", msg)
    await unconfigured._handle_callback_query(confirm)
    assert api.answer_callback_query.call_args.kwargs["text"] == "Not configured"

    await bot._handle_callback_query(confirm)
    service.disconnect.assert_awaited_once_with("telegram-chat-42")
    text = api.send_message.call_args.kwargs["text"]
    for phrase in (
        "Pending meal sync was cancelled",
        "local calorie logs remain",
        "did not delete records already sent",
        "may still finish",
    ):
        assert phrase in text

    service.disconnect.side_effect = RuntimeError("db fail")
    await bot._handle_callback_query(confirm)
    assert "couldn't finish" in api.send_message.call_args.kwargs["text"]

    api.send_message.reset_mock()
    await bot.notify_health_connection("telegram-chat-42", connected=True)
    await bot.notify_health_connection("telegram-chat-42", connected=False)
    await bot.notify_health_connection("not-a-telegram-user", connected=True)
    assert api.send_message.await_count == 2
    assert "connected" in api.send_message.await_args_list[0].kwargs["text"]
    assert "cancelled" in api.send_message.await_args_list[1].kwargs["text"]

    state = bot._build_session_state(
        chat_id="42",
        message_thread_id=None,
        conversation_key="chat-42",
        chat_type=ChatType.PRIVATE,
    )
    assert state["telegram_chat_type"] == "private"


def test_health_sync_formatters() -> None:
    for res, needle in (
        (SyncResult("not_connected", "telegram-chat-42"), "connect_health"),
        (SyncResult("reauthorization_required", "telegram-chat-42"), "authorization"),
        (SyncResult("rate_limited", "telegram-chat-42"), "recently"),
        (
            SyncResult(
                "success", "telegram-chat-42", days_upserted=1, records_fetched=2
            ),
            "1 day",
        ),
        (SyncResult("failed", "telegram-chat-42"), "could not"),
    ):
        assert needle in _format_health_sync_result(res)

    text = _format_health_sync_result(
        cast(
            SyncResult,
            SimpleNamespace(
                status="failed",
                google_health_sync={
                    "pending": 2,
                    "synced": 3,
                    "failed": 1,
                    "unverified_meal_id": 5,
                    "authorization_required": 4,
                },
            ),
        )
    )
    for phrase in (
        "2 pending",
        "3 synced",
        "1 failed",
        "4 awaiting authorization",
        "5 blocked (Google meal ID unverified, no automatic retry)",
        "pending includes deletions",
    ):
        assert phrase in text

    assert _format_google_health_sync_counts("not-a-mapping") == ""
    assert _format_google_health_sync_counts({}) == ""
    assert _format_google_health_sync_counts({"pending": -1, "synced": "bad"}) == ""
    assert (
        _format_google_health_sync_counts({"pending": 2, "synced": "bad"})
        == "Meal sync status (pending includes deletions): 2 pending"
    )
