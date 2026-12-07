"""Tests for the model-blind Telegram takeover tool."""

from types import SimpleNamespace
from typing import cast
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from google.adk.tools import ToolContext

from blacki.features.browser_takeover import BrowserTakeoverError, BrowserTakeoverLease
from blacki.features.browser_takeover.tools import (
    _send_takeover_link,
    start_browser_takeover,
)


def _context() -> ToolContext:
    return cast(
        ToolContext,
        SimpleNamespace(
            state={
                "telegram_chat_id": "42",
                "telegram_thread_id": "9",
                "telegram_chat_type": "private",
                "temp:telegram_sender_user_id": "42",
            },
        ),
    )


async def test_tool_returns_status_without_leaking_link() -> None:
    lease = BrowserTakeoverLease(
        "session", "https://private.test/browser#secret-link-token", 300
    )
    service = SimpleNamespace(
        create=AsyncMock(return_value=lease),
        wait=AsyncMock(return_value=True),
        close=AsyncMock(),
    )
    with (
        patch(
            "blacki.features.browser_takeover.tools.get_browser_takeover_service",
            return_value=service,
        ),
        patch(
            "blacki.features.browser_takeover.tools._send_takeover_link",
            new=AsyncMock(),
        ) as send,
    ):
        result = await start_browser_takeover(
            "https://accounts.example.test/login", _context()
        )
    assert result == {
        "status": "success",
        "message": "The user returned control of the browser.",
    }
    assert "secret-link-token" not in repr(result)
    send.assert_awaited_once_with(lease.takeover_url, 300, _context().state)
    service.close.assert_awaited_once_with(lease)


@pytest.mark.parametrize(
    (
        "service_kind",
        "send_error",
        "expected_status",
        "expected_message",
        "expect_close",
    ),
    [
        ("none", None, "unavailable", None, False),
        ("create_err", None, "error", "safe failure", False),
        ("expired", None, "expired", None, True),
        ("delivery_err", RuntimeError("secret provider failure"), "error", None, True),
    ],
)
async def test_tool_handles_error_and_expiry_paths(
    service_kind: str,
    send_error: Exception | None,
    expected_status: str,
    expected_message: str | None,
    expect_close: bool,
) -> None:
    lease = BrowserTakeoverLease("session", "https://private.test/#token", 300)
    service_map: dict[str, object] = {
        "none": None,
        "create_err": SimpleNamespace(
            create=AsyncMock(side_effect=BrowserTakeoverError("safe failure"))
        ),
        "expired": SimpleNamespace(
            create=AsyncMock(return_value=lease),
            wait=AsyncMock(return_value=False),
            close=AsyncMock(),
        ),
        "delivery_err": SimpleNamespace(
            create=AsyncMock(return_value=lease), wait=AsyncMock(), close=AsyncMock()
        ),
    }
    service = service_map[service_kind]
    with (
        patch(
            "blacki.features.browser_takeover.tools.get_browser_takeover_service",
            return_value=service,
        ),
        patch(
            "blacki.features.browser_takeover.tools._send_takeover_link",
            new=AsyncMock(side_effect=send_error),
        ),
    ):
        result = await start_browser_takeover("https://example.test", _context())
    assert result["status"] == expected_status
    if expected_message is not None:
        assert result["message"] == expected_message
    assert "secret provider failure" not in repr(result)
    if expect_close:
        assert isinstance(service, SimpleNamespace)
        service.close.assert_awaited_once_with(lease)


async def test_link_is_sent_directly_as_protected_telegram_content(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "bot-token")
    api = AsyncMock()
    cm = MagicMock(
        __aenter__=AsyncMock(return_value=api), __aexit__=AsyncMock(return_value=None)
    )
    with patch(
        "blacki.features.browser_takeover.tools.TelegramApiClient", return_value=cm
    ):
        await _send_takeover_link(
            "https://private.test/browser#token", 300, _context().state
        )
    kwargs = api.send_message.await_args.kwargs
    assert (
        kwargs["chat_id"],
        kwargs["message_thread_id"],
        kwargs["protect_content"],
    ) == (42, 9, True)
    assert "#token" not in kwargs["text"]
    assert kwargs["reply_markup"].inline_keyboard[0][0].url.endswith("#token")


async def test_link_delivery_requires_telegram_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    with pytest.raises(BrowserTakeoverError, match="Telegram is not configured"):
        await _send_takeover_link("https://private.test/#token", 60, _context().state)
