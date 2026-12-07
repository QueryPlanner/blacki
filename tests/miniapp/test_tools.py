from __future__ import annotations

from typing import Any, cast
from unittest.mock import AsyncMock, patch

import pytest
from google.adk.tools import ToolContext

from blacki.surfaces.miniapp.service import MiniAppService
from blacki.surfaces.miniapp.sources import MiniAppUser
from blacki.surfaces.miniapp.tools import (
    _send_card_button,
    _user,
    miniapp_read,
    miniapp_write,
)


def _ctx(state: dict[str, Any]) -> ToolContext:
    return cast(ToolContext, type("DummyCtx", (), {"state": state})())


@pytest.mark.parametrize(
    ("state", "expected_id"),
    [
        ({"telegram_chat_type": "group", "telegram_chat_id": 12345}, None),
        ({"telegram_chat_type": "private", "telegram_chat_id": "bad"}, None),
        ({"telegram_chat_type": "private", "telegram_chat_id": 12345}, 12345),
    ],
)
def test_user_helper(state: dict[str, Any], expected_id: int | None) -> None:
    user = _user(_ctx(state))
    assert (None if user is None else user.telegram_user_id) == expected_id


async def test_miniapp_read_and_write_guards(wired_service: MiniAppService) -> None:
    group = _ctx({"telegram_chat_type": "group", "telegram_chat_id": 12345})
    priv = _ctx({"telegram_chat_type": "private", "telegram_chat_id": 12345})

    assert "private chat" in (await miniapp_read("help", group))["error"]
    assert "read command is too long" in (await miniapp_read("x" * 2001, priv))["error"]
    r_ok = await miniapp_read("help", priv)
    assert r_ok["status"] == "ok" and "commands" in r_ok

    assert "private chat" in (await miniapp_write("page custom", group))["error"]
    assert "code is too long" in (await miniapp_write("x" * 20001, priv))["error"]
    assert (await miniapp_write('page custom "C"\nroot = Page("C", [])', priv))[
        "status"
    ] == "ok"

    with patch.dict("os.environ", {"MINIAPP_PUBLIC_URL": ""}):
        res = await miniapp_write('card "T"\nroot = Page("T", [])', priv)
        item = res["results"][0]
        assert item["delivered"] is False and "no public Mini App URL" in item["note"]


async def test_send_card_button_and_delivery(wired_service: MiniAppService) -> None:
    user = MiniAppUser(12345)
    ctx_t = _ctx(
        {
            "telegram_chat_type": "private",
            "telegram_chat_id": 12345,
            "telegram_thread_id": "99",
        }
    )  # noqa: E501
    ctx_nt = _ctx({"telegram_chat_type": "private", "telegram_chat_id": 12345})
    env_ok = {
        "MINIAPP_PUBLIC_URL": "https://example.com",
        "TELEGRAM_BOT_TOKEN": "123:ABC",
    }  # noqa: E501

    with patch.dict("os.environ", {"MINIAPP_PORT": "invalid"}):
        assert not await _send_card_button(user, "c1", "Title", ctx_t)
    with patch.dict(
        "os.environ",
        {"MINIAPP_PUBLIC_URL": "https://example.com", "TELEGRAM_BOT_TOKEN": ""},
    ):  # noqa: E501
        assert not await _send_card_button(user, "c1", "Title", ctx_t)

    with (
        patch.dict("os.environ", env_ok),
        patch("blacki.surfaces.miniapp.tools.TelegramApiClient") as mock_cls,
    ):
        api = AsyncMock()
        mock_cls.return_value.__aenter__.return_value = api

        assert await _send_card_button(user, "c1", "Card Title", ctx_t) is True
        kw = api.send_message.call_args.kwargs
        assert (kw["chat_id"], kw["message_thread_id"]) == (12345, 99)
        assert "Card Title" in kw["text"]

        assert await _send_card_button(user, "c1", "", ctx_nt) is True
        kw = api.send_message.call_args.kwargs
        assert (kw["message_thread_id"], kw["text"]) == (None, "I made a card for you.")

        res = await miniapp_write(
            'card "Delivered"\nroot = Page("Delivered", [])', ctx_t
        )  # noqa: E501
        item = res["results"][0]
        assert item["delivered"] is True and "Open in app button" in item["note"]

        api.send_message.side_effect = RuntimeError("Network error")
        assert await _send_card_button(user, "c1", "Card", ctx_t) is False
