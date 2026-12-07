"""Behavior tests for always-on live Telegram tool progress."""

import asyncio
from collections.abc import AsyncIterator
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock, create_autospec, patch

import pytest
from conftest import MockBaseTool, MockState, MockToolContext
from google.adk.agents.callback_context import CallbackContext
from google.adk.models.llm_response import LlmResponse
from google.adk.tools import ToolContext
from google.adk.tools.base_tool import BaseTool
from google.genai.types import Content, FunctionCall, Part

import blacki.surfaces.telegram.progress_callbacks as callbacks_module
from blacki.surfaces.telegram import TelegramConfig
from blacki.surfaces.telegram.api import TelegramApiClient, TelegramApiError
from blacki.surfaces.telegram.progress_callbacks import (
    block_telegram_tool_retry,
    clear_telegram_tool_failure,
    notify_telegram_after_agent,
    notify_telegram_after_model,
    notify_telegram_before_tool,
    recover_telegram_tool_error,
    reset_telegram_tool_notify_rate_limiter_for_tests,
    telegram_live_tool_progress_enabled,
)

_CLIENT_PATCH = "blacki.surfaces.telegram.progress_callbacks.TelegramApiClient"


@pytest.fixture(autouse=True)
async def reset_live_tool_progress() -> AsyncIterator[None]:
    await reset_telegram_tool_notify_rate_limiter_for_tests()
    yield None
    await reset_telegram_tool_notify_rate_limiter_for_tests()


def configure_telegram(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TELEGRAM_ENABLED", "true")
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "test-token")


def _tool(name: str) -> BaseTool:
    return cast(BaseTool, MockBaseTool(name))


def _tool_ctx(
    chat_id: str | None = "42", invocation_id: str | None = None
) -> ToolContext:
    state = {"telegram_chat_id": chat_id} if chat_id is not None else {}
    ctx = MockToolContext(state=MockState(state))
    if invocation_id is not None:
        ctx.invocation_id = invocation_id
    return cast(ToolContext, ctx)


def _cb_ctx(
    chat_id: str | None = "42", invocation_id: str | None = None
) -> CallbackContext:
    ctx = MagicMock(spec=CallbackContext)
    ctx.state = MockState({"telegram_chat_id": chat_id} if chat_id is not None else {})
    if invocation_id is not None:
        ctx.invocation_id = invocation_id
    return cast(CallbackContext, ctx)


def _mock_client(
    *, send_side_effect: Any = None, edit_side_effect: Any = None
) -> MagicMock:
    client = MagicMock()
    client.send_message = AsyncMock(
        return_value=MagicMock(message_id=7), side_effect=send_side_effect
    )
    client.edit_message_text = AsyncMock(
        return_value=MagicMock(message_id=7), side_effect=edit_side_effect
    )
    client.close = AsyncMock()
    return client


def _fc_response(
    text: str | None = "hello",
    *,
    thought: bool = False,
    tool_name: str = "brave_search",
) -> LlmResponse:
    parts: list[Part] = []
    if text is not None:
        parts.append(
            Part(text=text, thought=thought) if thought else Part.from_text(text=text)
        )
    parts.append(Part(function_call=FunctionCall(name=tool_name, args={})))
    return LlmResponse(content=Content(parts=parts))


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [(0, "1s"), (4.9, "4s"), (65, "1m 5s"), (125, "2m 5s")],
)
def test_format_elapsed_duration(seconds: float, expected: str) -> None:
    assert callbacks_module._format_elapsed_duration(seconds) == expected


def test_live_progress_requires_configured_telegram(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert telegram_live_tool_progress_enabled() is False

    configure_telegram(monkeypatch)
    monkeypatch.setenv("TELEGRAM_TOOL_NOTIFICATIONS", "false")
    monkeypatch.setenv("TELEGRAM_TOOL_PROGRESS_MODE", "off")
    assert telegram_live_tool_progress_enabled() is True

    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "   ")
    assert telegram_live_tool_progress_enabled() is False


def test_telegram_tool_failure_recovery_and_retry_blocking() -> None:
    ctx = _tool_ctx("42", invocation_id="turn-1")
    tool = _tool("restore_user_file")

    clear_telegram_tool_failure(ctx)
    result = recover_telegram_tool_error(
        tool, {"object_id": "opaque"}, ctx, RuntimeError("sandbox endpoint unavailable")
    )
    assert result == {
        "status": "error",
        "error": (
            "The restore_user_file tool is unavailable right now. "
            "Do not retry it in this turn. Continue without it when possible "
            "and explain the limitation to the user."
        ),
    }

    assert block_telegram_tool_retry(tool, {}, ctx) == {
        "status": "error",
        "error": (
            "The restore_user_file tool already failed in this turn. "
            "Do not call it again. Continue without it when possible "
            "and explain the limitation to the user."
        ),
    }

    clear_telegram_tool_failure(ctx)
    assert block_telegram_tool_retry(tool, {}, ctx) is None

    non_tg = _tool_ctx(None)
    assert recover_telegram_tool_error(tool, {}, non_tg, RuntimeError("down")) is None
    assert block_telegram_tool_retry(tool, {}, non_tg) is None


def test_telegram_config_ignores_removed_progress_options() -> None:
    config = TelegramConfig.model_validate(
        {
            "TELEGRAM_ENABLED": "true",
            "TELEGRAM_BOT_TOKEN": "test-token",
            "TELEGRAM_TOOL_NOTIFICATIONS": "false",
            "TELEGRAM_TOOL_PROGRESS_MODE": "off",
        }
    )
    assert config.is_configured() is True
    assert not hasattr(config, "telegram_tool_notifications")
    assert not hasattr(config, "telegram_tool_progress_mode")


@pytest.mark.parametrize(
    ("configure", "chat_id"),
    [(False, "42"), (True, None), (True, "not-a-number")],
)
async def test_before_tool_inert_when_unconfigured_or_bad_chat(
    monkeypatch: pytest.MonkeyPatch, configure: bool, chat_id: str | None
) -> None:
    if configure:
        configure_telegram(monkeypatch)
    with patch(_CLIENT_PATCH) as client_class:
        await notify_telegram_before_tool(
            _tool("brave_search"), {"query": "test"}, _tool_ctx(chat_id)
        )
    client_class.assert_not_called()


async def test_live_progress_uses_one_message_for_a_turn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    configure_telegram(monkeypatch)
    client = _mock_client()
    ctx = _tool_ctx("42", invocation_id="turn-1")

    with patch(_CLIENT_PATCH, return_value=client):
        await notify_telegram_before_tool(
            _tool("brave_search"), {"query": "first"}, ctx
        )
        callbacks_module._INTERMEDIATE_NOTIFY_LAST["42"] = 0
        await notify_telegram_before_tool(_tool("get_calorie_summary"), {}, ctx)

    client.send_message.assert_awaited_once()
    assert (
        client.send_message.await_args.kwargs["text"]
        == "Searching the web for *first*…"
    )
    client.edit_message_text.assert_awaited_once()
    assert (
        client.edit_message_text.await_args.kwargs["text"]
        == "Checking calorie summary…"
    )


async def test_live_progress_uses_model_preamble_then_finishes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    configure_telegram(monkeypatch)
    client = _mock_client()
    cb_ctx = _cb_ctx("42", invocation_id="turn-2")
    response = _fc_response("Checking your meals", tool_name="get_calorie_summary")

    with patch(_CLIENT_PATCH, return_value=client):
        await notify_telegram_after_model(cb_ctx, response)
        await notify_telegram_before_tool(
            _tool("get_calorie_summary"), {}, _tool_ctx("42", invocation_id="turn-2")
        )
        await notify_telegram_after_agent(cb_ctx)

    assert client.send_message.await_args.kwargs["text"] == "Checking your meals"
    assert client.edit_message_text.await_args.kwargs["text"].startswith(
        "✓ Worked for "
    )
    assert (42, None, "turn-2") not in callbacks_module._LIVE_STATUS_SESSIONS


async def test_live_progress_redacts_private_tool_arguments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    configure_telegram(monkeypatch)
    client = _mock_client()
    with patch(_CLIENT_PATCH, return_value=client):
        await notify_telegram_before_tool(
            _tool("send_text_to_speech"),
            {"text": "private spoken content"},
            _tool_ctx("42"),
        )
    assert client.send_message.await_args.kwargs["text"] == "Generating speech…"


async def test_live_progress_telegram_errors_do_not_block_tool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    configure_telegram(monkeypatch)
    client = _mock_client(
        send_side_effect=TelegramApiError("bad request", error_code=400)
    )
    with patch(_CLIENT_PATCH, return_value=client):
        await notify_telegram_before_tool(
            _tool("brave_search"), {"query": "test"}, _tool_ctx("42")
        )
    client.send_message.assert_awaited_once()


@pytest.mark.parametrize(
    ("raw", "expected"),
    [(None, None), ("  ", None), ("not-a-number", None), ("42", 42), (7, 7)],
)
def test_parse_optional_int_variants(
    raw: str | int | None, expected: int | None
) -> None:
    assert callbacks_module._parse_optional_int(raw) == expected


def test_evict_oldest() -> None:
    storage = {"a": 1.0, "b": 2.0, "c": 3.0}
    callbacks_module._evict_oldest(storage, 0, lambda ts: ts)
    assert storage == {"a": 1.0, "b": 2.0, "c": 3.0}
    callbacks_module._evict_oldest(storage, 2, lambda ts: ts)
    assert storage == {"c": 3.0}
    callbacks_module._evict_oldest({}, 5, lambda ts: ts)


async def test_rate_limit_allows_notification() -> None:
    storage: dict[str, float] = {"chat": 100.0}
    assert (
        await callbacks_module._rate_limit_allows_notification(
            "chat",
            100.1,
            storage=storage,
            min_interval=0.35,
            max_entries=8192,
            lock=callbacks_module._INTERMEDIATE_NOTIFY_LOCK,
        )
        is False
    )

    full: dict[str, float] = {"old": 0.0, "older": 0.0}
    assert (
        await callbacks_module._rate_limit_allows_notification(
            "new-chat",
            100.0,
            storage=full,
            min_interval=0.35,
            max_entries=2,
            lock=callbacks_module._INTERMEDIATE_NOTIFY_LOCK,
        )
        is True
    )
    assert "new-chat" in full


async def test_first_status_sends_keep_rate_limit_map_bounded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    configure_telegram(monkeypatch)
    monkeypatch.setattr(callbacks_module, "_MAX_INTERMEDIATE_NOTIFY_RATE_ENTRIES", 2)
    client = _mock_client()

    with patch(_CLIENT_PATCH, return_value=client):
        for chat_id in (1, 2, 3):
            await notify_telegram_before_tool(
                _tool("brave_search"),
                {"query": "test"},
                _tool_ctx(str(chat_id), invocation_id=f"turn-{chat_id}"),
            )

    assert set(callbacks_module._INTERMEDIATE_NOTIFY_LAST) == {"2", "3"}


async def test_get_or_create_live_status_session_evicts_when_full(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(callbacks_module, "_MAX_LIVE_STATUS_SESSIONS", 8)
    for i in range(8):
        callbacks_module._LIVE_STATUS_SESSIONS[(i, None, "seed")] = (
            callbacks_module._LiveStatusSession(last_sent_time=float(i))
        )
    await callbacks_module._get_or_create_live_status_session((99, None, "c"))
    assert (0, None, "seed") not in callbacks_module._LIVE_STATUS_SESSIONS
    assert (99, None, "c") in callbacks_module._LIVE_STATUS_SESSIONS


async def test_safe_send_and_edit_error_branches() -> None:
    client = _mock_client(send_side_effect=RuntimeError("boom"))
    assert (
        await callbacks_module._safe_send_status_message(client, chat_id=1, text="hi")
        is None
    )

    for error, expected in [
        (TelegramApiError("bad request", error_code=400), False),
        (TelegramApiError("message is not modified", error_code=500), False),
        (TelegramApiError("message is not modified", error_code=400), True),
        (RuntimeError("boom"), False),
    ]:
        api = create_autospec(TelegramApiClient, instance=True, spec_set=True)
        api.edit_message_text = AsyncMock(side_effect=error)
        assert (
            await callbacks_module._safe_edit_message_text(
                api, chat_id=1, message_id=7, text="hi"
            )
            is expected
        )


def test_schedule_shared_notify_client_close_no_loop() -> None:
    callbacks_module._shared_notify_client = _mock_client()
    callbacks_module._shared_notify_token = "test-bot-token"  # noqa: S105
    callbacks_module._schedule_shared_notify_client_close_for_tests()
    assert callbacks_module._shared_notify_client is None


async def test_schedule_shared_notify_client_close_create_task_fails() -> None:
    callbacks_module._shared_notify_client = _mock_client()
    callbacks_module._shared_notify_token = "test-bot-token"  # noqa: S105
    fake_loop = MagicMock()
    fake_loop.create_task = MagicMock(side_effect=RuntimeError("closed loop"))
    with patch("asyncio.get_running_loop", return_value=fake_loop):
        callbacks_module._schedule_shared_notify_client_close_for_tests()
    assert callbacks_module._shared_notify_client is None


async def test_schedule_shared_notify_client_close_swallows_error() -> None:
    failing = _mock_client()
    failing.close = AsyncMock(side_effect=RuntimeError("close boom"))
    callbacks_module._shared_notify_client = failing
    callbacks_module._schedule_shared_notify_client_close_for_tests()
    await asyncio.sleep(0)
    failing.close.assert_awaited_once()


@pytest.mark.parametrize("close_mode", ["ok", "error", "none"])
async def test_close_shared_notify_client(close_mode: str) -> None:
    client = None if close_mode == "none" else _mock_client()
    if client is not None and close_mode == "error":
        client.close = AsyncMock(side_effect=RuntimeError("boom"))
    callbacks_module._shared_notify_client = client
    callbacks_module._shared_notify_token = (
        None if client is None else "test-bot-token"  # noqa: S105
    )
    callbacks_module._INTERMEDIATE_NOTIFY_LAST["42"] = 1.0
    callbacks_module._LIVE_STATUS_SESSIONS[(42, None, "turn")] = (
        callbacks_module._LiveStatusSession(message_id=7)
    )

    await callbacks_module.close_shared_notify_client()

    if client is not None:
        client.close.assert_awaited_once()
    assert callbacks_module._shared_notify_client is None
    assert callbacks_module._INTERMEDIATE_NOTIFY_LAST == {}
    assert callbacks_module._LIVE_STATUS_SESSIONS == {}


async def test_shared_telegram_notify_client_swaps_on_token_change() -> None:
    old_client = _mock_client()
    callbacks_module._shared_notify_client = old_client
    callbacks_module._shared_notify_token = "old-bot-token"  # noqa: S105

    with patch(_CLIENT_PATCH) as client_class:
        async with callbacks_module._shared_telegram_notify_client_lease(
            "new-token"
        ) as new_client:
            assert new_client is client_class.return_value

    old_client.close.assert_awaited_once()
    await callbacks_module.close_shared_notify_client()


async def test_close_waits_for_inflight_status_send(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    configure_telegram(monkeypatch)
    send_started, release_send = asyncio.Event(), asyncio.Event()

    async def send_message(**_: object) -> MagicMock:
        send_started.set()
        await release_send.wait()
        return MagicMock(message_id=7)

    client = _mock_client(send_side_effect=send_message)
    with patch(_CLIENT_PATCH, return_value=client):
        send_task = asyncio.create_task(
            notify_telegram_before_tool(
                _tool("brave_search"), {"query": "test"}, _tool_ctx("42")
            )
        )
        await send_started.wait()
        close_task = asyncio.create_task(callbacks_module.close_shared_notify_client())
        await asyncio.sleep(0)
        assert close_task.done() is False
        release_send.set()
        await send_task
        await close_task

    client.close.assert_awaited_once()


async def test_clear_progress_removes_only_matching_conversation() -> None:
    matching, other_thread, other_chat = (42, 7, "t1"), (42, 8, "t2"), (43, 7, "t3")
    for idx, key in enumerate((matching, other_thread, other_chat), start=1):
        callbacks_module._LIVE_STATUS_SESSIONS[key] = (
            callbacks_module._LiveStatusSession(message_id=idx)
        )
    await callbacks_module.clear_telegram_progress_for_conversation(42, 7)
    assert matching not in callbacks_module._LIVE_STATUS_SESSIONS
    assert other_thread in callbacks_module._LIVE_STATUS_SESSIONS
    assert other_chat in callbacks_module._LIVE_STATUS_SESSIONS


async def test_before_tool_blank_token_short_circuits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    configure_telegram(monkeypatch)
    with patch(
        "blacki.surfaces.telegram.progress_callbacks.telegram_live_tool_progress_enabled",
        return_value=True,
    ):
        monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "")
        with patch(_CLIENT_PATCH) as client_class:
            await notify_telegram_before_tool(
                _tool("brave_search"), {"query": "test"}, _tool_ctx("42")
            )
    client_class.assert_not_called()


@pytest.mark.parametrize(
    ("second_tool", "second_args", "reset_rate_limit", "edit_error"),
    [
        ("brave_search", {"query": "same"}, False, None),
        ("get_calorie_summary", {}, False, None),
        (
            "get_calorie_summary",
            {},
            True,
            TelegramApiError("bad request", error_code=400),
        ),
    ],
)
async def test_before_tool_edit_suppression_and_failure(
    monkeypatch: pytest.MonkeyPatch,
    second_tool: str,
    second_args: dict[str, Any],
    reset_rate_limit: bool,
    edit_error: Exception | None,
) -> None:
    configure_telegram(monkeypatch)
    client = _mock_client(edit_side_effect=edit_error)
    ctx = _tool_ctx("42", invocation_id="turn-edit")

    with patch(_CLIENT_PATCH, return_value=client):
        await notify_telegram_before_tool(_tool("brave_search"), {"query": "same"}, ctx)
        if reset_rate_limit:
            callbacks_module._INTERMEDIATE_NOTIFY_LAST["42"] = 0
        await notify_telegram_before_tool(_tool(second_tool), second_args, ctx)

    if edit_error is None:
        client.edit_message_text.assert_not_awaited()
    else:
        session = callbacks_module._LIVE_STATUS_SESSIONS[(42, None, "turn-edit")]
        assert session.last_sent_text == "Searching the web for *same*…"


@pytest.mark.parametrize(
    ("configure", "chat_id", "response"),
    [
        (False, "42", LlmResponse(content=None)),
        (True, "42", LlmResponse(content=None)),
        (True, "42", LlmResponse(content=Content(parts=[Part.from_text(text="text")]))),
        (True, "42", _fc_response("internal", thought=True)),
        (True, None, _fc_response("hello")),
        (True, "not-a-number", _fc_response("hello")),
    ],
)
async def test_after_model_early_returns(
    monkeypatch: pytest.MonkeyPatch,
    configure: bool,
    chat_id: str | None,
    response: LlmResponse,
) -> None:
    if configure:
        configure_telegram(monkeypatch)
    await notify_telegram_after_model(
        _cb_ctx(chat_id, invocation_id="turn-early"), response
    )
    assert callbacks_module._LIVE_STATUS_SESSIONS == {}


@pytest.mark.parametrize(
    ("configure", "chat_id"),
    [(False, "42"), (True, None), (True, "not-a-number"), (True, "42")],
)
async def test_after_agent_early_returns(
    monkeypatch: pytest.MonkeyPatch, configure: bool, chat_id: str | None
) -> None:
    if configure:
        configure_telegram(monkeypatch)
    await notify_telegram_after_agent(_cb_ctx(chat_id, invocation_id="no-such-turn"))


async def test_after_agent_blank_token_short_circuits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    configure_telegram(monkeypatch)
    callbacks_module._LIVE_STATUS_SESSIONS[(42, None, "turn-blank")] = (
        callbacks_module._LiveStatusSession(message_id=99)
    )
    with patch(
        "blacki.surfaces.telegram.progress_callbacks.telegram_live_tool_progress_enabled",
        return_value=True,
    ):
        monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "")
        with patch(_CLIENT_PATCH) as client_class:
            await notify_telegram_after_agent(_cb_ctx("42", invocation_id="turn-blank"))
    client_class.assert_not_called()
