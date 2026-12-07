# mypy: ignore-errors
"""Telegram model commands through real preferences, ADK, and provider transport."""

import asyncio
import json
from collections.abc import AsyncIterator
from pathlib import Path
from unittest.mock import create_autospec

import aiosqlite
import httpx
import pytest
from google.adk.agents import LlmAgent
from google.adk.apps import App
from google.adk.sessions import InMemorySessionService
from openai import AsyncOpenAI

from blacki.agent import TelegramModelOverridePlugin
from blacki.core.storage.preferences import SqlitePreferencesStorage
from blacki.models.inference import (
    INFERENCE_PROFILE_PREFERENCE_KEY,
    LEGACY_MODEL_PREFERENCE_KEY,
    load_inference_profile,
)
from blacki.models.openai.responses import DEFAULT_BASE_URL, OpenAIResponsesLlm
from blacki.runtime.adk import AdkRuntime, SessionLocator
from blacki.surfaces.telegram import TelegramConfig
from blacki.surfaces.telegram.api import TelegramApiClient
from blacki.surfaces.telegram.bot import TelegramBot
from blacki.surfaces.telegram.types import CallbackQuery, Chat, Message, Update, User

DEPLOYMENT_MODEL = "gpt-6.1-terra"
NEW_MODEL = "gpt-6.2-astra"
FINE_TUNED_MODEL = "ft:gpt-4.1-mini:example::Cb7Wx9PD"
API_KEY = "test-key"


def _reply(model: str) -> dict[str, object]:
    """A completed Responses API turn with one final answer message."""
    return {
        "id": "resp_command_test",
        "object": "response",
        "created_at": 1_790_000_000,
        "model": model,
        "status": "completed",
        "output": [
            {
                "id": "msg_command_test",
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "phase": "final_answer",
                "content": [
                    {"type": "output_text", "text": "Remembered.", "annotations": []}
                ],
            }
        ],
        "usage": {
            "input_tokens": 10,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens": 2,
            "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": 12,
        },
        "error": None,
        "incomplete_details": None,
        "store": False,
    }


def _plain(text: str) -> str:
    """Drop MarkdownV2 escapes so assertions read the visible words."""
    return text.replace("\\", "")


@pytest.fixture
def probe_gate() -> tuple[asyncio.Event, asyncio.Event]:
    started, release = asyncio.Event(), asyncio.Event()
    release.set()
    return started, release


@pytest.fixture
async def command_harness(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    probe_gate: tuple[asyncio.Event, asyncio.Event],
) -> AsyncIterator[tuple[TelegramBot, SqlitePreferencesStorage, list[dict]]]:
    monkeypatch.setenv("OPENAI_API_KEY", API_KEY)
    monkeypatch.setenv("ROOT_AGENT_MODEL", DEPLOYMENT_MODEL)
    monkeypatch.delenv("ROOT_AGENT_REASONING_EFFORT", raising=False)
    records: list[dict] = []

    async def handle(request: httpx.Request) -> httpx.Response:
        records.append(json.loads(request.content))
        body = records[-1]
        model = body["model"]
        if body.get("max_output_tokens") == 16:
            started, release = probe_gate
            started.set()
            await release.wait()
        if model == "missing-model":
            return httpx.Response(
                404, json={"error": {"code": "model_not_found", "message": "secret"}}
            )
        if model == "text-embedding-3-small":
            return httpx.Response(400, json={"error": {"message": "secret"}})
        if model == "unreachable-model":
            raise httpx.ConnectError("secret", request=request)
        if model == "failed-model":
            return httpx.Response(
                200,
                json={
                    **_reply(model),
                    "status": "failed",
                    "error": {"code": "server_error", "message": "secret"},
                },
            )
        if model == "queued-model":
            return httpx.Response(200, json={**_reply(model), "status": "queued"})
        if model == NEW_MODEL and body.get("max_output_tokens") == 16:
            return httpx.Response(
                200,
                json={
                    **_reply(model),
                    "status": "incomplete",
                    "output": [],
                    "incomplete_details": {"reason": "max_output_tokens"},
                },
            )
        return httpx.Response(200, json=_reply(model))

    def client_factory(timeout: float, max_retries: int) -> AsyncOpenAI:
        return AsyncOpenAI(
            api_key=API_KEY,
            base_url=DEFAULT_BASE_URL,
            timeout=timeout,
            max_retries=max_retries,
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(handle)),
        )

    model = OpenAIResponsesLlm(
        DEPLOYMENT_MODEL,
        api_key=API_KEY,
        client_factory=client_factory,
        ledger_path=tmp_path / "usage.db",
    )
    runtime = AdkRuntime(
        InMemorySessionService(),
        agent_app=App(
            name="model_command_test",
            root_agent=LlmAgent(name="root_agent", model=model),
            plugins=[TelegramModelOverridePlugin(root_is_openai=True)],
        ),
    )
    bot = TelegramBot(
        TelegramConfig(telegram_enabled=True, telegram_bot_token="test-token"), runtime
    )
    bot._api = create_autospec(TelegramApiClient, instance=True, spec_set=True)
    async with aiosqlite.connect(
        tmp_path / "preferences.db", isolation_level=None
    ) as conn:
        conn.row_factory = aiosqlite.Row
        storage = SqlitePreferencesStorage(conn, asyncio.Lock())
        await storage.initialize()
        monkeypatch.setattr(
            "blacki.surfaces.telegram.bot.get_preferences_storage", lambda: storage
        )
        monkeypatch.setattr(
            "blacki.surfaces.telegram.settings_menu.get_preferences_storage",
            lambda: storage,
        )
        yield bot, storage, records
        await bot._settings_menu.aclose()
        await storage.close()


async def send(
    bot: TelegramBot, text: str, *, chat_id: int = 123, thread: int = 7
) -> None:
    await bot._handle_update(
        Update(
            update_id=1,
            message=Message(
                message_id=42,
                date="2026-10-23T00:00:00Z",
                chat=Chat(id=chat_id, type="private"),
                message_thread_id=thread,
                text=text,
            ),
        )
    )


@pytest.mark.parametrize(
    ("command", "api_model"),
    [
        ("/model gpt-6-luna", "gpt-6-luna"),
        ("/model openrouter/openai/gpt-6-luna", "gpt-6-luna"),
        ("/model@blacki_bot\t  GPT-6.1-Sol  ", "gpt-6.1-sol"),
        (f"/model {NEW_MODEL}", NEW_MODEL),
        (f"/model {FINE_TUNED_MODEL}", FINE_TUNED_MODEL),
    ],
)
async def test_selection_reaches_provider_with_existing_history(
    command_harness, command: str, api_model: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    bot, storage, records = command_harness
    await send(bot, "Remember the word apricot")
    locator = SessionLocator(
        user_id="telegram-chat-123-thread-7",
        session_id_prefix="telegram-chat-123-thread-7",
    )
    original = await bot.runtime.get_or_create_session(locator=locator)
    await storage.set(
        "123", INFERENCE_PROFILE_PREFERENCE_KEY, {"reasoning": {"effort": "high"}}
    )

    await send(bot, command)
    checked_model = api_model in {NEW_MODEL, FINE_TUNED_MODEL}
    if checked_model:
        monkeypatch.setenv("ROOT_AGENT_REASONING_EFFORT", "high")
    saved = await load_inference_profile(storage, "123")
    assert saved.model == api_model
    assert saved.reasoning is None
    assert (await load_inference_profile(storage, "456")).model is None
    assert "next turn" in bot.api.send_message.await_args.kwargs["text"]
    assert bot.api.send_message.await_args.kwargs["message_thread_id"] == 7

    if checked_model:
        probe = records.pop()
        assert probe["model"] == api_model
        assert probe["store"] is False
        assert probe["max_output_tokens"] == 16
        assert probe["tools"][0]["type"] == "function"
        assert "apricot" not in str(probe["input"])
        assert "reasoning" not in probe
        await send(bot, "/thinking")
        thinking = bot.api.send_message.await_args.kwargs
        assert "Only the provider default is available" in thinking["text"]
        assert [
            button.callback_data
            for row in thinking["reply_markup"].inline_keyboard
            for button in row
        ] == ["s:r:inherit", "s:b"]

    await send(bot, "What word did I ask you to remember?")

    assert [request["model"] for request in records] == [
        DEPLOYMENT_MODEL,
        api_model,
    ]
    assert any(
        item.get("role") == "user" and "apricot" in str(item.get("content"))
        for item in records[-1]["input"]
    )
    assert (await bot.runtime.get_or_create_session(locator=locator)).id == original.id
    if checked_model:
        assert "reasoning" not in records[-1]


@pytest.mark.parametrize("command", ["/model", "/models", "/model  "])
async def test_panel_has_usage_and_no_preset_models(
    command_harness, command: str
) -> None:
    bot, storage, records = command_harness
    await send(bot, command)
    reply = bot.api.send_message.await_args.kwargs
    assert "GPT-6.1 Terra" in _plain(reply["text"])
    assert "/model" in reply["text"]
    assert [
        button.callback_data
        for row in reply["reply_markup"].inline_keyboard
        for button in row
    ] == ["s:t", "s:x"]
    assert await storage.get("123", INFERENCE_PROFILE_PREFERENCE_KEY) is None
    assert records == []


@pytest.mark.parametrize(
    "model_id",
    [
        "acme/",
        "/model",
        "acme/model extra",
        "acme/model\nextra",
        "https://example.com/model",
        "acme/model/extra",
        "../model",
        "acme/..",
        "acme/model\x00",
        "acme/model?key=value",
        "openrouter/anthropic/claude-x",
    ],
)
async def test_invalid_model_id_skips_openai_and_saves_nothing(
    command_harness, model_id
) -> None:
    bot, storage, records = command_harness
    await send(bot, f"/model {model_id}")
    assert await storage.get("123", INFERENCE_PROFILE_PREFERENCE_KEY) is None
    text = bot.api.send_message.await_args.kwargs["text"]
    assert "Use /model <model-id> or /model default." in text
    assert "Enter an OpenAI model ID" in text
    assert records == []


@pytest.mark.parametrize(
    ("model_id", "reply"),
    [
        ("missing-model", "could not use"),
        ("text-embedding-3-small", "could not use"),
        ("unreachable-model", "could not verify"),
        ("failed-model", "could not verify"),
        ("queued-model", "could not verify"),
    ],
)
async def test_failed_model_check_preserves_previous_selection(
    command_harness, model_id: str, reply: str
) -> None:
    bot, storage, records = command_harness
    await send(bot, "/model gpt-6-luna")
    before = await storage.get("123", INFERENCE_PROFILE_PREFERENCE_KEY)

    await send(bot, f"/model {model_id}")

    assert [request["model"] for request in records] == [model_id]
    assert await storage.get("123", INFERENCE_PROFILE_PREFERENCE_KEY) == before
    text = bot.api.send_message.await_args.kwargs["text"]
    assert reply in text
    assert "secret" not in text


async def test_slow_verification_preserves_a_model_saved_in_another_topic(
    command_harness, probe_gate: tuple[asyncio.Event, asyncio.Event]
) -> None:
    bot, storage, records = command_harness
    started, release = probe_gate
    release.clear()
    pending = asyncio.create_task(send(bot, f"/model {NEW_MODEL}"))
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        await send(bot, "/model gpt-6-luna", thread=8)
    finally:
        release.set()
        await asyncio.wait_for(pending, timeout=5)

    assert [request["model"] for request in records] == [NEW_MODEL]
    assert (await load_inference_profile(storage, "123")).model == "gpt-6-luna"
    assert (
        "model changed during the check"
        in bot.api.send_message.await_args.kwargs["text"]
    )


async def test_gemini_deployment_rejects_openai_selection(command_harness) -> None:
    bot, storage, records = command_harness
    bot.runtime = AdkRuntime(
        InMemorySessionService(),
        agent_app=App(
            name="native_model_command_test",
            root_agent=LlmAgent(name="root_agent", model="gemini-2.5-flash"),
        ),
    )

    await send(bot, f"/model {NEW_MODEL}")

    assert (
        "Configure an OpenAI deployment model"
        in bot.api.send_message.await_args.kwargs["text"]
    )
    assert (await load_inference_profile(storage, "123")).model is None
    assert records == []


@pytest.mark.parametrize("model_id", ["gpt-6-astra", NEW_MODEL])
async def test_default_uses_deployment_model_and_suppresses_legacy_override(
    command_harness, monkeypatch: pytest.MonkeyPatch, model_id: str
) -> None:
    bot, storage, records = command_harness
    await storage.set(
        "123", LEGACY_MODEL_PREFERENCE_KEY, "openrouter/openai/gpt-6-luna"
    )
    await send(bot, f"/model {model_id}")
    assert (await load_inference_profile(storage, "123")).model == model_id
    monkeypatch.setenv("ROOT_AGENT_REASONING_EFFORT", "low")
    await send(bot, "/model default")
    assert await storage.get("123", INFERENCE_PROFILE_PREFERENCE_KEY) == {
        "model": None,
        "reasoning": None,
        "verified_openai_model": None,
    }
    profile = await load_inference_profile(storage, "123")
    assert profile.model is None
    assert profile.reasoning.effort == "low"
    await send(bot, "Use the configured default")
    assert records[-1]["model"] == DEPLOYMENT_MODEL


@pytest.mark.parametrize("key", ["", "   "])
async def test_missing_openai_key_preserves_selection_and_allows_default(
    command_harness, monkeypatch: pytest.MonkeyPatch, key: str
) -> None:
    bot, storage, _ = command_harness
    await send(bot, "/model gpt-6-luna")
    monkeypatch.setenv("OPENAI_API_KEY", key)
    await send(bot, "/model gpt-6.1-sol")
    assert (await load_inference_profile(storage, "123")).model == "gpt-6-luna"
    assert "OpenAI is not configured" in bot.api.send_message.await_args.kwargs["text"]
    await send(bot, "/model default")
    assert (await load_inference_profile(storage, "123")).model is None


async def test_save_failure_reports_error(command_harness) -> None:
    bot, storage, _ = command_harness
    await storage.conn.execute("PRAGMA query_only = ON")
    await send(bot, "/model gpt-6-luna")
    assert "Could not save" in bot.api.send_message.await_args.kwargs["text"]
    assert (await load_inference_profile(storage, "123")).model is None


async def test_reply_failure_does_not_undo_saved_model(command_harness, caplog) -> None:
    bot, storage, _ = command_harness
    bot.api.send_message.side_effect = RuntimeError("Telegram unavailable")
    await send(bot, "/model gpt-6-luna")
    assert (await load_inference_profile(storage, "123")).model == "gpt-6-luna"
    assert "Could not save" not in caplog.text
    assert "Failed to send model selection result" in caplog.text


@pytest.mark.parametrize("data", ["mod:m1", "s:m:m11", "s:m:unknown"])
async def test_expired_preset_cannot_replace_current_selection(
    command_harness, data
) -> None:
    bot, storage, _ = command_harness
    await send(bot, "/model gpt-6-luna")
    await bot._settings_menu.handle_callback(
        CallbackQuery(
            id="old-preset",
            from_user=User(id=123, is_bot=False, first_name="Test"),
            chat_instance="instance",
            data=data,
            message=Message(
                message_id=1,
                date="2026-10-23T00:00:00Z",
                chat=Chat(id=123, type="private"),
            ),
        )
    )
    assert (await load_inference_profile(storage, "123")).model == "gpt-6-luna"
    assert "expired" in bot.api.answer_callback_query.await_args.kwargs["text"]


async def test_similar_command_does_not_select_model(command_harness) -> None:
    bot, storage, _ = command_harness
    await send(bot, "/modelx gpt-6-luna")
    assert await storage.get("123", INFERENCE_PROFILE_PREFERENCE_KEY) is None
    bot.api.send_message.assert_not_awaited()


@pytest.mark.parametrize("prompt_count", [1, 2])
@pytest.mark.parametrize(
    ("command", "expected_model"),
    [
        ("/model gpt-6-luna", "gpt-6-luna"),
        ("/models@blacki_bot gpt-6-luna", "gpt-6-luna"),
        ("/model default", DEPLOYMENT_MODEL),
    ],
)
async def test_rapid_prompt_waits_for_model_save(
    command_harness, command: str, expected_model: str, prompt_count: int
) -> None:
    bot, storage, records = command_harness
    await send(bot, "Remember apricot")
    await send(bot, "/model gpt-6-astra")
    bot.api.send_message.reset_mock()

    def update(seq: int, text: str) -> Update:
        return Update(
            update_id=seq,
            message=Message(
                message_id=seq,
                date="2026-10-23T00:00:00Z",
                chat=Chat(id=123, type="private"),
                message_thread_id=7,
                text=text,
            ),
        )

    # Hold the real transaction lock so the command pauses before its write.
    tasks = []
    try:
        async with storage._lock:
            command_task = asyncio.create_task(
                bot._safe_handle_update(update(10, command))
            )
            tasks.append(command_task)
            await asyncio.sleep(0)
            for seq in range(11, 11 + prompt_count):
                tasks.append(
                    asyncio.create_task(
                        bot._safe_handle_update(update(seq, "Recall apricot"))
                    )
                )
                await asyncio.sleep(0)
            assert records[-1]["model"] == DEPLOYMENT_MODEL

        results = await asyncio.wait_for(
            asyncio.gather(*tasks, return_exceptions=True), timeout=5
        )
        assert results[0] is None
        assert results[-1] is None
        assert records[-1]["model"] == expected_model
        assert any(
            item.get("role") == "user"
            and "Remember apricot" in str(item.get("content"))
            for item in records[-1]["input"]
        )
        assert any(
            "Model saved for the next turn" in call.kwargs["text"]
            for call in bot.api.send_message.await_args_list
        )
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
