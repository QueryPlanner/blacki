# mypy: disable-error-code="no-untyped-def"
"""Unit tests for Telegram bot module."""

import asyncio
import json
import logging
import struct
import zlib
from collections.abc import Sequence
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock, create_autospec, patch

import httpx
import pytest
from google.genai import types

from blacki.core.exceptions import ProviderAuthenticationError
from blacki.features.reminders.storage import Reminder
from blacki.features.user_files.service import IngestResult, StoredUserFile
from blacki.models.catalog import supported_model_ids
from blacki.models.inference import InferenceProfile
from blacki.runtime.adk import (
    AdkRuntime,
    EmptyModelResponseError,
    SessionLocator,
)
from blacki.surfaces.telegram import TelegramConfig
from blacki.surfaces.telegram.album_buffer import _BufferedAlbum
from blacki.surfaces.telegram.api import TelegramApiClient, TelegramApiError
from blacki.surfaces.telegram.bot import TelegramBot, TelegramSessionIdentity
from blacki.surfaces.telegram.formatting import (
    escape_markdown_plain,
    format_for_telegram,
    get_open_markdown_entities,
)
from blacki.surfaces.telegram.streaming import (
    TELEGRAM_MESSAGE_LIMIT,
    _find_chunk_boundary,
    split_long_message,
)
from blacki.surfaces.telegram.transcription import (
    MAX_CLOUDFLARE_WHISPER_AUDIO_BYTES,
    CloudflareWhisperError,
    CloudflareWhisperTranscriber,
)
from blacki.surfaces.telegram.types import (
    BotCommand,
    ChatType,
    Message,
    ParseMode,
    Update,
)

_DEFAULT_DATE = "2024-01-01T00:00:00Z"


def _jpeg_bytes(label: bytes = b"") -> bytes:
    """Build a tiny structurally valid JPEG for Telegram input tests."""
    app_segment = (
        b"\xff\xe1" + (len(label) + 2).to_bytes(2, "big") + label if label else b""
    )
    return (
        b"\xff\xd8"
        + app_segment
        + b"\xff\xc0\x00\x0b\x08\x00\x01\x00\x01\x01\x01\x11\x00\xff\xd9"
    )


def _png_bytes() -> bytes:
    """Build a tiny structurally valid PNG for format-mismatch tests."""
    header = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)

    def chunk(name: bytes, data: bytes) -> bytes:
        return (
            len(data).to_bytes(4, "big")
            + name
            + data
            + (zlib.crc32(name + data) & 0xFFFFFFFF).to_bytes(4, "big")
        )

    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(b"\x00\x00\x00\x00"))
        + chunk(b"IEND", b"")
    )


def _msg(
    text: str | None = None,
    *,
    message_id: int = 1,
    chat_id: int = 123,
    chat_type: str = "private",
    thread_id: int | None = None,
    from_user: dict[str, Any] | None = None,
    **extra: Any,
) -> Message:
    payload: dict[str, Any] = {
        "message_id": message_id,
        "date": _DEFAULT_DATE,
        "chat": {"id": chat_id, "type": chat_type},
        **extra,
    }
    if text is not None:
        payload["text"] = text
    if thread_id is not None:
        payload["message_thread_id"] = thread_id
    if from_user is not None:
        payload["from"] = from_user
    return Message.model_validate(payload)


def _photo_msg(
    file_id: str = "p1",
    *,
    unique_id: str = "u1",
    message_id: int = 1,
    chat_id: int = 123,
    chat_type: str = "private",
    thread_id: int | None = None,
    media_group_id: str | None = None,
    caption: str | None = None,
    file_size: int | None = None,
    photos: list[dict[str, Any]] | None = None,
) -> Message:
    if photos is None:
        photo: dict[str, Any] = {
            "file_id": file_id,
            "file_unique_id": unique_id,
            "width": 100,
            "height": 100,
        }
        if file_size is not None:
            photo["file_size"] = file_size
        photos = [photo]
    extra: dict[str, Any] = {"photo": photos}
    if media_group_id is not None:
        extra["media_group_id"] = media_group_id
    if caption is not None:
        extra["caption"] = caption
    return _msg(
        message_id=message_id,
        chat_id=chat_id,
        chat_type=chat_type,
        thread_id=thread_id,
        **extra,
    )


def _update(
    message: Message | None = None, *, update_id: int = 1, text: str | None = None
) -> Update:
    if message is None and text is not None:
        message = _msg(text)
    return Update.model_validate(
        {
            "update_id": update_id,
            "message": message.model_dump() if message is not None else None,
        }
    )


def _album(
    group_id: str,
    messages: list[Message] | None = None,
    *,
    chat_id: int = 123,
    thread_id: int | None = None,
    future: asyncio.Future[None] | None = None,
    created_seq: int = 0,
) -> _BufferedAlbum:
    return _BufferedAlbum(
        chat_id=chat_id,
        message_thread_id=thread_id,
        media_group_id=group_id,
        chat_type=ChatType.PRIVATE,
        messages=[] if messages is None else messages,
        future=future,
        created_seq=created_seq,
    )


def _sandbox_manager(
    *, enabled: bool = True, sandbox_error: str | None = None
) -> tuple[MagicMock, MagicMock]:
    sandbox = MagicMock()
    sandbox.files.write_file = AsyncMock()
    manager = MagicMock()
    manager.config.enabled = enabled
    manager.get_or_create_sandbox = AsyncMock(
        return_value={
            "sandbox": None if sandbox_error else sandbox,
            "error": sandbox_error,
        }
    )
    return manager, sandbox


class RecordingRuntime:
    """Small fake runtime for Telegram bot tests."""

    def __init__(self) -> None:
        self.run_user_turn_response = "Test response"
        self.run_user_turn_thoughts = ""
        self.run_user_turn_error: Exception | None = None
        self.run_user_turn_side_effects: list[str | Exception] = []
        self.create_next_session_error: Exception | None = None
        self.run_user_turn_calls: list[dict[str, Any]] = []
        self.rewind_empty_model_response_calls: list[dict[str, Any]] = []
        self.create_next_session_calls: list[dict[str, Any]] = []
        self.closed = False

    async def run_user_turn(
        self,
        *,
        locator: SessionLocator,
        message_text: str,
        state: dict[str, Any] | None = None,
        user_parts: Sequence[types.Part] | None = None,
        inference_profile: Any | None = None,
    ) -> str:
        self.run_user_turn_calls.append(
            {
                "locator": locator,
                "message_text": message_text,
                "state": state,
                "user_parts": user_parts,
                "inference_profile": inference_profile,
            }
        )
        if self.run_user_turn_side_effects:
            result = self.run_user_turn_side_effects.pop(0)
            if isinstance(result, Exception):
                raise result
            return result
        if self.run_user_turn_error is not None:
            raise self.run_user_turn_error
        return self.run_user_turn_response

    async def rewind_empty_model_response(
        self, *, locator: SessionLocator, invocation_id: str
    ) -> None:
        self.rewind_empty_model_response_calls.append(
            {"locator": locator, "invocation_id": invocation_id}
        )

    async def create_next_session(
        self, *, locator: SessionLocator, state: dict[str, Any] | None = None
    ) -> object:
        if self.create_next_session_error is not None:
            raise self.create_next_session_error
        self.create_next_session_calls.append({"locator": locator, "state": state})
        return SimpleNamespace(id="session-id")

    async def close(self) -> None:
        self.closed = True


def _make_bot(
    config: TelegramConfig | None = None,
    runtime: RecordingRuntime | None = None,
    *,
    file_path: str | None = "photos/photo.jpg",
    downloaded: bytes | None = None,
    voice_transcriber: Any = None,
    attach_api: bool = True,
) -> tuple[TelegramBot, RecordingRuntime, Any]:
    cfg = config or TelegramConfig.model_validate(
        {"TELEGRAM_ENABLED": True, "TELEGRAM_BOT_TOKEN": "test-token-123"}
    )
    rt = runtime if runtime is not None else RecordingRuntime()
    bot = TelegramBot(cfg, cast(AdkRuntime, rt), voice_transcriber=voice_transcriber)
    api = create_autospec(TelegramApiClient, instance=True, spec_set=True)
    api.send_chat_action = AsyncMock(return_value=True)
    api.send_message = AsyncMock(return_value=_msg())
    api.edit_message_text = AsyncMock(return_value=_msg())
    api.set_my_commands = AsyncMock(return_value=True)
    api.close = AsyncMock()
    api.get_file = AsyncMock(
        return_value={"file_path": file_path} if file_path is not None else {}
    )
    api.download_file = AsyncMock(
        return_value=_jpeg_bytes() if downloaded is None else downloaded
    )
    if attach_api:
        bot._api = api
    return bot, rt, api


@pytest.fixture
def telegram_config() -> TelegramConfig:
    return TelegramConfig.model_validate(
        {"TELEGRAM_ENABLED": True, "TELEGRAM_BOT_TOKEN": "test-token-123"}
    )


@pytest.fixture
def telegram_config_disabled() -> TelegramConfig:
    return TelegramConfig.model_validate(
        {"TELEGRAM_ENABLED": False, "TELEGRAM_BOT_TOKEN": None}
    )


@pytest.fixture
def runtime_recorder() -> RecordingRuntime:
    return RecordingRuntime()


@pytest.fixture
def mock_message() -> Message:
    return _msg(
        "Hello, bot!",
        chat_id=123456789,
        from_user={"id": 123456789, "first_name": "Test", "is_bot": False},
    )


def test_init_api_and_session_helpers(
    telegram_config: TelegramConfig,
    telegram_config_disabled: TelegramConfig,
    runtime_recorder: RecordingRuntime,
) -> None:
    bot = TelegramBot(telegram_config, cast(AdkRuntime, runtime_recorder))
    assert bot.config == telegram_config
    assert cast(Any, bot.runtime) is runtime_recorder
    assert bot._api is None
    api = bot.api
    assert isinstance(api, TelegramApiClient) and bot.api is api

    disabled_bot = TelegramBot(
        telegram_config_disabled, cast(AdkRuntime, runtime_recorder)
    )
    with pytest.raises(ValueError, match="TELEGRAM_BOT_TOKEN is required"):
        _ = disabled_bot.api

    assert bot._build_session_identity(
        chat_id="123", message_thread_id=None
    ) == TelegramSessionIdentity("chat-123", "telegram-chat-123", "telegram-chat-123")
    assert bot._build_session_identity(
        chat_id="123", message_thread_id=99
    ) == TelegramSessionIdentity(
        "chat-123-thread-99",
        "telegram-chat-123-thread-99",
        "telegram-chat-123-thread-99",
    )

    state = bot._build_session_state(
        chat_id="123",
        message_thread_id=99,
        conversation_key="chat-123-thread-99",
        sender_user_id=456,
    )
    assert state == {
        "user_id": "telegram-chat-123-thread-99",
        "telegram_chat_id": "123",
        "telegram_conversation_key": "chat-123-thread-99",
        "telegram_thread_id": "99",
        "temp:telegram_sender_user_id": "456",
    }


class TestTelegramApiClient:
    """Tests for TelegramApiClient request/transport/lifecycle paths."""

    async def test_client_lifecycle_and_url(self) -> None:
        client = TelegramApiClient("test-token")
        assert client._build_url("sendMessage") == (
            "https://api.telegram.org/bottest-token/sendMessage"
        )
        await client.close()
        first = await client._ensure_client()
        assert await client._ensure_client() is first
        await client.close()
        assert client._client is None
        await client.close()

        async with TelegramApiClient("test-token") as ctx_client:
            assert ctx_client._client is not None

    async def test_basic_api_methods_and_options(self) -> None:
        base_msg = {
            "message_id": 1,
            "date": _DEFAULT_DATE,
            "chat": {"id": 123, "type": "private"},
            "text": "Hello",
        }
        async with TelegramApiClient("test-token", timeout=5.0) as client:
            with patch.object(client, "_request") as req:
                req.return_value = base_msg
                assert (
                    await client.send_message(chat_id=123, text="Hello")
                ).message_id == 1

                await client.send_message(
                    chat_id=123,
                    text="Hello",
                    message_thread_id=1,
                    parse_mode=ParseMode.MARKDOWN_V2,
                    disable_notification=True,
                    protect_content=True,
                )
                assert req.call_args.args[1] == {
                    "chat_id": 123,
                    "text": "Hello",
                    "message_thread_id": 1,
                    "parse_mode": "MarkdownV2",
                    "disable_notification": True,
                    "protect_content": True,
                }

                req.return_value = {**base_msg, "text": "Edited"}
                edited = await client.edit_message_text(
                    chat_id=123,
                    message_id=1,
                    text="Edited",
                    parse_mode=ParseMode.MARKDOWN_V2,
                )
                assert edited.text == "Edited"
                assert req.call_args.args[1]["parse_mode"] == "MarkdownV2"

                req.return_value = [{"update_id": 1, "message": base_msg}]
                updates = await client.get_updates()
                assert len(updates) == 1 and updates[0].update_id == 1

                req.return_value = []
                await client.get_updates(
                    offset=100, limit=50, timeout=12, allowed_updates=["message"]
                )
                assert req.call_args.args[1] == {
                    "offset": 100,
                    "limit": 50,
                    "timeout": 12,
                    "allowed_updates": ["message"],
                }
                assert req.call_args.kwargs["timeout"] == 17.0

                req.return_value = True
                assert await client.delete_message(chat_id=123, message_id=1) is True
                assert (
                    await client.send_chat_action(
                        chat_id=123, action="typing", message_thread_id=5
                    )
                    is True
                )
                assert req.call_args.args[1]["message_thread_id"] == 5

                commands = [BotCommand(command="start", description="Start")]
                assert (
                    await client.set_my_commands(
                        commands, scope={"type": "default"}, language_code="en"
                    )
                    is True
                )
                assert req.call_args.args[1]["scope"] == {"type": "default"}
                assert req.call_args.args[1]["language_code"] == "en"

    async def test_request_http_responses_and_errors(self) -> None:
        async with TelegramApiClient("test-token") as client:
            with patch.object(client._client, "post") as post:
                resp = create_autospec(httpx.Response, instance=True)
                resp.status_code = 200
                resp.json.return_value = {"ok": True, "result": {"id": 123}}
                post.return_value = resp
                assert await client._request("getMe") == {"id": 123}

                resp.json.return_value = {
                    "ok": False,
                    "error_code": 400,
                    "description": "Bad Request: test error",
                }
                with pytest.raises(TelegramApiError, match="Bad Request"):
                    await client._request("sendMessage")

                resp.json.return_value = {
                    "ok": False,
                    "error_code": 429,
                    "description": "Too Many Requests",
                    "parameters": {"retry_after": 30},
                }
                with pytest.raises(TelegramApiError) as exc_info:
                    await client._request("sendMessage")
                assert exc_info.value.retry_after == 30

                resp.status_code = 400
                resp.text = "Bad Request"
                resp.json.side_effect = json.JSONDecodeError("err", "doc", 0)
                with pytest.raises(TelegramApiError, match="Bad Request"):
                    await client._request("someMethod", {})

                resp.json.side_effect = None
                resp.json.return_value = {"error": "bad"}
                with pytest.raises(TelegramApiError, match="Bad Request"):
                    await client._request("someMethod", {})


class TestSplitLongMessage:
    """Tests for split_long_message and _find_chunk_boundary."""

    def test_split_behaviors(self) -> None:
        assert split_long_message("") == []
        assert split_long_message(" " * 10, limit=5) == []
        assert split_long_message("Short message") == ["Short message"]
        exact = "A" * TELEGRAM_MESSAGE_LIMIT
        assert split_long_message(exact) == [exact]

        chunks = split_long_message(("A" * 100 + "\n\n" + "B" * 100) * 50)
        assert all(len(c) <= TELEGRAM_MESSAGE_LIMIT for c in chunks)

        hard = split_long_message("A" * (TELEGRAM_MESSAGE_LIMIT + 100))
        assert [len(c) for c in hard] == [TELEGRAM_MESSAGE_LIMIT, 100]

        for text in (
            "A" * 50 + "\n\n" + "B" * 5000,
            "A" * 50 + " https://example.com " + "B" * 5000,
        ):
            parts = split_long_message(text)
            assert len(parts) >= 2 and all(
                len(p) <= TELEGRAM_MESSAGE_LIMIT for p in parts
            )

        assert _find_chunk_boundary("A" * 100, 50) == 50
        assert _find_chunk_boundary("Hello\nWorld", 10) == 5
        assert _find_chunk_boundary("A" * 10, 5) == 5


class TestFormatForTelegram:
    """Tests for format_for_telegram conversion and escaping."""

    @pytest.mark.parametrize(
        ("source", "expected"),
        [
            ("", ""),
            ("This is **bold** text", r"This is *bold* text"),
            ("Text **bold**", r"Text *bold*"),
            ("**Hello_World**", r"*Hello\_World*"),
            ("Hello_World", r"Hello\_World"),
            ("**First** and **Second**", r"*First* and *Second*"),
            (
                "**bold** and ```code_with_special**```",
                r"*bold* and ```code_with_special**```",
            ),
            (
                "**bold** and `code_with_underscore`",
                r"*bold* and `code_with_underscore`",
            ),
            ("```code``` and **bold**", "```code``` and *bold*"),
            ("Line 1\n\nLine 2", "Line 1\n\nLine 2"),
            ("# Title", r"*Title*"),
            ("## Subtitle", r"*Subtitle*"),
            ("### Model Configuration", r"*Model Configuration*"),
            ("### Model_Config", r"*Model\_Config*"),
            ("* First item\n* Second item", "• First item\n• Second item"),
            ("- First item\n- Second item", "• First item\n• Second item"),
            ("+ First item\n+ Second item", "• First item\n• Second item"),
            ("  * Nested item", "  • Nested item"),
            (
                "### Features\n* Feature one\n* Feature two",
                "*Features*\n• Feature one\n• Feature two",
            ),
            (
                "### 1. Model Configuration\n\n"
                "The file handles model selection dynamically:\n\n"
                "* Dynamic Routing: It supports both native Google Gemini and OpenAI.\n"
                "* LiteLLM Integration: If an OPENAI_API_KEY is present.",
                r"*1\. Model Configuration*"
                + "\n\nThe file handles model selection dynamically:\n\n"
                r"• Dynamic Routing: It supports both native Google Gemini and OpenAI\."
                + "\n"
                r"• LiteLLM Integration: If an OPENAI\_API\_KEY is present\.",
            ),
            (
                "| Name | Value |\n| --- | ---: |\n| Alpha | 1 |\n| Beta | 2 |",
                "```\nName  | Value\n------+------\nAlpha | 1\nBeta  | 2\n```",
            ),
            (
                "Name | Value\n:--- | ---:\nAlpha | 1",
                "```\nName  | Value\n------+------\nAlpha | 1\n```",
            ),
            (
                "| Expression | Meaning |\n| --- | --- |\n| a\\|b | `x|y` |",
                "```\nExpression | Meaning\n"
                "-----------+--------\na|b        | \\`x|y\\`\n```",
            ),
            (
                "Name | Value\n--- | ---\nAlpha | a\\|",
                "```\nName  | Value\n------+------\nAlpha | a|\n```",
            ),
            (
                "| Expression | Meaning |\n| --- | --- |\n| ``a|b`` | literal |",
                "```\nExpression | Meaning\n"
                "-----------+--------\n\\`\\`a|b\\`\\`    | literal\n```",
            ),
            (
                "| Expression | Meaning |\n| --- | --- |\n| ``a `|` b`` | literal |",
                "```\nExpression  | Meaning\n"
                "------------+--------\n\\`\\`a \\`|\\` b\\`\\` | literal\n```",
            ),
            (
                "| Word | Other |\n| --- | --- |\n| 猫 | é |\n| Dog | long |",
                "```\nWord | Other\n-----+------\n猫   | é\nDog  | long\n```",
            ),
            (
                "```\n| Name | Value |\n| --- | --- |\n| Alpha | 1 |\n```",
                "```\n| Name | Value |\n| --- | --- |\n| Alpha | 1 |\n```",
            ),
            (
                "| Name | Value |\r\n| --- | --- |\r\n| Alpha | 1 |\r\nAfter\r\n",
                "```\r\nName  | Value\r\n------+------\r\n"
                "Alpha | 1\r\n```\r\nAfter\r\n",
            ),
            (
                "alpha | beta\nnot a separator | nope",
                "alpha \\| beta\nnot a separator \\| nope",
            ),
            ("```path\\with`tick```", "```path\\\\with\\`tick```"),
            (
                "**Bold with `inline` and ```code block```**",
                "*Bold with `inline` and ```code block```*",
            ),
        ],
    )
    def test_format_for_telegram_cases(self, source: str, expected: str) -> None:
        assert format_for_telegram(source) == expected

    def test_links_and_unclosed_bold(self) -> None:
        formatted = format_for_telegram("Visit [example.com](https://example.com)")
        assert "[" in formatted and "]" in formatted
        assert r"\*\*" in format_for_telegram("This is **unclosed bold")

    @pytest.mark.parametrize(
        "text",
        [
            "unclosed *bold",
            "unclosed _italic",
            "unclosed ~strike",
            "unclosed `code",
            "unclosed ```code block",
            "unclosed __underline",
            "unclosed ||spoiler",
        ],
    )
    def test_malformed_entities_degrade_to_plain(self, text: str) -> None:
        formatted = format_for_telegram(text)
        assert formatted == escape_markdown_plain(text)
        assert get_open_markdown_entities(formatted) == []

    @pytest.mark.parametrize(
        "text",
        [
            "*bold*",
            "_italic_",
            "~strike~",
            "`code`",
            "```code block```",
            "__underline__",
            "||spoiler||",
            r"escaped \* marker",
        ],
    )
    def test_balanced_entities_remain_closed(self, text: str) -> None:
        assert get_open_markdown_entities(format_for_telegram(text)) == []


class TestTelegramBotCommands:
    """Tests for Telegram bot command handling and command errors."""

    async def test_start_help_and_openai_model_examples(
        self, mock_message: Message
    ) -> None:
        bot, _, api = _make_bot()
        example = "gpt-6.1-terra"
        assert example in supported_model_ids()
        expected = f"/model <model-id> - Use an OpenAI model (e.g. {example})"

        await bot._handle_command(mock_message, "/start")
        start_kwargs = api.send_message.call_args.kwargs
        assert "Hello" in start_kwargs["text"]
        assert r"Hello\!" in start_kwargs["text"]
        assert r"assistant\." in start_kwargs["text"]
        assert r"/help \-" in start_kwargs["text"]
        assert start_kwargs["parse_mode"] == ParseMode.MARKDOWN_V2

        await bot._handle_command(mock_message, "/help")
        help_text = api.send_message.call_args.kwargs["text"]
        assert "Commands" in help_text

        for text in (start_kwargs["text"], help_text):
            plain = text.replace("\\", "")
            assert expected in plain and "OpenRouter" not in plain

        await bot._handle_command(mock_message, "/unknown")

    @pytest.mark.parametrize("command", ["/start", "/help"])
    async def test_start_and_help_api_error(
        self, mock_message: Message, command: str
    ) -> None:
        bot, _, api = _make_bot()
        api.send_message.side_effect = TelegramApiError("Failed", error_code=400)
        await bot._handle_command(mock_message, command)

    async def test_reset_command_success_and_error(self, mock_message: Message) -> None:
        bot, rt, api = _make_bot()
        await bot._handle_command(mock_message, "/reset")
        assert len(rt.create_next_session_calls) == 1

        api.send_message.reset_mock()
        api.send_message.side_effect = [
            TelegramApiError("Bad Gateway", error_code=502),
            None,
        ]
        await bot._handle_command(mock_message, "/reset")
        assert len(rt.create_next_session_calls) == 2
        assert api.send_message.await_count == 2
        assert "Session reset" in api.send_message.call_args.kwargs["text"]

        api.send_message.side_effect = None
        rt.create_next_session_error = RuntimeError("reset failed")
        await bot._handle_command(mock_message, "/reset")
        assert "couldn't reset" in api.send_message.call_args.kwargs["text"]


class TestTelegramBotMessageHandling:
    """Tests for Telegram bot message handling and empty-response retry."""

    async def test_handle_message_streams_and_redacts_logs(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.INFO)
        bot, rt, api = _make_bot()
        rt.run_user_turn_response = "Hello back!"

        await bot._handle_message(123456789, None, "private-shopping-message")
        api.send_chat_action.assert_called_once_with(
            chat_id=123456789, action="typing", message_thread_id=None
        )
        api.send_message.assert_called()
        assert "Received message from chat 123456789" in caplog.text
        assert "private-shopping-message" not in caplog.text

    async def test_handle_message_ignores_thoughts_and_handles_error(self) -> None:
        bot, rt, api = _make_bot()
        rt.run_user_turn_thoughts = "Let me think..."
        rt.run_user_turn_response = "Here is my answer."
        await bot._handle_message(123456789, None, "Hello!")
        sent = api.send_message.call_args.kwargs["text"].lower()
        assert "think" not in sent and "answer" in sent

        rt.run_user_turn_error = RuntimeError("runner failed")
        await bot._handle_message(123456789, 73, "Hello!")
        assert api.send_message.call_args.kwargs["message_thread_id"] == 73
        assert "error" in api.send_message.call_args.kwargs["text"].lower()

    @pytest.mark.parametrize(
        ("code", "notice"),
        [
            ("expired_secret_key", "expired"),
            ("invalid_api_key", "rejected"),
            ("workload_identity", "renew model access"),
        ],
    )
    async def test_provider_auth_failure_is_actionable_and_topic_scoped(
        self, code: str, notice: str, caplog: pytest.LogCaptureFixture
    ) -> None:
        bot, rt, api = _make_bot()
        rt.run_user_turn_error = ProviderAuthenticationError(status=401, code=code)
        await bot._handle_message(123, 77, "private request")
        assert len(rt.run_user_turn_calls) == 1
        api.send_message.assert_awaited_once()
        sent = api.send_message.await_args.kwargs
        assert sent["message_thread_id"] == 77 and sent["parse_mode"] is None
        assert notice in sent["text"] and "try again" not in sent["text"].lower()
        assert "private request" not in caplog.text + sent["text"]
        assert code not in sent["text"]

    async def test_empty_model_response_retry_and_bounds(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.WARNING)
        bot, rt, api = _make_bot()
        rt.run_user_turn_side_effects = [
            EmptyModelResponseError(
                "empty response",
                model="openai/test-model",
                provider="openai",
                invocation_id="empty-invocation",
            ),
            "Recovered response",
        ]
        await bot._handle_message(123456789, None, "same user message")
        assert [c["message_text"] for c in rt.run_user_turn_calls] == [
            "same user message",
            "same user message",
        ]
        assert rt.rewind_empty_model_response_calls == [
            {
                "locator": SessionLocator(
                    user_id="telegram-chat-123456789",
                    session_id_prefix="telegram-chat-123456789",
                ),
                "invocation_id": "empty-invocation",
            }
        ]
        assert "Recovered response" in api.send_message.call_args.kwargs["text"]
        for needle in (
            "model=openai/test-model",
            "provider=openai",
            "conversation_id=chat-123456789",
            "invocation_id=empty-invocation",
            "retry_count=1",
        ):
            assert needle in caplog.text

        bot2, rt2, api2 = _make_bot()
        rt2.run_user_turn_side_effects = [
            EmptyModelResponseError(
                "empty",
                model="openai/test-model",
                provider="openai",
                invocation_id="inv-1",
            ),
            EmptyModelResponseError(
                "empty",
                model="openai/test-model",
                provider="openai",
                invocation_id="inv-2",
            ),
        ]
        await bot2._handle_message(123456789, 77, "empty twice")
        assert len(rt2.run_user_turn_calls) == 2
        assert len(rt2.rewind_empty_model_response_calls) == 1
        assert "empty response" in api2.send_message.call_args.kwargs["text"]
        assert api2.send_message.call_args.kwargs["message_thread_id"] == 77
        assert "inv-2" in caplog.text

        bot3, rt3, _ = _make_bot()
        rt3.run_user_turn_side_effects = [
            EmptyModelResponseError(
                "empty after tool",
                model="openai/test-model",
                provider="openai",
                invocation_id="tool-inv",
                tool_calls_seen=True,
            )
        ]
        await bot3._handle_message(123456789, None, "do not repeat tools")
        assert len(rt3.run_user_turn_calls) == 1
        assert rt3.rewind_empty_model_response_calls == []
        assert "retryable=False" in caplog.text


class TestTelegramBotLifecycle:
    """Tests for Telegram bot startup, shutdown, command registration, and polling."""

    async def test_start_stop_and_transcriber_cleanup(
        self, telegram_config_disabled: TelegramConfig
    ) -> None:
        disabled, _, _ = _make_bot(telegram_config_disabled, attach_api=False)
        await disabled.start_polling()
        assert disabled._api is None

        bot, rt, api = _make_bot()
        await bot.start_polling()
        assert bot._running is True and bot._polling_task is not None
        await bot.stop()
        api.close.assert_called_once()
        assert rt.closed is True

        transcriber = create_autospec(
            CloudflareWhisperTranscriber, spec_set=True, instance=True
        )
        transcriber.close = AsyncMock()
        bot2, rt2, _ = _make_bot(voice_transcriber=transcriber, attach_api=False)
        await bot2.stop()
        transcriber.close.assert_awaited_once()
        assert rt2.closed is True

    async def test_start_polling_when_command_registration_times_out(self) -> None:
        bot, _, _ = _make_bot(attach_api=False)
        poll_started = asyncio.Event()

        def telegram_api(request: httpx.Request) -> httpx.Response:
            if request.url.path.endswith("/setMyCommands"):
                raise httpx.ReadTimeout("timeout", request=request)
            assert request.url.path.endswith("/getUpdates")
            poll_started.set()
            return httpx.Response(401)

        bot.api._client = httpx.AsyncClient(transport=httpx.MockTransport(telegram_api))
        try:
            await bot.start_polling()
            await asyncio.wait_for(poll_started.wait(), timeout=2)
        finally:
            await bot.stop()

    async def test_register_commands_success_and_error(self) -> None:
        bot, _, api = _make_bot()
        await bot._register_commands()
        commands = api.set_my_commands.call_args.args[0]
        assert len(commands) == 8 and commands[0].command == "start"
        assert {c.command for c in commands} >= {
            "app",
            "model",
            "thinking",
            "connect_gmail",
            "disconnect_gmail",
        }

        api.set_my_commands.side_effect = TelegramApiError("Failed", error_code=400)
        await bot._register_commands()

    async def test_polling_loop_flow_and_error_policies(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        bot, _, api = _make_bot()
        bot._running = False
        await bot._polling_loop()

        upd = _update(text="Hello")
        api.get_updates = AsyncMock(side_effect=[[upd], asyncio.CancelledError()])
        bot._handle_update = AsyncMock()  # type: ignore[method-assign]
        bot._running = True
        with pytest.raises(asyncio.CancelledError):
            await bot._polling_loop()
        if bot._background_tasks:
            await asyncio.gather(*bot._background_tasks)
        bot._handle_update.assert_called_once_with(upd)

        api.get_updates = AsyncMock(
            side_effect=[RuntimeError("Polling failed"), asyncio.CancelledError()]
        )
        with patch("asyncio.sleep", AsyncMock()), pytest.raises(asyncio.CancelledError):
            await bot._polling_loop()
        assert "Error in polling loop" in caplog.text

    @pytest.mark.parametrize("status", [401, 403])
    async def test_polling_fatal_telegram_error(self, caplog: Any, status: int) -> None:
        bot, _, api = _make_bot()
        api.get_updates = AsyncMock(
            side_effect=TelegramApiError("unauthorized", error_code=status)
        )
        bot._running = True
        await bot._polling_loop()
        api.get_updates.assert_awaited_once()
        assert "Fatal Telegram API error" in caplog.text

    @pytest.mark.parametrize("status", [400, 429])
    async def test_polling_survives_repeated_api_errors(
        self, caplog: Any, status: int
    ) -> None:
        bot, _, api = _make_bot()
        api.get_updates = AsyncMock(
            side_effect=[
                *[TelegramApiError("fail", error_code=status) for _ in range(5)],
                asyncio.CancelledError(),
            ]
        )
        bot._running = True
        with (
            patch("asyncio.sleep", autospec=True),
            pytest.raises(asyncio.CancelledError),
        ):
            await bot._polling_loop()
        assert api.get_updates.await_count == 6
        assert "Telegram polling still failing" in caplog.text

    async def test_polling_recovers_after_prolonged_telegram_outage(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        bot, _, _ = _make_bot(attach_api=False)
        offsets: list[int] = []
        responses = iter(
            [httpx.Response(502) for _ in range(13)]
            + [
                httpx.Response(200, json={"ok": True, "result": []}),
                httpx.Response(408),
                httpx.Response(200, json={"ok": True, "result": [{"update_id": 42}]}),
                httpx.Response(401),
            ]
        )

        def telegram_api(request: httpx.Request) -> httpx.Response:
            assert request.url.path.endswith("/getUpdates")
            offsets.append(json.loads(request.content)["offset"])
            if len(offsets) == 1:
                raise httpx.ReadTimeout("poll timed out", request=request)
            return next(responses)

        bot.api._client = httpx.AsyncClient(transport=httpx.MockTransport(telegram_api))
        bot._running = True
        try:
            with (
                patch("asyncio.sleep", autospec=True) as sleep,
                caplog.at_level(logging.INFO, logger="blacki.telegram.bot"),
            ):
                await bot._polling_loop()
        finally:
            await bot.stop()

        assert offsets == [0] * 17 + [43]
        assert [c.args[0] for c in sleep.await_args_list] == [
            *range(5, 60, 5),
            60,
            60,
            60,
            5,
        ]
        assert (
            "Telegram polling still failing after 5 consecutive errors" in caplog.text
        )
        assert "Telegram polling recovered after 14 consecutive errors" in caplog.text

    async def test_polling_respects_telegram_retry_after_and_recovers(
        self,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        bot, _, _ = _make_bot(attach_api=False)
        offsets = []

        def receive(request: httpx.Request) -> httpx.Response:
            offsets.append(json.loads(request.content)["offset"])
            if len(offsets) == 1:
                return httpx.Response(
                    200, json={"ok": True, "result": [{"update_id": 7}]}
                )
            if len(offsets) <= 7:
                return httpx.Response(
                    429,
                    json={
                        "ok": False,
                        "error_code": 429,
                        "parameters": {"retry_after": 91},
                    },
                )
            if len(offsets) == 8:
                return httpx.Response(200, json={"ok": True, "result": []})
            return httpx.Response(401)

        bot.api._client = httpx.AsyncClient(transport=httpx.MockTransport(receive))
        bot._running = True
        try:
            with (
                patch("asyncio.sleep", autospec=True) as sleep,
                caplog.at_level(logging.INFO),
            ):
                await bot._polling_loop()
        finally:
            await bot.stop()
        assert offsets == [0] + [8] * 8
        assert [c.args[0] for c in sleep.await_args_list] == [91] * 6
        assert "Telegram polling recovered after 6" in caplog.text

    async def test_polling_recovers_after_consecutive_unexpected_errors(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        bot, _, api = _make_bot()
        errors = [
            *[RuntimeError("unexpected") for _ in range(4)],
            TelegramApiError("bad gateway", error_code=502),
            *[RuntimeError("unexpected") for _ in range(4)],
            httpx.ReadTimeout("poll timed out"),
            *[RuntimeError("private-url") for _ in range(5)],
            asyncio.CancelledError(),
        ]
        api.get_updates = AsyncMock(side_effect=errors)
        bot._running = True
        with (
            patch("asyncio.sleep", autospec=True),
            pytest.raises(asyncio.CancelledError),
        ):
            await bot._polling_loop()
        assert api.get_updates.await_count == len(errors)
        assert "Telegram polling still failing" in caplog.text
        assert "private-url" not in caplog.text


class TestTelegramBotEdgeCases:
    """Tests for final-response delivery, update routing, and turn superseding."""

    async def test_send_final_response_edge_cases(self) -> None:
        bot, _, api = _make_bot()
        await bot._send_final_response(
            chat_id=123, message_thread_id=None, response_text=""
        )
        assert "apologize" in api.send_message.call_args.kwargs["text"]

        await bot._send_final_response(
            chat_id=123, message_thread_id=None, response_text="This is *unmatched"
        )
        assert api.send_message.call_args.kwargs["text"] == r"This is \*unmatched"
        assert api.send_message.call_args.kwargs["parse_mode"] == ParseMode.MARKDOWN_V2

        api.send_message = AsyncMock(
            side_effect=[
                TelegramApiError(
                    "HTTP 400: Bad Request: can't parse entities", error_code=400
                ),
                MagicMock(),
            ]
        )
        await bot._send_final_response(
            chat_id=123, message_thread_id=9, response_text="**Balanced but rejected**"
        )
        first, second = api.send_message.await_args_list
        assert first.kwargs["parse_mode"] == ParseMode.MARKDOWN_V2
        assert second.kwargs["parse_mode"] is None
        assert second.kwargs["text"] == first.kwargs["text"]

        api.send_message = AsyncMock(
            side_effect=TelegramApiError("Server unavailable", error_code=500)
        )
        with pytest.raises(TelegramApiError, match="Server unavailable"):
            await bot._send_final_response(
                chat_id=123, message_thread_id=None, response_text="Valid response"
            )
        api.send_message.assert_awaited_once()

    async def test_handle_update_dispatch_and_stop_background_tasks(self) -> None:
        bot, _, api = _make_bot()
        await bot._handle_update(_update(None))
        await bot._safe_handle_update(_update(None))
        api.send_message.assert_not_called()

        bot._handle_command = AsyncMock()  # type: ignore[method-assign]
        bot._handle_message = AsyncMock()  # type: ignore[method-assign]
        await bot._handle_update(_update(text="/start"))
        bot._handle_command.assert_called_once()

        await bot._handle_update(_update(_msg(None)))
        bot._handle_message.assert_not_called()

        await bot._handle_update(_update(text="Regular message"))
        bot._handle_message.assert_called_once_with(
            chat_id=123,
            message_thread_id=None,
            user_message="Regular message",
            sender_user_id=None,
        )

        bg_task = asyncio.create_task(asyncio.sleep(10))
        bot._background_tasks.add(bg_task)
        await bot.stop()
        assert bg_task.cancelled()

    async def test_safe_handle_update_cancellation_and_sequencing(self) -> None:
        bot, _, _ = _make_bot()
        upd = _update(text="Hello")
        bot._handle_update = AsyncMock()  # type: ignore[method-assign]

        async def long_task() -> None:
            try:
                await asyncio.sleep(10)
            except asyncio.CancelledError:
                await asyncio.sleep(0.01)
                raise

        existing = asyncio.create_task(long_task())
        bot._conversation_tasks["chat-123"] = existing
        task = asyncio.create_task(bot._safe_handle_update(upd))
        await asyncio.sleep(0.05)
        assert existing.cancelled()
        await task
        bot._handle_update.assert_awaited_once_with(upd)
        assert "chat-123" not in bot._conversation_tasks

        with patch("asyncio.current_task", return_value=None):
            await bot._safe_handle_update(upd)

        async def slow_handle(*_a: Any, **_kw: Any) -> None:
            await asyncio.sleep(10)

        bot._handle_update = slow_handle  # type: ignore[method-assign]
        cleanup = AsyncMock()
        with patch(
            "blacki.surfaces.telegram.bot.clear_telegram_progress_for_conversation",
            new=cleanup,
        ):
            t1 = asyncio.create_task(bot._safe_handle_update(upd))
            await asyncio.sleep(0.01)
            assert bot._conversation_tasks["chat-123"] == t1
            t1.cancel()
            with pytest.raises(asyncio.CancelledError):
                await t1
        cleanup.assert_awaited_once_with(123, None)
        assert "chat-123" not in bot._conversation_tasks

        t1 = asyncio.create_task(bot._safe_handle_update(upd))
        await asyncio.sleep(0.01)
        t2 = asyncio.create_task(bot._safe_handle_update(upd))
        await asyncio.sleep(0.01)
        t3 = asyncio.create_task(bot._safe_handle_update(upd))
        await asyncio.sleep(0.05)
        assert t1.cancelled() and t2.cancelled()
        assert bot._conversation_tasks["chat-123"] == t3
        t3.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t3


class TestRouteNonTextMessage:
    """Tests for _route_non_text_message method."""

    @pytest.mark.parametrize(
        ("field", "payload", "expected_name", "media_kind"),
        [
            (
                "document",
                {
                    "file_id": "doc123",
                    "file_unique_id": "u1",
                    "file_name": "report.pdf",
                },
                "report.pdf",
                "document",
            ),
            (
                "audio",
                {
                    "file_id": "aud123",
                    "file_unique_id": "u1",
                    "duration": 120,
                    "file_name": "song.mp3",
                },
                "song.mp3",
                "audio",
            ),
            (
                "video",
                {
                    "file_id": "vid123",
                    "file_unique_id": "u1",
                    "width": 1920,
                    "height": 1080,
                    "duration": 60,
                    "file_name": "clip.mp4",
                },
                "clip.mp4",
                "video",
            ),
        ],
    )
    async def test_routes_file_attachments(
        self, field: str, payload: dict[str, Any], expected_name: str, media_kind: str
    ) -> None:
        bot, _, _ = _make_bot()
        bot._handle_file_upload = AsyncMock()  # type: ignore[method-assign]
        extra: dict[str, Any] = {field: payload}
        await bot._route_non_text_message(_msg(**extra))
        bot._handle_file_upload.assert_called_once_with(
            chat_id=123,
            message_thread_id=None,
            file_id=payload["file_id"],
            file_unique_id="u1",
            file_name=expected_name,
            file_size=None,
            mime_type=None,
            media_kind=media_kind,
            caption=None,
            sender_user_id=None,
        )

    async def test_routes_photo_voice_and_unsupported(self) -> None:
        bot, _, _ = _make_bot()
        bot._handle_photo_upload = AsyncMock()  # type: ignore[method-assign]
        bot._handle_voice_upload = AsyncMock()  # type: ignore[method-assign]
        bot._handle_file_upload = AsyncMock()  # type: ignore[method-assign]

        await bot._route_non_text_message(
            _photo_msg(
                photos=[
                    {
                        "file_id": "small",
                        "file_unique_id": "u1",
                        "width": 100,
                        "height": 100,
                    },
                    {
                        "file_id": "large",
                        "file_unique_id": "u2",
                        "width": 800,
                        "height": 600,
                        "file_size": 2048,
                    },
                ]
            )
        )
        bot._handle_photo_upload.assert_called_once_with(
            chat_id=123,
            message_thread_id=None,
            file_id="large",
            file_unique_id="u2",
            file_size=2048,
            caption=None,
            sender_user_id=None,
        )

        await bot._route_non_text_message(
            _msg(voice={"file_id": "voi123", "file_unique_id": "u1", "duration": 10})
        )
        bot._handle_voice_upload.assert_called_once_with(
            chat_id=123,
            message_thread_id=None,
            file_id="voi123",
            file_size=None,
            mime_type=None,
            caption=None,
            sender_user_id=None,
        )

        await bot._route_non_text_message(_msg())
        bot._handle_file_upload.assert_not_called()


class TestHandleVoiceUpload:
    """Tests for transient voice-note transcription."""

    def _bot_with_transcriber(self) -> tuple[TelegramBot, Any, Any]:
        transcriber = create_autospec(
            CloudflareWhisperTranscriber, spec_set=True, instance=True
        )
        transcriber.transcribe = AsyncMock(return_value="Transcript text")
        transcriber.close = AsyncMock()
        bot, _, api = _make_bot(
            file_path="voice.ogg",
            downloaded=b"ogg-audio",
            voice_transcriber=transcriber,
        )
        return bot, transcriber, api

    @pytest.mark.parametrize(
        ("caption", "thread_id", "sender_id", "expected_msg"),
        [
            ("Summarize this", 77, 456, "Summarize this\n\nTranscript text"),
            ("   ", None, None, "Transcript text"),
        ],
    )
    async def test_transcribes_voice(
        self,
        caption: str,
        thread_id: int | None,
        sender_id: int | None,
        expected_msg: str,
    ) -> None:
        bot, transcriber, api = self._bot_with_transcriber()
        bot._handle_message = AsyncMock()  # type: ignore[method-assign]
        await bot._handle_voice_upload(
            chat_id=123,
            message_thread_id=thread_id,
            file_id="voice123",
            file_size=100,
            mime_type="audio/ogg",
            caption=caption,
            sender_user_id=sender_id,
        )
        api.get_file.assert_awaited_once_with("voice123")
        transcriber.transcribe.assert_awaited_once_with(b"ogg-audio")
        bot._handle_message.assert_awaited_once_with(
            chat_id=123,
            message_thread_id=thread_id,
            user_message=expected_msg,
            sender_user_id=sender_id,
        )

    async def test_voice_unconfigured_and_oversize(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("CLOUDFLARE_ACCOUNT_ID", raising=False)
        monkeypatch.delenv("CLOUDFLARE_API_TOKEN", raising=False)
        bot, _, api = _make_bot()
        await bot._handle_voice_upload(
            chat_id=123,
            message_thread_id=None,
            file_id="voice123",
            file_size=None,
            mime_type=None,
            caption=None,
        )
        assert "CLOUDFLARE_ACCOUNT_ID" in api.send_message.call_args.kwargs["text"]
        api.get_file.assert_not_awaited()

        bot2, transcriber, api2 = self._bot_with_transcriber()
        await bot2._handle_voice_upload(
            chat_id=123,
            message_thread_id=None,
            file_id="voice123",
            file_size=MAX_CLOUDFLARE_WHISPER_AUDIO_BYTES + 1,
            mime_type=None,
            caption=None,
        )
        assert "8 MB" in api2.send_message.call_args.kwargs["text"]
        api2.get_file.assert_not_awaited()
        transcriber.transcribe.assert_not_awaited()

    @pytest.mark.parametrize(
        ("file_info", "audio_bytes", "get_file_err", "transcribe_err", "expected"),
        [
            ({"file_path": "voice.ogg"}, b"", None, None, "failed to process"),
            ({"file_path": "voice.ogg"}, b"12345", None, None, "failed to process"),
            ({}, b"ogg", None, None, "failed to process"),
            (
                {"file_path": "voice.ogg"},
                b"ogg",
                RuntimeError("telegram detail"),
                None,
                "failed to process",
            ),
            (
                {"file_path": "voice.ogg"},
                b"ogg",
                None,
                CloudflareWhisperError("private provider response"),
                "couldn't transcribe",
            ),
        ],
    )
    async def test_voice_failure_paths(
        self,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
        file_info: dict[str, str],
        audio_bytes: bytes,
        get_file_err: Exception | None,
        transcribe_err: Exception | None,
        expected: str,
    ) -> None:
        import blacki.surfaces.telegram.bot as bot_module

        monkeypatch.setattr(bot_module, "MAX_CLOUDFLARE_WHISPER_AUDIO_BYTES", 4)
        bot, transcriber, api = self._bot_with_transcriber()
        api.get_file = AsyncMock(return_value=file_info, side_effect=get_file_err)
        api.download_file = AsyncMock(return_value=audio_bytes)
        if transcribe_err is not None:
            transcriber.transcribe = AsyncMock(side_effect=transcribe_err)

        await bot._handle_voice_upload(
            chat_id=123,
            message_thread_id=None,
            file_id="voice123",
            file_size=None,
            mime_type=None,
            caption=None,
        )
        assert expected in api.send_message.call_args.kwargs["text"]
        assert "private provider response" not in caplog.text


class TestHandlePhotoUpload:
    """Tests for native multimodal Telegram photo handling."""

    @pytest.mark.parametrize(
        ("caption", "expected_prompt"),
        [
            ("What is shown here?", "What is shown here?"),
            (None, "Describe this image."),
            ("   ", "Describe this image."),
        ],
    )
    async def test_photo_reaches_runtime_as_image_part(
        self, caption: str | None, expected_prompt: str
    ) -> None:
        image_bytes = _jpeg_bytes(b"telegram-jpeg")
        bot, rt, api = _make_bot(downloaded=image_bytes)
        with patch(
            "blacki.features.sandbox.manager.get_sandbox_manager"
        ) as get_manager:
            get_manager.return_value.config.enabled = False
            await bot._handle_photo_upload(
                chat_id=123,
                message_thread_id=7,
                file_id="photo123",
                file_size=len(image_bytes),
                caption=caption,
            )
        get_manager.assert_not_called()
        call = rt.run_user_turn_calls[0]
        assert call["message_text"] == expected_prompt
        assert isinstance(call["inference_profile"], InferenceProfile)
        parts = call["user_parts"]
        assert parts[0].text == expected_prompt
        assert parts[1].inline_data.mime_type == "image/jpeg"
        assert parts[1].inline_data.data == image_bytes
        api.send_message.assert_awaited_once()

    @pytest.mark.parametrize("r2_mode", ["success", "failure", "disabled"])
    async def test_photo_r2_is_best_effort_and_never_materializes(
        self, r2_mode: str
    ) -> None:
        image_bytes = _jpeg_bytes(b"native-photo")
        bot, rt, _ = _make_bot(downloaded=image_bytes)
        service = MagicMock()
        service.ingest = AsyncMock(
            return_value=IngestResult(None, "stored"),
            side_effect=RuntimeError("R2 unavailable")
            if r2_mode == "failure"
            else None,
        )
        with (
            patch(
                "blacki.features.user_files.user_files_enabled",
                return_value=r2_mode != "disabled",
            ),
            patch(
                "blacki.features.user_files.get_user_file_service", return_value=service
            ),
            patch("blacki.features.sandbox.manager.get_sandbox_manager") as get_manager,
        ):
            await bot._handle_photo_upload(
                chat_id=123,
                message_thread_id=None,
                file_id="photo",
                file_unique_id="photo-unique",
                file_size=len(image_bytes),
                caption="Inspect it",
                sender_user_id=456,
            )
        assert len(rt.run_user_turn_calls) == 1
        assert (
            rt.run_user_turn_calls[0]["user_parts"][1].inline_data.data == image_bytes
        )
        get_manager.assert_not_called()
        if r2_mode == "disabled":
            service.ingest.assert_not_awaited()
        else:
            assert service.ingest.await_args.kwargs["owner_id"] == "456"

    async def test_photo_rejects_oversize_and_redacts_runtime_errors(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        bot, rt, api = _make_bot()
        await bot._handle_photo_upload(
            chat_id=123,
            message_thread_id=None,
            file_id="large-photo",
            file_size=10 * 1024 * 1024 + 1,
            caption=None,
        )
        api.get_file.assert_not_awaited()
        assert rt.run_user_turn_calls == []
        assert "too large" in api.send_message.await_args.kwargs["text"]

        image = _jpeg_bytes(b"private-image-value")
        bot2, rt2, api2 = _make_bot(downloaded=image)
        rt2.run_user_turn_error = RuntimeError("model rejected image")
        await bot2._handle_photo_upload(
            chat_id=123,
            message_thread_id=None,
            file_id="photo123",
            file_size=len(image),
            caption="private caption value",
        )
        assert "private caption value" not in caplog.text
        assert "private-image-value" not in caplog.text
        assert "failed to process" in api2.send_message.await_args.kwargs["text"]

    @pytest.mark.parametrize(
        ("file_info", "downloaded"),
        [
            ({}, None),
            ({"file_path": "photos/empty.jpg"}, b""),
            ({"file_path": "photos/not-jpeg.jpg"}, b"not a jpeg"),
            ({"file_path": "photos/truncated.jpg"}, b"\xff\xd8\xff"),
            ({"file_path": "photos/png.jpg"}, _png_bytes()),
            (
                {"file_path": "photos/too-large.jpg"},
                b"\xff\xd8\xff" + b"x" * (10 * 1024 * 1024),
            ),
        ],
    )
    async def test_photo_rejects_invalid_downloads(
        self, file_info: dict[str, str], downloaded: bytes | None
    ) -> None:
        bot, rt, api = _make_bot(downloaded=downloaded or b"")
        api.get_file = AsyncMock(return_value=file_info)
        api.download_file = AsyncMock(return_value=downloaded)
        await bot._handle_photo_upload(
            chat_id=123,
            message_thread_id=None,
            file_id="p",
            file_size=None,
            caption=None,
        )
        assert rt.run_user_turn_calls == []
        assert "failed to process" in api.send_message.await_args.kwargs["text"]


class TestHandleFileUpload:
    """Tests for _handle_file_upload and image document upload paths."""

    async def test_file_upload_sandbox_disabled_and_success(self) -> None:
        bot, rt, api = _make_bot(
            file_path="documents/test.txt", downloaded=b"file content"
        )
        disabled_mgr, _ = _sandbox_manager(enabled=False)
        with patch(
            "blacki.features.sandbox.manager.get_sandbox_manager",
            return_value=disabled_mgr,
        ):
            await bot._handle_file_upload(123, None, "doc123", "test.txt", None)
        assert "Sandbox is not enabled" in api.send_message.call_args.kwargs["text"]

        mgr, sandbox = _sandbox_manager()
        with patch(
            "blacki.features.sandbox.manager.get_sandbox_manager", return_value=mgr
        ):
            await bot._handle_file_upload(
                123, None, "doc123", "../../etc/passwd", "Check"
            )
            await bot._handle_file_upload(123, None, "doc123", "test.txt", None)
            await bot._handle_file_upload(
                123,
                None,
                "doc123",
                "photo.png",
                None,
                file_unique_id="u1",
                file_size=12,
                mime_type="application/octet-stream",
            )

        sandbox.files.write_file.assert_any_await(
            "/workspace/uploads/passwd", b"file content"
        )
        assert "Caption" not in rt.run_user_turn_calls[1]["message_text"]
        assert "sandbox_view_image" in rt.run_user_turn_calls[2]["message_text"]

    async def test_file_upload_error_paths(self) -> None:
        bot, _, api = _make_bot(file_path=None)
        mgr, _ = _sandbox_manager()
        with patch(
            "blacki.features.sandbox.manager.get_sandbox_manager", return_value=mgr
        ):
            await bot._handle_file_upload(123, None, "doc123", "test.txt", None)
        assert "failed to process" in api.send_message.call_args.kwargs["text"]

        bot2, _, api2 = _make_bot(file_path="documents/test.txt", downloaded=b"data")
        err_mgr, _ = _sandbox_manager(sandbox_error="creation error")
        with patch(
            "blacki.features.sandbox.manager.get_sandbox_manager", return_value=err_mgr
        ):
            await bot2._handle_file_upload(123, None, "doc123", "test.txt", None)
        assert "failed to process" in api2.send_message.call_args.kwargs["text"]

    async def test_image_document_native_flow_and_errors(self) -> None:
        image_bytes = _jpeg_bytes()
        bot, rt, api = _make_bot(file_path="documents/photo", downloaded=image_bytes)
        mgr, sandbox = _sandbox_manager()
        with patch(
            "blacki.features.sandbox.manager.get_sandbox_manager", return_value=mgr
        ):
            await bot._handle_update(
                _update(
                    _msg(
                        from_user={"id": 123, "first_name": "Test", "is_bot": False},
                        document={
                            "file_id": "photo-doc",
                            "file_unique_id": "photo-unique",
                            "file_name": "photo.png",
                            "file_size": len(image_bytes),
                            "mime_type": "image/png",
                        },
                    )
                )
            )
        sandbox.files.write_file.assert_not_called()
        assert rt.run_user_turn_calls[0]["message_text"] == "Describe this image."
        assert (
            rt.run_user_turn_calls[0]["user_parts"][1].inline_data.mime_type
            == "image/jpeg"
        )

        bot2, rt2, api2 = _make_bot(file_path="documents/photo", downloaded=image_bytes)
        bot2._shield_attachment_ingest = AsyncMock(  # type: ignore[method-assign]
            return_value=(IngestResult(None, "temporary", "R2 unavailable"), None, None)
        )
        await bot2._handle_image_document_upload(
            chat_id=123,
            message_thread_id=None,
            file_id="doc",
            file_unique_id="u",
            file_name="photo.png",
            file_size=len(image_bytes),
            mime_type="image/png",
            caption="Read this",
            sender_user_id=456,
        )
        assert len(rt2.run_user_turn_calls) == 1
        assert "R2 unavailable" in api2.send_message.await_args_list[0].kwargs["text"]

        bot3, rt3, api3 = _make_bot()
        await bot3._handle_image_document_upload(
            chat_id=123,
            message_thread_id=None,
            file_id="large-doc",
            file_unique_id="u",
            file_name="large.png",
            file_size=10 * 1024 * 1024 + 1,
            mime_type="image/png",
            caption=None,
            sender_user_id=None,
        )
        api3.get_file.assert_not_awaited()
        assert rt3.run_user_turn_calls == []
        assert "too large" in api3.send_message.await_args.kwargs["text"]

    @pytest.mark.parametrize(
        ("file_info", "downloaded"),
        [
            ({}, None),
            ({"file_path": "documents/empty"}, b""),
            ({"file_path": "documents/large"}, b"x" * (10 * 1024 * 1024 + 1)),
        ],
    )
    async def test_image_document_download_failures(
        self, file_info: dict[str, str], downloaded: bytes | None
    ) -> None:
        bot, rt, api = _make_bot()
        api.get_file = AsyncMock(return_value=file_info)
        api.download_file = AsyncMock(return_value=downloaded)
        await bot._handle_image_document_upload(
            chat_id=123,
            message_thread_id=None,
            file_id="doc",
            file_unique_id="u",
            file_name="photo.png",
            file_size=1,
            mime_type="image/png",
            caption=None,
            sender_user_id=None,
        )
        assert rt.run_user_turn_calls == []
        assert "failed to process" in api.send_message.await_args.kwargs["text"]


class TestTelegramBotScheduledReminders:
    """Tests for scheduled reminder handling in Telegram bot."""

    async def test_scheduled_reminders_private_thread_fallback_and_invalid(
        self,
    ) -> None:
        bot, rt, api = _make_bot()
        rt.run_user_turn_response = "Done!"

        await bot.handle_scheduled_reminder(
            Reminder(
                id=1,
                user_id="telegram-chat-12345",
                message="Summarize news",
                trigger_time="2026-04-18T12:00:00+00:00",
                created_at="2026-04-18T10:00:00+00:00",
                private_telegram=True,
            )
        )
        assert (
            rt.run_user_turn_calls[0]["message_text"]
            == "[Scheduled Event] Summarize news"
        )
        assert "telegram_thread_id" not in rt.run_user_turn_calls[0]["state"]
        assert api.send_message.call_args.kwargs["text"] == "Done\\!"

        await bot.handle_scheduled_reminder(
            Reminder(
                id=2,
                user_id="telegram-chat--12345-thread-678",
                message="Group reminder",
                trigger_time="2026-04-18T12:00:00+00:00",
                created_at="2026-04-18T10:00:00+00:00",
            )
        )
        assert rt.run_user_turn_calls[1]["state"]["telegram_thread_id"] == "678"
        assert api.send_message.call_args.kwargs["message_thread_id"] == 678

        rt.run_user_turn_error = Exception("Agent crashed")
        await bot.handle_scheduled_reminder(
            Reminder(
                id=3,
                user_id="telegram-chat-12345-thread-678",
                message="Important! Notice.",
                trigger_time="2026-04-18T12:00:00+00:00",
                created_at="2026-04-18T10:00:00+00:00",
                private_telegram=True,
            )
        )
        fallback_text = api.send_message.call_args.kwargs["text"]
        assert (
            "Important\\! Notice\\." in fallback_text
            and "⏰ *Reminder*" in fallback_text
        )

        bot2, rt2, api2 = _make_bot()
        await bot2.handle_scheduled_reminder(
            Reminder(
                id=4,
                user_id="invalid-user-id",
                message="Test",
                trigger_time="2026-04-18T12:00:00+00:00",
                created_at="2026-04-18T10:00:00+00:00",
            )
        )
        assert rt2.run_user_turn_calls == []
        api2.send_message.assert_not_called()


async def test_attachment_ingest_and_materialization_paths() -> None:
    bot, _, _ = _make_bot()
    started, release = asyncio.Event(), asyncio.Event()

    async def durable_ingest(**_kw: Any):
        started.set()
        await release.wait()
        return IngestResult(None, "temporary"), None, None

    bot._store_and_materialize_attachment = durable_ingest  # type: ignore[method-assign]
    task = asyncio.create_task(
        bot._shield_attachment_ingest(
            state={},
            owner_id="123",
            display_name="file.pdf",
            media_kind="document",
            mime_type="application/pdf",
            telegram_file_unique_id="u",
            data=b"data",
        )
    )
    await started.wait()
    task.cancel()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await task

    bot2, _, _ = _make_bot()
    stored = StoredUserFile(
        "opaque-id", "report.pdf", "document", "application/pdf", 4, "now", "later"
    )
    service = MagicMock()
    service.ingest = AsyncMock(return_value=IngestResult(stored, "stored"))
    mgr, sandbox = _sandbox_manager()
    with (
        patch("blacki.features.user_files.user_files_enabled", return_value=True),
        patch("blacki.features.user_files.get_user_file_service", return_value=service),
        patch("blacki.features.sandbox.manager.get_sandbox_manager", return_value=mgr),
    ):
        ingest, path, error = await bot2._store_and_materialize_attachment(
            state={"user_id": "chat"},
            owner_id="123",
            display_name="../report.pdf",
            media_kind="document",
            mime_type="application/pdf",
            telegram_file_unique_id="u",
            data=b"data",
        )
    assert ingest.status == "stored"
    assert path == "/workspace/uploads/opaque-id-report.pdf" and error is None
    sandbox.files.write_file.assert_awaited_once_with(path, b"data")

    with (
        patch("blacki.features.user_files.user_files_enabled", return_value=True),
        patch(
            "blacki.features.user_files.get_user_file_service",
            side_effect=ValueError("missing credentials"),
        ),
        patch("blacki.features.sandbox.manager.get_sandbox_manager", return_value=mgr),
    ):
        ingest, path, error = await bot2._store_and_materialize_attachment(
            state={"user_id": "chat"},
            owner_id="123",
            display_name="report.pdf",
            media_kind="document",
            mime_type="application/pdf",
            telegram_file_unique_id="u",
            data=b"data",
        )
    assert ingest.status == "temporary" and "misconfigured" in (ingest.warning or "")
    assert path == "/workspace/uploads/report.pdf" and error is None

    disabled_mgr, _ = _sandbox_manager(enabled=False)
    with (
        patch("blacki.features.user_files.user_files_enabled", return_value=False),
        patch(
            "blacki.features.sandbox.manager.get_sandbox_manager",
            return_value=disabled_mgr,
        ),
    ):
        ingest, path, error = await bot2._store_and_materialize_attachment(
            state={"user_id": "chat"},
            owner_id="123",
            display_name="report.pdf",
            media_kind="document",
            mime_type="application/pdf",
            telegram_file_unique_id="u",
            data=b"data",
        )
    assert path is None and error == "Sandbox is disabled"


async def test_native_photo_and_file_r2_fallback_paths() -> None:
    image = _jpeg_bytes(b"image")
    stored = StoredUserFile(
        "id", "photo.jpg", "photo", "image/jpeg", len(image), "now", "later"
    )

    bot, rt, api = _make_bot(downloaded=image)
    bot._shield_attachment_ingest = AsyncMock(  # type: ignore[method-assign]
        return_value=(
            IngestResult(stored, "stored", "catalog warning"),
            None,
            "sandbox down",
        )
    )
    await bot._handle_photo_upload(
        chat_id=1,
        message_thread_id=None,
        file_id="p",
        file_size=len(image),
        caption=None,
        sender_user_id=7,
    )
    assert api.send_message.await_count == 2
    assert "catalog warning" in api.send_message.await_args_list[0].kwargs["text"]
    assert len(rt.run_user_turn_calls) == 1

    bot2, rt2, api2 = _make_bot(downloaded=image)
    api2.send_message = AsyncMock(side_effect=[RuntimeError("warn failed"), None])
    bot2._shield_attachment_ingest = AsyncMock(  # type: ignore[method-assign]
        return_value=(IngestResult(None, "temporary", "R2 unavailable"), None, None)
    )
    await bot2._handle_photo_upload(
        chat_id=1,
        message_thread_id=None,
        file_id="p",
        file_size=len(image),
        caption=None,
    )
    assert len(rt2.run_user_turn_calls) == 1 and api2.send_message.await_count == 2

    bot3, rt3, api3 = _make_bot(downloaded=image)
    started, release = asyncio.Event(), asyncio.Event()

    async def blocked(**_kw: Any) -> IngestResult:
        started.set()
        await release.wait()
        return IngestResult(None, "stored")

    service = MagicMock(ingest=AsyncMock(side_effect=blocked))
    with (
        patch("blacki.features.user_files.user_files_enabled", return_value=True),
        patch("blacki.features.user_files.get_user_file_service", return_value=service),
        patch(
            "blacki.surfaces.telegram.bot._NATIVE_IMAGE_STORAGE_TIMEOUT_SECONDS", 0.01
        ),
        patch("blacki.features.sandbox.manager.get_sandbox_manager") as get_manager,
    ):
        await bot3._handle_photo_upload(
            chat_id=1,
            message_thread_id=None,
            file_id="p",
            file_size=len(image),
            caption=None,
        )
    assert started.is_set() and len(rt3.run_user_turn_calls) == 1
    assert "timed out" in api3.send_message.await_args_list[0].kwargs["text"]
    get_manager.assert_not_called()
    release.set()

    bot4, _, _ = _make_bot()
    bot4._store_and_materialize_attachment = AsyncMock(  # type: ignore[method-assign]
        side_effect=RuntimeError("storage task failed")
    )
    ingest, spath, serr = await bot4._shield_attachment_ingest(
        state={},
        owner_id="1",
        display_name="photo.jpg",
        media_kind="photo",
        mime_type="image/jpeg",
        telegram_file_unique_id="u",
        data=image,
        materialize_in_sandbox=False,
        timeout_seconds=0.1,
    )
    assert ingest.status == "temporary" and "failed" in (ingest.warning or "")
    assert spath is None and serr is None
    with pytest.raises(RuntimeError, match="storage task failed"):
        await bot4._shield_attachment_ingest(
            state={},
            owner_id="1",
            display_name="photo.jpg",
            media_kind="photo",
            mime_type="image/jpeg",
            telegram_file_unique_id="u",
            data=image,
        )

    bot5, _, api5 = _make_bot(file_path="report.pdf", downloaded=b"data")
    bot5._shield_attachment_ingest = AsyncMock(  # type: ignore[method-assign]
        return_value=(IngestResult(stored, "stored", "warning"), None, "down")
    )
    with (
        patch("blacki.features.user_files.user_files_enabled", return_value=True),
        patch("blacki.features.sandbox.manager.get_sandbox_manager"),
    ):
        await bot5._handle_file_upload(
            1, None, "file", "report.pdf", None, sender_user_id=7
        )
    assert (
        "saved in durable storage"
        in api5.send_message.await_args_list[-1].kwargs["text"]
    )


@pytest.mark.parametrize(
    ("declared_size", "downloaded"),
    [
        (20 * 1024 * 1024 + 1, b"unused"),
        (None, b""),
        (None, b"x" * (20 * 1024 * 1024 + 1)),
    ],
)
async def test_file_rejects_declared_empty_and_actual_oversize_bytes(
    declared_size: int | None, downloaded: bytes
) -> None:
    bot, rt, api = _make_bot(file_path="file.bin", downloaded=downloaded)
    mgr, _ = _sandbox_manager()
    with patch("blacki.features.sandbox.manager.get_sandbox_manager", return_value=mgr):
        await bot._handle_file_upload(
            1, None, "file", "file.bin", None, file_size=declared_size
        )
    assert "failed to process" in api.send_message.await_args.kwargs["text"]
    assert rt.run_user_turn_calls == []


class TestTelegramBotPhotoAlbums:
    """Tests for multiple photo album (media_group_id) buffering and execution."""

    async def test_album_media_group_id_parsed_and_isolated(self) -> None:
        bot, rt, _ = _make_bot(downloaded=_jpeg_bytes(b"valid-jpeg"))
        msgs = [
            _photo_msg(
                "p1",
                unique_id="u1",
                message_id=1,
                chat_id=100,
                media_group_id="group-A",
                file_size=1000,
            ),
            _photo_msg(
                "p2",
                unique_id="u2",
                message_id=2,
                chat_id=100,
                thread_id=5,
                media_group_id="group-A",
                file_size=1000,
            ),
            _photo_msg(
                "p3",
                unique_id="u3",
                message_id=3,
                chat_id=200,
                chat_type="group",
                media_group_id="group-A",
                file_size=1000,
            ),
        ]
        tasks = [
            asyncio.create_task(bot._safe_handle_update(_update(m, update_id=i)))
            for i, m in enumerate(msgs, start=1)
        ]
        await asyncio.sleep(0.05)
        assert set(bot._album_buffer._buffers) == {
            (100, None, "group-A"),
            (100, 5, "group-A"),
            (200, None, "group-A"),
        }
        for album in list(bot._album_buffer._buffers.values()):
            bot._album_buffer._flush(album)
        await asyncio.gather(*tasks)
        assert len(rt.run_user_turn_calls) == 3

    async def test_album_single_and_split_polling_responses(self) -> None:
        imgs = {f"p{i}": _jpeg_bytes(f"image{i}".encode()) for i in (1, 2, 3)}
        bot, rt, api = _make_bot()
        api.get_file = AsyncMock(
            side_effect=lambda fid: {"file_path": f"photos/{fid}.jpg"}
        )
        api.download_file = AsyncMock(
            side_effect=lambda fp: next(v for k, v in imgs.items() if k in fp)
        )

        msgs = [
            _photo_msg(
                f"p{i}",
                unique_id=f"u{i}",
                message_id=i,
                media_group_id="album-1",
                caption="Trip photos" if i == 1 else None,
            )
            for i in (1, 2, 3)
        ]
        tasks = [
            asyncio.create_task(bot._safe_handle_update(_update(m, update_id=i)))
            for i, m in enumerate(msgs, start=1)
        ]
        await asyncio.sleep(0.05)
        assert len(bot._album_buffer._buffers[(123, None, "album-1")].messages) == 3
        await asyncio.sleep(1.1)
        await asyncio.gather(*tasks)

        call = rt.run_user_turn_calls[0]
        assert call["message_text"].startswith(
            "Trip photos\n\nThese are 3 separate images."
        )
        parts = call["user_parts"]
        assert len(parts) == 7
        assert [
            parts[2].inline_data.data,
            parts[4].inline_data.data,
            parts[6].inline_data.data,
        ] == [
            imgs["p1"],
            imgs["p2"],
            imgs["p3"],
        ]

        t1 = asyncio.create_task(
            bot._safe_handle_update(
                _update(
                    _photo_msg(
                        "p1", unique_id="u1", message_id=10, media_group_id="split"
                    ),
                    update_id=10,
                )
            )
        )
        await asyncio.sleep(0.2)
        t2 = asyncio.create_task(
            bot._safe_handle_update(
                _update(
                    _photo_msg(
                        "p2", unique_id="u2", message_id=11, media_group_id="split"
                    ),
                    update_id=11,
                )
            )
        )
        await asyncio.sleep(1.1)
        await asyncio.gather(t1, t2)
        assert rt.run_user_turn_calls[1]["message_text"].startswith(
            "Describe this image.\n\nThese are 2 separate images."
        )

    @pytest.mark.parametrize("storage_error", [False, True])
    async def test_album_storage_warning_or_error_keeps_inline_turn(
        self, storage_error: bool
    ) -> None:
        image = _jpeg_bytes(b"album-image")
        bot, rt, api = _make_bot(downloaded=image)
        bot._shield_attachment_ingest = AsyncMock(  # type: ignore[method-assign]
            side_effect=RuntimeError("R2 failed") if storage_error else None,
            return_value=(
                IngestResult(None, "temporary", "R2 unavailable"),
                None,
                None,
            ),
        )
        await bot._run_album_turn(
            _album("album-r2", [_photo_msg("p1", media_group_id="album-r2")])
        )
        assert len(rt.run_user_turn_calls) == 1
        assert rt.run_user_turn_calls[0]["user_parts"][-1].inline_data.data == image
        if storage_error:
            api.send_message.assert_awaited_once()
        else:
            assert (
                "R2 unavailable" in api.send_message.await_args_list[0].kwargs["text"]
            )

    async def test_album_limits_and_validation(self) -> None:
        # >10 photos
        bot, rt, api = _make_bot()
        tasks = [
            asyncio.create_task(
                bot._safe_handle_update(
                    _update(
                        _photo_msg(
                            f"p{i}",
                            unique_id=f"u{i}",
                            message_id=i + 1,
                            media_group_id="many",
                        ),
                        update_id=i + 1,
                    )
                )
            )
            for i in range(11)
        ]
        await asyncio.sleep(0.05)
        bot._album_buffer._flush(bot._album_buffer._buffers[(123, None, "many")])
        await asyncio.gather(*tasks)
        assert rt.run_user_turn_calls == []
        assert "too many photos" in api.send_message.await_args.kwargs["text"]

        # >20MB reported
        bot2, rt2, api2 = _make_bot()
        tasks2 = [
            asyncio.create_task(
                bot2._safe_handle_update(
                    _update(
                        _photo_msg(
                            f"p{i}",
                            unique_id=f"u{i}",
                            message_id=i + 1,
                            media_group_id="heavy",
                            file_size=8 * 1024 * 1024,
                        ),
                        update_id=i + 1,
                    )
                )
            )
            for i in range(3)
        ]
        await asyncio.sleep(0.05)
        bot2._album_buffer._flush(bot2._album_buffer._buffers[(123, None, "heavy")])
        await asyncio.gather(*tasks2)
        assert rt2.run_user_turn_calls == [] and api2.get_file.await_count == 0
        assert "too large" in api2.send_message.await_args.kwargs["text"]

        # >20MB downloaded
        prefix = _jpeg_bytes()
        bot3, rt3, api3 = _make_bot(
            downloaded=prefix + b"x" * (7_500_000 - len(prefix))
        )
        tasks3 = [
            asyncio.create_task(
                bot3._safe_handle_update(
                    _update(
                        _photo_msg(
                            f"p{i}",
                            unique_id=f"u{i}",
                            message_id=i + 1,
                            media_group_id="dl-big",
                        ),
                        update_id=i + 1,
                    )
                )
            )
            for i in range(3)
        ]
        await asyncio.sleep(0.05)
        bot3._album_buffer._flush(bot3._album_buffer._buffers[(123, None, "dl-big")])
        await asyncio.gather(*tasks3)
        assert rt3.run_user_turn_calls == []
        assert "failed to process" in api3.send_message.await_args.kwargs["text"]

        # Single >10MB photo, empty photo list + future resolution
        bot4, rt4, api4 = _make_bot()
        await bot4._handle_album_turn(
            _album(
                "one-big",
                [
                    _photo_msg(
                        "p1", media_group_id="one-big", file_size=10 * 1024 * 1024 + 1
                    )
                ],
            )
        )
        assert "too large" in api4.send_message.await_args.kwargs["text"]

        fut: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        await bot4._handle_album_turn(
            _album(
                "empty-p", [_photo_msg(media_group_id="empty-p", photos=[])], future=fut
            )
        )
        assert fut.done() and fut.result() is None
        assert "failed to process" in api4.send_message.await_args.kwargs["text"]
        assert rt4.run_user_turn_calls == []

    @pytest.mark.parametrize(
        ("file_info", "downloaded"),
        [
            ({}, None),
            ({"file_path": "photos/empty.jpg"}, b""),
            ({"file_path": "photos/not-jpeg.jpg"}, b"not a jpeg"),
            ({"file_path": "photos/truncated.jpg"}, b"\xff\xd8\xff"),
            (
                {"file_path": "photos/too-large.jpg"},
                b"\xff\xd8\xff" + b"x" * (10 * 1024 * 1024),
            ),
        ],
    )
    async def test_album_rejects_invalid_downloads(
        self, file_info: dict[str, str], downloaded: bytes | None
    ) -> None:
        bot, rt, api = _make_bot()
        api.get_file = AsyncMock(return_value=file_info)
        api.download_file = AsyncMock(return_value=downloaded)
        await bot._handle_album_turn(
            _album("invalid-dl", [_photo_msg("p1", media_group_id="invalid-dl")])
        )
        assert rt.run_user_turn_calls == []
        assert "failed to process" in api.send_message.await_args.kwargs["text"]

    async def test_album_whitespace_caption_privacy_stop_and_ordering(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        img = _jpeg_bytes(b"secret-image-content")
        bot, rt, _ = _make_bot(downloaded=img)

        await bot._handle_album_turn(
            _album("ws", [_photo_msg("p1", media_group_id="ws", caption="   ")])
        )
        assert rt.run_user_turn_calls[0]["message_text"].startswith(
            "Describe this image.\n\nThese are 1 separate images."
        )

        # Privacy on failure
        rt.run_user_turn_error = RuntimeError("model error")
        await bot._handle_album_turn(
            _album(
                "sec",
                [_photo_msg("p1", media_group_id="sec", caption="secret-caption")],
            )
        )
        assert "secret-caption" not in caplog.text
        assert "secret-image-content" not in caplog.text
        rt.run_user_turn_error = None

        # Stop cancels buffered albums
        stop_bot, _, _ = _make_bot()
        stop_task = asyncio.create_task(
            stop_bot._safe_handle_update(
                _update(_photo_msg("p1", media_group_id="stopping"))
            )
        )
        await asyncio.sleep(0.05)
        assert len(stop_bot._album_buffer._buffers) == 1
        await stop_bot.stop()
        assert len(stop_bot._album_buffer._buffers) == 0
        with pytest.raises(asyncio.CancelledError):
            await stop_task

        # Album followed by text during debounce preserves order
        ord_bot, ord_rt, _ = _make_bot(downloaded=img)
        album_task = asyncio.create_task(
            ord_bot._safe_handle_update(
                _update(
                    _photo_msg(
                        "p1", message_id=1, media_group_id="p1", caption="Album caption"
                    ),
                    update_id=1,
                )
            )
        )
        await asyncio.sleep(0.05)
        assert (123, None, "p1") in ord_bot._album_buffer._buffers
        text_task = asyncio.create_task(
            ord_bot._safe_handle_update(
                _update(_msg("Text during debounce", message_id=2), update_id=2)
            )
        )
        await asyncio.gather(album_task, text_task)
        assert ord_rt.run_user_turn_calls[0]["message_text"].startswith("Album caption")
        assert ord_rt.run_user_turn_calls[1]["message_text"] == "Text during debounce"

    async def test_media_serialization_and_flushed_album_branches(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        # Later media does not cancel older media; two media turns are serialized
        bot, rt, _ = _make_bot(downloaded=_jpeg_bytes(b"image"))
        first_started, second_started = asyncio.Event(), asyncio.Event()
        release_first, release_second = asyncio.Event(), asyncio.Event()
        active, max_active = 0, 0

        async def slow_turn(**kwargs: Any) -> str:
            nonlocal active, max_active
            rt.run_user_turn_calls.append(kwargs)
            active += 1
            max_active = max(max_active, active)
            if len(rt.run_user_turn_calls) == 1:
                first_started.set()
                await release_first.wait()
            else:
                second_started.set()
                await release_second.wait()
            active -= 1
            return "media response"

        rt.run_user_turn = slow_turn  # type: ignore[method-assign]
        t1 = asyncio.create_task(
            bot._process_flushed_album(
                _album(
                    "one",
                    [_photo_msg("p1", message_id=1, media_group_id="one")],
                    created_seq=1,
                )
            )
        )
        await first_started.wait()
        t2 = asyncio.create_task(
            bot._process_flushed_album(
                _album(
                    "two",
                    [_photo_msg("p2", message_id=2, media_group_id="two")],
                    created_seq=2,
                )
            )
        )
        await asyncio.sleep(0.05)
        assert not second_started.is_set() and max_active == 1
        release_first.set()
        await second_started.wait()
        assert max_active == 1
        release_second.set()
        await asyncio.gather(t1, t2)
        assert len(rt.run_user_turn_calls) == 2

        # _process_flushed_album edge branches
        bot2, _, _ = _make_bot()
        bot2._handle_album_turn = AsyncMock()  # type: ignore[method-assign]
        with patch("asyncio.current_task", return_value=None):
            await bot2._process_flushed_album(_album("b1", created_seq=1))

        async def hang(*_a: Any, **_kw: Any) -> None:
            await asyncio.sleep(10)

        bot2._handle_album_turn = hang  # type: ignore[method-assign]
        fut: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        ctask = asyncio.create_task(
            bot2._process_flushed_album(_album("b2", future=fut, created_seq=2))
        )
        await asyncio.sleep(0.01)
        ctask.cancel()
        with pytest.raises(asyncio.CancelledError):
            await ctask
        assert fut.done()

        bot2._handle_album_turn = AsyncMock(side_effect=RuntimeError("boom"))  # type: ignore[method-assign]
        with pytest.raises(RuntimeError, match="boom"):
            await bot2._process_flushed_album(_album("b3", created_seq=3))

        async def replace_task(*_a: Any, **_kw: Any) -> None:
            bot2._conversation_tasks["chat-123"] = asyncio.create_task(
                asyncio.sleep(0.1)
            )

        bot2._handle_album_turn = replace_task  # type: ignore[method-assign]
        await bot2._process_flushed_album(_album("b4", created_seq=4))
        assert "chat-123" in bot2._conversation_tasks
        bot2._conversation_tasks["chat-123"].cancel()
        with pytest.raises(asyncio.CancelledError):
            await bot2._conversation_tasks["chat-123"]

        # Active album future branches in _safe_handle_update
        bot3, rt3, _ = _make_bot()
        loop = asyncio.get_running_loop()
        text_msg = _msg("Hello text")

        bot3._album_buffer._buffers[(123, None, "no-fut")] = _album(
            "no-fut", future=None
        )
        await bot3._safe_handle_update(_update(text_msg, update_id=1))
        assert len(rt3.run_user_turn_calls) == 1

        err_fut: asyncio.Future[None] = loop.create_future()
        err_fut.set_exception(RuntimeError("album failed"))
        bot3._album_buffer._buffers[(123, None, "err-fut")] = _album(
            "err-fut", future=err_fut
        )
        with caplog.at_level(logging.WARNING, logger="blacki.telegram.bot"):
            await bot3._safe_handle_update(_update(text_msg, update_id=2))
        assert len(rt3.run_user_turn_calls) == 2
        assert "Album buffer wait suppressed error" in caplog.text

        bot3._album_buffer._buffers[(123, None, "c-fut")] = _album(
            "c-fut", future=loop.create_future()
        )
        wait_task = asyncio.create_task(
            bot3._safe_handle_update(_update(text_msg, update_id=3))
        )
        await asyncio.sleep(0.01)
        wait_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await wait_task
        bot3._album_buffer._buffers.pop((123, None, "c-fut"), None)

        pre_cancelled: asyncio.Future[None] = loop.create_future()
        pre_cancelled.cancel()
        bot3._album_buffer._buffers[(123, None, "pre-c")] = _album(
            "pre-c", future=pre_cancelled
        )
        await bot3._safe_handle_update(_update(text_msg, update_id=4))
        assert len(rt3.run_user_turn_calls) == 3
