"""Tests for Telegram API client."""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from blacki.surfaces.telegram.api import TelegramApiClient, TelegramApiError
from blacki.surfaces.telegram.types import (
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Message,
    ParseMode,
)

_BASE_MESSAGE: dict[str, Any] = {
    "message_id": 42,
    "date": "2024-01-01T00:00:00Z",
    "chat": {"id": 123, "type": "private"},
}
MINIAPP_MENU_BUTTON = {
    "type": "web_app",
    "text": "Open app",
    "web_app": {"url": "https://app.example.test/miniapp/"},
}
_UPLOAD_METHODS = [
    ("send_document", "sendDocument", "document_bytes", "document", "test.txt", None),
    ("send_photo", "sendPhoto", "photo_bytes", "photo", "test.png", None),
    ("send_audio", "sendAudio", "audio_bytes", "audio", "speech.mp3", "audio/mpeg"),
]


@contextmanager
def _mock_post(
    client: TelegramApiClient,
    *,
    status_code: int = 200,
    json_body: Any = None,
    json_error: Exception | None = None,
    text: str = "",
) -> Iterator[AsyncMock]:
    response = MagicMock(status_code=status_code, text=text)
    if json_error is not None:
        response.json.side_effect = json_error
    else:
        response.json.return_value = (
            {"ok": True, "result": _BASE_MESSAGE} if json_body is None else json_body
        )
    http_client = AsyncMock()
    http_client.post = AsyncMock(return_value=response)
    with patch.object(client, "_ensure_client", AsyncMock(return_value=http_client)):
        yield http_client


class TestTelegramApiClient:
    """Tests for TelegramApiClient."""

    def test_build_file_url(self) -> None:
        client = TelegramApiClient("my-token")
        assert (
            client._build_file_url("documents/file.txt")
            == "https://api.telegram.org/file/botmy-token/documents/file.txt"
        )

    @pytest.mark.parametrize(
        ("raw_result", "expected"),
        [
            (
                {"file_id": "abc", "file_path": "documents/file.txt"},
                {"file_id": "abc", "file_path": "documents/file.txt"},
            ),
            ("not_a_dict", {}),
        ],
    )
    async def test_get_file(self, raw_result: Any, expected: dict[str, Any]) -> None:
        client = TelegramApiClient("token")
        with patch.object(client, "_request", AsyncMock(return_value=raw_result)):
            assert await client.get_file("abc") == expected

    async def test_download_file(self) -> None:
        client = TelegramApiClient("token")
        response = MagicMock(content=b"file bytes")
        http_client = AsyncMock()
        http_client.get = AsyncMock(return_value=response)

        with patch.object(
            client, "_ensure_client", AsyncMock(return_value=http_client)
        ):
            assert await client.download_file("documents/file.txt") == b"file bytes"

        http_client.get.assert_called_once_with(
            "https://api.telegram.org/file/bottoken/documents/file.txt", timeout=30.0
        )

    @pytest.mark.parametrize(
        ("method", "endpoint", "bytes_arg", "file_field", "filename", "content_type"),
        _UPLOAD_METHODS,
    )
    async def test_send_file_with_optional_fields(
        self,
        method: str,
        endpoint: str,
        bytes_arg: str,
        file_field: str,
        filename: str,
        content_type: str | None,
    ) -> None:
        client = TelegramApiClient("token")
        with _mock_post(client) as http_client:
            result = await getattr(client, method)(
                chat_id=-123,
                **{bytes_arg: b"payload"},
                filename=filename,
                caption="Caption",
                message_thread_id=77,
                parse_mode=ParseMode.HTML,
            )

        assert isinstance(result, Message)
        assert result.message_id == 42
        call = http_client.post.await_args
        assert call.args == (f"https://api.telegram.org/bottoken/{endpoint}",)
        assert call.kwargs["data"] == {
            "chat_id": -123,
            "caption": "Caption",
            "message_thread_id": 77,
            "parse_mode": "HTML",
        }
        expected_tuple = (
            (filename, b"payload", content_type)
            if content_type
            else (filename, b"payload")
        )
        assert call.kwargs["files"] == {file_field: expected_tuple}
        assert call.kwargs["timeout"] == 30.0

    @pytest.mark.parametrize(
        ("method", "_endpoint", "bytes_arg", "_field", "filename", "_ct"),
        _UPLOAD_METHODS,
    )
    async def test_send_file_required_fields_only(
        self,
        method: str,
        _endpoint: str,
        bytes_arg: str,
        _field: str,
        filename: str,
        _ct: str | None,
    ) -> None:
        client = TelegramApiClient("token")
        with _mock_post(client) as http_client:
            result = await getattr(client, method)(
                chat_id=123, **{bytes_arg: b"payload"}, filename=filename
            )

        assert isinstance(result, Message)
        assert http_client.post.await_args.kwargs["data"] == {"chat_id": 123}

    @pytest.mark.parametrize(
        ("method", "_endpoint", "bytes_arg", "_field", "filename", "_ct"),
        _UPLOAD_METHODS,
    )
    @pytest.mark.parametrize(
        ("status_code", "json_body", "json_error", "text", "expected"),
        [
            (400, {"description": "Bad Request"}, None, "raw error", "Bad Request"),
            (500, None, ValueError("not json"), "raw error text", "raw error text"),
        ],
    )
    async def test_send_file_http_error(
        self,
        method: str,
        _endpoint: str,
        bytes_arg: str,
        _field: str,
        filename: str,
        _ct: str | None,
        status_code: int,
        json_body: Any,
        json_error: Exception | None,
        text: str,
        expected: str,
    ) -> None:
        client = TelegramApiClient("token")
        with (
            _mock_post(
                client,
                status_code=status_code,
                json_body=json_body,
                json_error=json_error,
                text=text,
            ),
            pytest.raises(TelegramApiError, match=expected),
        ):
            await getattr(client, method)(
                chat_id=123, **{bytes_arg: b"payload"}, filename=filename
            )

    @pytest.mark.parametrize(
        ("method", "_endpoint", "bytes_arg", "_field", "filename", "_ct"),
        _UPLOAD_METHODS,
    )
    @pytest.mark.parametrize(
        ("description", "parameters", "expected", "retry_after"),
        [
            ("Forbidden", None, "Forbidden", None),
            ("Too Many Requests", {"retry_after": 30}, "Too Many Requests", 30),
            (None, None, "Unknown Telegram API error", None),
        ],
    )
    async def test_send_file_api_not_ok(
        self,
        method: str,
        _endpoint: str,
        bytes_arg: str,
        _field: str,
        filename: str,
        _ct: str | None,
        description: str | None,
        parameters: dict[str, int] | None,
        expected: str,
        retry_after: int | None,
    ) -> None:
        client = TelegramApiClient("token")
        body: dict[str, Any] = {
            "ok": False,
            "description": description,
            "error_code": 429 if parameters else 403,
        }
        if parameters is not None:
            body["parameters"] = parameters
        with (
            _mock_post(client, json_body=body),
            pytest.raises(TelegramApiError, match=expected) as exc_info,
        ):
            await getattr(client, method)(
                chat_id=123, **{bytes_arg: b"payload"}, filename=filename
            )

        assert exc_info.value.retry_after == retry_after

    @pytest.mark.parametrize(
        ("kwargs", "expected_params"),
        [
            (
                {
                    "text": "Hello",
                    "show_alert": True,
                    "url": "https://example.com",
                    "cache_time": 60,
                },
                {
                    "callback_query_id": "query123",
                    "text": "Hello",
                    "show_alert": True,
                    "url": "https://example.com",
                    "cache_time": 60,
                },
            ),
            ({}, {"callback_query_id": "query123"}),
        ],
    )
    async def test_answer_callback_query(
        self, kwargs: dict[str, Any], expected_params: dict[str, Any]
    ) -> None:
        client = TelegramApiClient("token")
        with patch.object(client, "_request", AsyncMock(return_value=True)) as mock_req:
            assert await client.answer_callback_query("query123", **kwargs) is True
            mock_req.assert_called_once_with("answerCallbackQuery", expected_params)

    @pytest.mark.parametrize(
        ("method", "endpoint", "extra_kwargs"),
        [
            ("send_message", "sendMessage", {}),
            ("edit_message_text", "editMessageText", {"message_id": 1}),
        ],
    )
    async def test_message_methods_with_reply_markup(
        self, method: str, endpoint: str, extra_kwargs: dict[str, Any]
    ) -> None:
        client = TelegramApiClient("token")
        markup = InlineKeyboardMarkup(
            inline_keyboard=[[InlineKeyboardButton(text="Btn", callback_data="cb")]]
        )
        with patch.object(
            client, "_request", AsyncMock(return_value=_BASE_MESSAGE)
        ) as mock_req:
            await getattr(client, method)(
                chat_id=123, text="text", reply_markup=markup, **extra_kwargs
            )

        req_method, req_params = mock_req.call_args.args
        assert req_method == endpoint
        assert req_params["reply_markup"]["inline_keyboard"][0][0]["text"] == "Btn"


@pytest.mark.parametrize(
    ("chat_id", "expected_params"),
    [
        (None, {"menu_button": MINIAPP_MENU_BUTTON}),
        (42, {"menu_button": MINIAPP_MENU_BUTTON, "chat_id": 42}),
    ],
)
async def test_set_chat_menu_button_posts_web_app_payload(
    chat_id: int | None, expected_params: dict[str, Any]
) -> None:
    """The menu button call must send the web_app payload, scoped only if asked."""
    async with TelegramApiClient("test-token") as client:
        with patch.object(
            client, "_request", autospec=True, return_value=True
        ) as request:
            result = await client.set_chat_menu_button(
                menu_button=MINIAPP_MENU_BUTTON, chat_id=chat_id
            )

    assert result is True
    request.assert_awaited_once_with("setChatMenuButton", expected_params)
