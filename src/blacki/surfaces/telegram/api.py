"""Low-level HTTP client for Telegram Bot API (version 9.5+) using httpx."""

import logging
from typing import Any

import httpx
from pydantic import ValidationError

from .types import BotCommand, Message, ParseMode, ReplyMarkup, TelegramResponse, Update

logger = logging.getLogger(__name__)

TELEGRAM_API_BASE = "https://api.telegram.org/bot{token}/{method}"
TELEGRAM_API_TIMEOUT = 30.0
LONG_POLL_TIMEOUT_BUFFER_SEC = 5.0


class TelegramApiError(Exception):
    """Exception raised when a Telegram API call fails."""

    def __init__(
        self,
        message: str,
        error_code: int | None = None,
        retry_after: int | None = None,
    ) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.retry_after = retry_after


def _omit_none(params: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in params.items() if value is not None}


def _raise_for_error_response(response: httpx.Response) -> None:
    if response.status_code < 400:
        return
    delay = None
    try:
        body = response.json()
        error_msg = body.get("description", response.text)
        delay = body.get("parameters", {}).get("retry_after")
    except (ValueError, AttributeError):
        error_msg = response.text
    raise TelegramApiError(
        message=f"HTTP {response.status_code}: {error_msg}",
        error_code=response.status_code,
        retry_after=delay if type(delay) is int and delay > 0 else None,
    )


def _parse_response(response: httpx.Response) -> Any:
    _raise_for_error_response(response)
    parsed = TelegramResponse.model_validate(response.json())
    if not parsed.ok:
        raise TelegramApiError(
            message=parsed.description or "Unknown Telegram API error",
            error_code=parsed.error_code,
            retry_after=parsed.parameters.retry_after if parsed.parameters else None,
        )
    return parsed.result


class TelegramApiClient:
    """Direct HTTP client for Telegram Bot API."""

    def __init__(self, token: str, *, timeout: float = TELEGRAM_API_TIMEOUT) -> None:
        self.token = token
        self.timeout = timeout
        self._client: httpx.AsyncClient | None = None

    async def __aenter__(self) -> "TelegramApiClient":
        await self._ensure_client()
        return self

    async def __aexit__(self, *args: Any) -> None:
        await self.close()

    async def _ensure_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=self.timeout)
        return self._client

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    def _build_url(self, method: str) -> str:
        return TELEGRAM_API_BASE.format(token=self.token, method=method)

    def _build_file_url(self, file_path: str) -> str:
        return f"https://api.telegram.org/file/bot{self.token}/{file_path}"

    async def _request(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        *,
        timeout: float | None = None,
    ) -> Any:
        client = await self._ensure_client()
        response = await client.post(
            self._build_url(method),
            json=params,
            timeout=self.timeout if timeout is None else timeout,
        )
        return _parse_response(response) or {}

    async def get_file(self, file_id: str) -> dict[str, Any]:
        """Get file info by file_id."""
        result = await self._request("getFile", {"file_id": file_id})
        return result if isinstance(result, dict) else {}

    async def download_file(self, file_path: str) -> bytes:
        """Download a file by file_path."""
        client = await self._ensure_client()
        response = await client.get(
            self._build_file_url(file_path), timeout=self.timeout
        )
        response.raise_for_status()
        return response.content

    async def send_photo(
        self,
        chat_id: int | str,
        photo_bytes: bytes,
        filename: str,
        *,
        caption: str | None = None,
        message_thread_id: int | None = None,
        parse_mode: ParseMode | None = None,
    ) -> Message:
        """Send a photo to a chat."""
        return await self._send_file(
            "sendPhoto",
            {"photo": (filename, photo_bytes)},
            chat_id,
            caption=caption,
            message_thread_id=message_thread_id,
            parse_mode=parse_mode,
        )

    async def send_document(
        self,
        chat_id: int | str,
        document_bytes: bytes,
        filename: str,
        *,
        caption: str | None = None,
        message_thread_id: int | None = None,
        parse_mode: ParseMode | None = None,
    ) -> Message:
        """Send a document to a chat."""
        return await self._send_file(
            "sendDocument",
            {"document": (filename, document_bytes)},
            chat_id,
            caption=caption,
            message_thread_id=message_thread_id,
            parse_mode=parse_mode,
        )

    async def send_audio(
        self,
        chat_id: int | str,
        audio_bytes: bytes,
        filename: str,
        *,
        caption: str | None = None,
        message_thread_id: int | None = None,
        parse_mode: ParseMode | None = None,
    ) -> Message:
        """Send an MP3 audio file to a chat's native music player."""
        return await self._send_file(
            "sendAudio",
            {"audio": (filename, audio_bytes, "audio/mpeg")},
            chat_id,
            caption=caption,
            message_thread_id=message_thread_id,
            parse_mode=parse_mode,
        )

    async def _send_file(
        self,
        method: str,
        files: dict[str, tuple[str, bytes] | tuple[str, bytes, str]],
        chat_id: int | str,
        *,
        caption: str | None,
        message_thread_id: int | None,
        parse_mode: ParseMode | None,
    ) -> Message:
        data = _omit_none(
            {
                "chat_id": chat_id,
                "caption": caption or None,
                "message_thread_id": message_thread_id,
                "parse_mode": parse_mode.value if parse_mode is not None else None,
            }
        )
        client = await self._ensure_client()
        response = await client.post(
            self._build_url(method), data=data, files=files, timeout=self.timeout
        )
        return Message.model_validate(_parse_response(response))

    async def get_updates(
        self,
        *,
        offset: int | None = None,
        limit: int | None = None,
        timeout: int = 0,
        allowed_updates: list[str] | None = None,
    ) -> list[Update]:
        """Receive incoming updates using long polling."""
        params = _omit_none(
            {
                "offset": offset,
                "limit": limit,
                "timeout": timeout if timeout > 0 else None,
                "allowed_updates": allowed_updates,
            }
        )
        request_timeout = (
            max(self.timeout, float(timeout) + LONG_POLL_TIMEOUT_BUFFER_SEC)
            if timeout > 0
            else self.timeout
        )
        result = await self._request("getUpdates", params, timeout=request_timeout)
        updates = []
        for raw in result:
            try:
                updates.append(Update.model_validate(raw))
            except ValidationError:
                # A new or malformed payload must not poison an entire poll.
                # Keep a valid envelope ID so polling can advance past it.
                logger.warning("Skipped malformed Telegram update")
                if isinstance(raw, dict) and type(raw.get("update_id")) is int:
                    updates.append(Update(update_id=raw["update_id"]))
        return updates

    async def send_message(
        self,
        chat_id: int | str,
        text: str,
        *,
        message_thread_id: int | None = None,
        parse_mode: ParseMode | None = None,
        disable_notification: bool = False,
        protect_content: bool = False,
        reply_markup: ReplyMarkup | None = None,
    ) -> Message:
        """Send a text message to a chat."""
        params = _omit_none(
            {
                "chat_id": chat_id,
                "text": text,
                "message_thread_id": message_thread_id,
                "parse_mode": parse_mode.value if parse_mode is not None else None,
                "disable_notification": True if disable_notification else None,
                "protect_content": True if protect_content else None,
                "reply_markup": (
                    reply_markup.model_dump(exclude_none=True, by_alias=True)
                    if reply_markup is not None
                    else None
                ),
            }
        )
        return Message.model_validate(await self._request("sendMessage", params))

    async def edit_message_text(
        self,
        chat_id: int | str,
        message_id: int,
        text: str,
        *,
        parse_mode: ParseMode | None = None,
        reply_markup: ReplyMarkup | None = None,
    ) -> Message:
        """Edit text of a previously sent message."""
        params = _omit_none(
            {
                "chat_id": chat_id,
                "message_id": message_id,
                "text": text,
                "parse_mode": parse_mode.value if parse_mode is not None else None,
                "reply_markup": (
                    reply_markup.model_dump(exclude_none=True, by_alias=True)
                    if reply_markup is not None
                    else None
                ),
            }
        )
        return Message.model_validate(await self._request("editMessageText", params))

    async def delete_message(self, chat_id: int | str, message_id: int) -> bool:
        """Delete a message."""
        await self._request(
            "deleteMessage", {"chat_id": chat_id, "message_id": message_id}
        )
        return True

    async def answer_callback_query(
        self,
        callback_query_id: str,
        *,
        text: str | None = None,
        show_alert: bool = False,
        url: str | None = None,
        cache_time: int | None = None,
    ) -> bool:
        """Send answers to callback queries sent from inline keyboards."""
        params = _omit_none(
            {
                "callback_query_id": callback_query_id,
                "text": text,
                "show_alert": True if show_alert else None,
                "url": url,
                "cache_time": cache_time,
            }
        )
        await self._request("answerCallbackQuery", params)
        return True

    async def send_chat_action(
        self,
        chat_id: int | str,
        action: str,
        *,
        message_thread_id: int | None = None,
    ) -> bool:
        """Send a chat action (e.g., typing)."""
        params = _omit_none(
            {
                "chat_id": chat_id,
                "action": action,
                "message_thread_id": message_thread_id,
            }
        )
        await self._request("sendChatAction", params)
        return True

    async def set_chat_menu_button(
        self, *, menu_button: dict[str, Any], chat_id: int | None = None
    ) -> bool:
        """Set the bot's menu button."""
        await self._request(
            "setChatMenuButton",
            _omit_none({"menu_button": menu_button, "chat_id": chat_id}),
        )
        return True

    async def set_my_commands(
        self,
        commands: list[BotCommand],
        *,
        scope: dict[str, Any] | None = None,
        language_code: str | None = None,
    ) -> bool:
        """Set the bot's command menu."""
        params = _omit_none(
            {
                "commands": [c.model_dump() for c in commands],
                "scope": scope,
                "language_code": language_code,
            }
        )
        await self._request("setMyCommands", params)
        return True
