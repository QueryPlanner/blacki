"""Telegram live progress callbacks for status updates."""

import asyncio
import logging
import os
import re
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, TypeVar

from google.adk.agents.callback_context import CallbackContext
from google.adk.models.llm_response import LlmResponse
from google.adk.tools import ToolContext
from google.adk.tools.base_tool import BaseTool

from blacki.runtime.action_identity import meal_action_name

from .api import TelegramApiClient, TelegramApiError
from .formatting import format_for_telegram
from .progress import describe_tool
from .streaming import is_message_not_modified_error
from .types import ParseMode

logger = logging.getLogger("blacki.callbacks")

_TELEGRAM_TOOL_FAILURE_STATE_KEY = "temp:blacki_failed_tool"
_K = TypeVar("_K")
_V = TypeVar("_V")


def _is_telegram_session(state: Any) -> bool:
    return bool(str(state.get("telegram_chat_id") or "").strip())


def block_telegram_tool_retry(
    tool: BaseTool,
    args: dict[str, Any],
    tool_context: ToolContext,
) -> dict[str, Any] | None:
    """Prevent a failed Telegram tool from running again in this turn."""
    action_name = meal_action_name(tool.name, args)
    if not _is_telegram_session(tool_context.state):
        return None
    failed_tool = tool_context.state.get(_TELEGRAM_TOOL_FAILURE_STATE_KEY)
    if not (
        isinstance(failed_tool, dict)
        and failed_tool.get("invocation_id") == tool_context.invocation_id
        and failed_tool.get("tool_name") == action_name
    ):
        return None
    logger.warning("Blocked repeated Telegram tool failure: tool=%s", action_name)
    return {
        "status": "error",
        "error": (
            f"The {action_name} tool already failed in this turn. "
            "Do not call it again. Continue without it when possible "
            "and explain the limitation to the user."
        ),
    }


def recover_telegram_tool_error(
    tool: BaseTool,
    args: dict[str, Any],
    tool_context: ToolContext,
    error: Exception,
) -> dict[str, Any] | None:
    """Return a structured error so a Telegram turn can continue."""
    action_name = meal_action_name(tool.name, args)
    if not _is_telegram_session(tool_context.state):
        return None
    tool_context.state[_TELEGRAM_TOOL_FAILURE_STATE_KEY] = {
        "invocation_id": tool_context.invocation_id,
        "tool_name": action_name,
    }
    logger.warning(
        "Handled Telegram tool failure: tool=%s error_type=%s",
        action_name,
        type(error).__name__,
    )
    return {
        "status": "error",
        "error": (
            f"The {action_name} tool is unavailable right now. "
            "Do not retry it in this turn. Continue without it when possible "
            "and explain the limitation to the user."
        ),
    }


def clear_telegram_tool_failure(callback_context: CallbackContext) -> None:
    """Clear the failed-tool marker after a Telegram agent finishes."""
    if (
        _is_telegram_session(callback_context.state)
        and callback_context.state.get(_TELEGRAM_TOOL_FAILURE_STATE_KEY) is not None
    ):
        callback_context.state[_TELEGRAM_TOOL_FAILURE_STATE_KEY] = None
    return None


_INTERMEDIATE_NOTIFY_LAST: dict[str, float] = {}
_INTERMEDIATE_NOTIFY_MIN_INTERVAL_SEC = 0.35
_MAX_INTERMEDIATE_NOTIFY_RATE_ENTRIES = 8192
_INTERMEDIATE_NOTIFY_LOCK = asyncio.Lock()


@dataclass
class _LiveStatusSession:
    message_id: int | None = None
    started_at: float = field(default_factory=time.monotonic)
    last_sent_text: str = ""
    last_sent_time: float = 0.0
    pending_preamble: str | None = None
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


_SessionKey = tuple[int, int | None, str | None]
_LIVE_STATUS_SESSIONS: dict[_SessionKey, _LiveStatusSession] = {}
_MAX_LIVE_STATUS_SESSIONS = 8192
_LIVE_STATUS_LOCK = asyncio.Lock()

_NOTIFY_CLIENT_LOCK = asyncio.Lock()
_shared_notify_client: TelegramApiClient | None = None
_shared_notify_token: str | None = None


def telegram_live_tool_progress_enabled() -> bool:
    """Return whether Telegram is configured to receive live tool progress."""
    return os.environ.get("TELEGRAM_ENABLED", "").strip().lower() in {
        "1",
        "true",
        "yes",
    } and bool(os.environ.get("TELEGRAM_BOT_TOKEN", "").strip())


def _format_elapsed_duration(seconds: float) -> str:
    total_seconds = max(1, int(seconds))
    minutes, remaining = divmod(total_seconds, 60)
    return f"{minutes}m {remaining}s" if minutes else f"{remaining}s"


def _evict_oldest(
    storage: dict[_K, _V], count: int, key_fn: Callable[[_V], float]
) -> None:
    if count <= 0 or not storage:
        return
    for key in sorted(storage, key=lambda k: key_fn(storage[k]))[:count]:
        del storage[key]


async def _get_or_create_live_status_session(
    session_key: _SessionKey,
) -> _LiveStatusSession:
    async with _LIVE_STATUS_LOCK:
        if session_key not in _LIVE_STATUS_SESSIONS:
            if len(_LIVE_STATUS_SESSIONS) >= _MAX_LIVE_STATUS_SESSIONS:
                _evict_oldest(
                    _LIVE_STATUS_SESSIONS,
                    _MAX_LIVE_STATUS_SESSIONS // 8,
                    lambda s: s.last_sent_time,
                )
            _LIVE_STATUS_SESSIONS[session_key] = _LiveStatusSession()
        return _LIVE_STATUS_SESSIONS[session_key]


def _store_bounded_timestamp(
    storage: dict[str, float], chat_key: str, now: float, max_entries: int
) -> None:
    if len(storage) >= max_entries and chat_key not in storage:
        _evict_oldest(storage, max(1, max_entries // 8), lambda ts: ts)
    storage[chat_key] = now


async def _record_notification_timestamp(chat_key: str, now: float) -> None:
    async with _INTERMEDIATE_NOTIFY_LOCK:
        _store_bounded_timestamp(
            _INTERMEDIATE_NOTIFY_LAST,
            chat_key,
            now,
            _MAX_INTERMEDIATE_NOTIFY_RATE_ENTRIES,
        )


async def _rate_limit_allows_notification(
    chat_key: str,
    now: float,
    *,
    storage: dict[str, float],
    min_interval: float,
    max_entries: int,
    lock: asyncio.Lock,
) -> bool:
    async with lock:
        if now - storage.get(chat_key, 0.0) < min_interval:
            return False
        _store_bounded_timestamp(storage, chat_key, now, max_entries)
        return True


async def _safe_send_status_message(
    client: TelegramApiClient,
    chat_id: int | str,
    text: str,
    *,
    message_thread_id: int | None = None,
    parse_mode: ParseMode = ParseMode.MARKDOWN_V2,
) -> int | None:
    try:
        sent = await client.send_message(
            chat_id=chat_id,
            text=text,
            parse_mode=parse_mode,
            message_thread_id=message_thread_id,
            disable_notification=True,
        )
        return sent.message_id
    except TelegramApiError as exc:
        logger.warning(
            "Telegram send_message failed for status update (chat_id=%s): %s",
            chat_id,
            exc,
        )
    except Exception:
        logger.exception("Unexpected error sending Telegram status message")
    return None


async def _safe_edit_message_text(
    client: TelegramApiClient,
    chat_id: int | str,
    message_id: int,
    text: str,
    *,
    parse_mode: ParseMode = ParseMode.MARKDOWN_V2,
) -> bool:
    try:
        await client.edit_message_text(
            chat_id=chat_id,
            message_id=message_id,
            text=text,
            parse_mode=parse_mode,
        )
        return True
    except TelegramApiError as exc:
        if is_message_not_modified_error(exc):
            return True
        logger.warning(
            "Telegram edit_message_text failed for status update "
            "(chat_id=%s, msg_id=%s): %s",
            chat_id,
            message_id,
            exc,
        )
    except Exception:
        logger.exception("Unexpected error editing Telegram status message")
    return False


def _schedule_shared_notify_client_close_for_tests() -> None:
    """Drop shared client refs; best-effort async close when a loop is running."""
    global _shared_notify_client, _shared_notify_token
    client, _shared_notify_client, _shared_notify_token = (
        _shared_notify_client,
        None,
        None,
    )
    if client is None:
        return
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return

    async def _close_wrapper() -> None:
        try:
            await client.close()
        except Exception:
            logger.debug(
                "Telegram notify client close failed after test reset", exc_info=True
            )

    coro = _close_wrapper()
    try:
        loop.create_task(coro)
    except RuntimeError:
        coro.close()


async def close_shared_notify_client() -> None:
    """Close the shared Telegram notify client (production shutdown path)."""
    global _shared_notify_client, _shared_notify_token
    async with _NOTIFY_CLIENT_LOCK:
        if _shared_notify_client is not None:
            try:
                await _shared_notify_client.close()
            except Exception:
                logger.exception("Error closing shared Telegram notify client")
        _shared_notify_client = None
        _shared_notify_token = None
        async with _INTERMEDIATE_NOTIFY_LOCK:
            _INTERMEDIATE_NOTIFY_LAST.clear()
        async with _LIVE_STATUS_LOCK:
            _LIVE_STATUS_SESSIONS.clear()


async def _ensure_shared_telegram_notify_client(token: str) -> TelegramApiClient:
    global _shared_notify_client, _shared_notify_token
    if _shared_notify_client is not None and _shared_notify_token == token:
        return _shared_notify_client
    if _shared_notify_client is not None:
        await _shared_notify_client.close()
    _shared_notify_client = TelegramApiClient(token)
    _shared_notify_token = token
    return _shared_notify_client


@asynccontextmanager
async def _shared_telegram_notify_client_lease(
    token: str,
) -> AsyncIterator[TelegramApiClient]:
    """Hold the client lock across one network operation."""
    async with _NOTIFY_CLIENT_LOCK:
        yield await _ensure_shared_telegram_notify_client(token)


async def reset_telegram_tool_notify_rate_limiter_for_tests() -> None:
    """Clear per-chat rate limit state, live status, and shared client (tests only)."""
    async with _INTERMEDIATE_NOTIFY_LOCK:
        _INTERMEDIATE_NOTIFY_LAST.clear()
    async with _LIVE_STATUS_LOCK:
        _LIVE_STATUS_SESSIONS.clear()
    _schedule_shared_notify_client_close_for_tests()


async def clear_telegram_progress_for_conversation(
    chat_id: int,
    message_thread_id: int | None,
) -> None:
    """Remove live progress state after a Telegram turn exits unexpectedly."""
    async with _LIVE_STATUS_LOCK:
        for key in [
            k
            for k in _LIVE_STATUS_SESSIONS
            if k[0] == chat_id and k[1] == message_thread_id
        ]:
            _LIVE_STATUS_SESSIONS.pop(key, None)


def _parse_optional_int(value: str | int | None) -> int | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        return int(text)
    except (TypeError, ValueError):
        return None


def _live_status_key(
    chat_id: int, context: CallbackContext | ToolContext
) -> _SessionKey:
    thread_id = _parse_optional_int(context.state.get("telegram_thread_id"))
    raw_id = getattr(context, "invocation_id", None)
    return chat_id, thread_id, str(raw_id) if raw_id is not None else None


def _resolve_chat_id(
    state: Any, *, log_missing: bool = False, warn_invalid: bool = False
) -> int | None:
    chat_id_raw = state.get("telegram_chat_id")
    if not chat_id_raw:
        if log_missing:
            logger.debug("notify_telegram_before_tool: no telegram_chat_id in state")
        return None
    chat_id = _parse_optional_int(chat_id_raw)
    if chat_id is None and warn_invalid:
        logger.warning("Invalid telegram_chat_id in state: %r", chat_id_raw)
    return chat_id


async def notify_telegram_before_tool(
    tool: BaseTool,
    args: dict[str, Any],
    tool_context: ToolContext,
) -> None:
    """Send or edit status before tool execution (Telegram sessions only)."""
    if not telegram_live_tool_progress_enabled():
        return None
    chat_id = _resolve_chat_id(tool_context.state, log_missing=True, warn_invalid=True)
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    if chat_id is None or not token:
        return None

    session_key = _live_status_key(chat_id, tool_context)
    session = await _get_or_create_live_status_session(session_key)

    async with session.lock:
        if session.pending_preamble:
            label = format_for_telegram(session.pending_preamble)
            session.pending_preamble = None
        else:
            label = describe_tool(tool.name, args)

        if session.message_id is None:
            async with _shared_telegram_notify_client_lease(token) as client:
                message_id = await _safe_send_status_message(
                    client,
                    chat_id=chat_id,
                    text=label,
                    message_thread_id=session_key[1],
                )
            if message_id is not None:
                session.message_id = message_id
                session.last_sent_text = label
                now = time.monotonic()
                session.last_sent_time = now
                await _record_notification_timestamp(str(chat_id), now)
        elif label != session.last_sent_text:
            now = time.monotonic()
            allowed = await _rate_limit_allows_notification(
                str(chat_id),
                now,
                storage=_INTERMEDIATE_NOTIFY_LAST,
                min_interval=_INTERMEDIATE_NOTIFY_MIN_INTERVAL_SEC,
                max_entries=_MAX_INTERMEDIATE_NOTIFY_RATE_ENTRIES,
                lock=_INTERMEDIATE_NOTIFY_LOCK,
            )
            if not allowed:
                logger.debug(
                    "Coalescing Telegram tool status edit for chat_id=%s", chat_id
                )
                return None
            async with _shared_telegram_notify_client_lease(token) as client:
                edited = await _safe_edit_message_text(
                    client,
                    chat_id=chat_id,
                    message_id=session.message_id,
                    text=label,
                )
            if edited:
                session.last_sent_text = label
                session.last_sent_time = now
    return None


async def notify_telegram_after_model(
    callback_context: CallbackContext,
    llm_response: LlmResponse,
) -> None:
    """Record model preamble text for the next live tool status update."""
    if (
        not telegram_live_tool_progress_enabled()
        or not llm_response.content
        or not llm_response.content.parts
        or not any(
            getattr(part, "function_call", None) for part in llm_response.content.parts
        )
    ):
        return None

    text = "".join(
        cleaned
        for part in llm_response.content.parts
        if not getattr(part, "thought", False)
        and part.text
        and (
            cleaned := re.sub(
                r"<think>.*?</think>", "", part.text, flags=re.DOTALL
            ).strip()
        )
    ).strip()
    if not text:
        return None

    chat_id = _resolve_chat_id(callback_context.state)
    if chat_id is None:
        return None

    session = await _get_or_create_live_status_session(
        _live_status_key(chat_id, callback_context)
    )
    async with session.lock:
        session.pending_preamble = text
    return None


async def notify_telegram_after_agent(callback_context: CallbackContext) -> None:
    """Collapse the live status message to done and clean up state at turn end."""
    if not telegram_live_tool_progress_enabled():
        return None
    chat_id = _resolve_chat_id(callback_context.state)
    if chat_id is None:
        return None

    session_key = _live_status_key(chat_id, callback_context)
    async with _LIVE_STATUS_LOCK:
        session = _LIVE_STATUS_SESSIONS.pop(session_key, None)
    if session is None or session.message_id is None:
        return None

    async with session.lock:
        token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
        if not token:
            return None
        async with _shared_telegram_notify_client_lease(token) as client:
            elapsed = time.monotonic() - session.started_at
            await _safe_edit_message_text(
                client,
                chat_id=chat_id,
                message_id=session.message_id,
                text=f"✓ Worked for {_format_elapsed_duration(elapsed)}",
            )
    return None
