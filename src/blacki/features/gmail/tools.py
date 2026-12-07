"""ADK tools for the private, direct Gmail API connector."""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from contextvars import ContextVar
from functools import wraps
from hashlib import sha256
from typing import Any, cast

import httpx
from google.adk.agents.readonly_context import ReadonlyContext
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.base_toolset import BaseToolset
from google.adk.tools.function_tool import FunctionTool
from google.adk.tools.tool_context import ToolContext

from blacki.container import get_container
from blacki.features.gmail.client import GmailService
from blacki.features.gmail.config import GmailConfig, canonical_gmail_user_id
from blacki.features.gmail.errors import (
    GmailApiError,
    GmailConfigurationError,
    GmailCredentialError,
    GmailError,
)
from blacki.features.gmail.storage import SqliteGmailStorage
from blacki.features.sandbox.manager import get_sandbox_manager
from blacki.features.user_files.config import SENDER_STATE_KEY
from blacki.features.user_files.service import sanitize_display_name

logger = logging.getLogger(__name__)

GMAIL_RESULT_SPILL_THRESHOLD_BYTES = 8 * 1024
GMAIL_INLINE_BODY_CHAR_LIMIT = 2_000
GMAIL_INLINE_TOTAL_BODY_CHAR_LIMIT = 8_000
_BODY_KEYS = frozenset({"text_body", "html_body"})

_ACTIVE_SERVICE: ContextVar[GmailService | None] = ContextVar(
    "blacki_active_gmail_service",
    default=None,
)


def _safe_gmail_error_result(error: GmailError) -> dict[str, Any]:
    result: dict[str, Any] = {"status": "error", "error": str(error)}
    if isinstance(error, GmailApiError) and error.error_code:
        result["error_code"] = error.error_code
    return result


async def _ensure_storage_ready(storage: SqliteGmailStorage) -> None:
    if not storage.is_initialized:
        await storage.initialize()


def _resolve_storage(storage: SqliteGmailStorage | None = None) -> SqliteGmailStorage:
    if storage is not None:
        return storage
    try:
        return get_container().gmail_storage
    except RuntimeError as exc:
        raise GmailCredentialError("Gmail storage is not available") from exc


def _map_gmail_bodies(value: object, on_body: Callable[[object], object]) -> Any:
    if isinstance(value, dict):
        return {
            key: on_body(item)
            if key in _BODY_KEYS
            else _map_gmail_bodies(item, on_body)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_map_gmail_bodies(item, on_body) for item in value]
    return value


async def _get_sandbox(tool_context: ToolContext) -> Any | None:
    result = await get_sandbox_manager().get_or_create_sandbox(tool_context.state)
    return None if result.get("error") else result.get("sandbox")


async def _materialize_large_gmail_result(
    result: dict[str, Any],
    *,
    identity: str,
    tool_context: ToolContext,
) -> dict[str, Any]:
    """Keep large Gmail bodies out of the model context when a sandbox exists."""
    has_body = False
    body_size = 0

    def _strip_and_measure(value: object) -> str:
        nonlocal has_body, body_size
        if value:
            has_body = True
        if isinstance(value, str):
            body_size += len(value.encode("utf-8"))
        return ""

    stripped = cast(dict[str, Any], _map_gmail_bodies(result, _strip_and_measure))
    if not has_body:
        return result
    try:
        serialized = json.dumps(result, ensure_ascii=False, sort_keys=True).encode()
    except (TypeError, ValueError):
        return _truncate_gmail_result(result)
    if len(serialized) <= GMAIL_RESULT_SPILL_THRESHOLD_BYTES:
        return result

    sandbox_path = (
        "/workspace/uploads/gmail-result-"
        f"{sha256(identity.encode('utf-8')).hexdigest()[:16]}.json"
    )
    try:
        sandbox = await _get_sandbox(tool_context)
        if sandbox is None:
            return _truncate_gmail_result(result)
        await sandbox.files.write_file(sandbox_path, serialized)
    except Exception:
        return _truncate_gmail_result(result)

    stripped["body_storage"] = "sandbox"
    stripped["sandbox_path"] = sandbox_path
    stripped["body_size_bytes"] = body_size
    return stripped


def _truncate_gmail_result(result: dict[str, Any]) -> dict[str, Any]:
    """Bound a Gmail result when its session sandbox cannot store the body."""
    remaining = GMAIL_INLINE_TOTAL_BODY_CHAR_LIMIT

    def _truncate(value: object) -> object:
        nonlocal remaining
        if not isinstance(value, str):
            return value
        limit = min(GMAIL_INLINE_BODY_CHAR_LIMIT, remaining)
        remaining -= limit
        return value[:limit]

    compact = cast(dict[str, Any], _map_gmail_bodies(result, _truncate))
    compact["body_storage"] = "inline_truncated"
    compact["body_truncated"] = True
    return compact


@asynccontextmanager
async def _service_for_context(
    tool_context: ToolContext,
) -> AsyncIterator[tuple[GmailService, str]]:
    user_id = canonical_gmail_user_id(tool_context.user_id)
    if user_id is None:
        raise GmailCredentialError("Gmail is available only to a private Telegram user")
    state = tool_context.state
    chat_id = state.get("telegram_chat_id")
    if state.get("telegram_chat_type") not in (None, "private"):
        raise GmailCredentialError("Gmail is available only in a private chat")
    if state.get("user_id") not in (None, tool_context.user_id):
        raise GmailCredentialError("Gmail user context does not match the session")
    if chat_id is not None and user_id != f"telegram-chat-{chat_id}":
        raise GmailCredentialError("Gmail user context does not match the chat")
    sender_id = state.get(SENDER_STATE_KEY)
    if sender_id is not None and str(sender_id) != str(chat_id):
        raise GmailCredentialError("Gmail sender context does not match the chat")

    active = _ACTIVE_SERVICE.get()
    if active is not None:
        service, owns_service = active, False
    else:
        config = GmailConfig.from_environment()
        if config is None:
            raise GmailConfigurationError(
                "Gmail is not configured on this Blacki server"
            )
        service, owns_service = GmailService(config, _resolve_storage()), True
    try:
        await _ensure_storage_ready(service.storage)
        if not await service.storage.has_connection(user_id):
            raise GmailCredentialError("Gmail is not connected for this user")
        yield service, user_id
    finally:
        if owns_service:
            await service.close()


async def _call_gmail(
    tool_context: ToolContext,
    method: str,
    *,
    spill_identity: str | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    async with _service_for_context(tool_context) as (service, user_id):
        result = cast(dict[str, Any], await getattr(service, method)(user_id, **kwargs))
        if spill_identity is None:
            return result
        return await _materialize_large_gmail_result(
            result, identity=spill_identity, tool_context=tool_context
        )


async def gmail_search_messages(
    query: str,
    max_results: int = 10,
    page_token: str | None = None,
    *,
    tool_context: ToolContext,
) -> dict[str, Any]:
    """Search the connected user's non-spam, non-trash Gmail messages."""
    return await _call_gmail(
        tool_context,
        "search_messages",
        query=query,
        max_results=max_results,
        page_token=page_token,
    )


async def gmail_get_message(
    message_id: str,
    *,
    tool_context: ToolContext,
) -> dict[str, Any]:
    """Read one message, spilling large bodies into the session sandbox."""
    return await _call_gmail(
        tool_context,
        "get_message",
        spill_identity=f"message:{message_id}",
        message_id=message_id,
    )


async def gmail_get_thread(
    thread_id: str,
    max_messages: int = 25,
    *,
    tool_context: ToolContext,
) -> dict[str, Any]:
    """Read a bounded thread, spilling large bodies into the session sandbox."""
    return await _call_gmail(
        tool_context,
        "get_thread",
        spill_identity=f"thread:{thread_id}",
        thread_id=thread_id,
        max_messages=max_messages,
    )


async def gmail_download_attachment(
    message_id: str,
    part_id: str,
    *,
    tool_context: ToolContext,
) -> dict[str, Any]:
    """Download one requested Gmail attachment into this session's sandbox."""
    async with _service_for_context(tool_context) as (service, user_id):
        attachment = await service.download_attachment(
            user_id, message_id=message_id, part_id=part_id
        )
        sandbox = await _get_sandbox(tool_context)
        if sandbox is None:
            raise GmailCredentialError("Gmail attachment sandbox is unavailable")

        filename = sanitize_display_name(attachment.filename)
        digest = sha256(f"{message_id}\0{part_id}".encode()).hexdigest()[:16]
        sandbox_path = f"/workspace/uploads/gmail-{digest}-{filename}"
        try:
            await sandbox.files.write_file(sandbox_path, attachment.data)
        except Exception as exc:
            try:
                await sandbox.files.delete_files([sandbox_path])
            except Exception as cleanup_exc:
                logger.warning(
                    "Could not remove an incomplete Gmail sandbox file (%s)",
                    type(cleanup_exc).__name__,
                )
            raise GmailError(
                "Gmail attachment could not be written to the sandbox"
            ) from exc
        return {
            "status": "success",
            "filename": filename,
            "mime_type": attachment.mime_type,
            "size_bytes": attachment.size_bytes,
            "sandbox_path": sandbox_path,
        }


async def gmail_list_drafts(
    max_results: int = 10,
    page_token: str | None = None,
    *,
    tool_context: ToolContext,
) -> dict[str, Any]:
    """List the connected user's Gmail drafts without sending anything."""
    return await _call_gmail(
        tool_context, "list_drafts", max_results=max_results, page_token=page_token
    )


async def gmail_get_draft(
    draft_id: str,
    *,
    tool_context: ToolContext,
) -> dict[str, Any]:
    """Read one draft, including bounded body text and recipient headers."""
    return await _call_gmail(
        tool_context, "get_draft", spill_identity=f"draft:{draft_id}", draft_id=draft_id
    )


async def gmail_create_draft(
    to: str,
    subject: str,
    body: str,
    cc: str | None = None,
    bcc: str | None = None,
    reply_to_message_id: str | None = None,
    *,
    tool_context: ToolContext,
) -> dict[str, Any]:
    """Create a Gmail draft; this tool never sends it."""
    return await _call_gmail(
        tool_context,
        "create_draft",
        to=to,
        subject=subject,
        body=body,
        cc=cc,
        bcc=bcc,
        reply_to_message_id=reply_to_message_id,
    )


async def gmail_send_draft(
    draft_id: str,
    expected_to: str,
    expected_cc: str,
    expected_bcc: str,
    expected_subject: str,
    expected_content_sha256: str,
    *,
    tool_context: ToolContext,
) -> dict[str, Any]:
    """Send a confirmed draft only if its content still matches."""
    return await _call_gmail(
        tool_context,
        "send_draft",
        draft_id=draft_id,
        expected_to=expected_to,
        expected_cc=expected_cc,
        expected_bcc=expected_bcc,
        expected_subject=expected_subject,
        expected_content_sha256=expected_content_sha256,
    )


async def gmail_list_labels(
    *,
    tool_context: ToolContext,
) -> dict[str, Any]:
    """List Gmail labels without changing mailbox state."""
    return await _call_gmail(tool_context, "list_labels")


async def gmail_create_label(
    name: str,
    *,
    tool_context: ToolContext,
) -> dict[str, Any]:
    """Create one non-system Gmail label."""
    return await _call_gmail(tool_context, "create_label", name=name)


async def gmail_modify_message_labels(
    message_id: str,
    add_label_ids: list[str],
    remove_label_ids: list[str],
    *,
    tool_context: ToolContext,
) -> dict[str, Any]:
    """Modify only non-system labels on one Gmail message."""
    return await _call_gmail(
        tool_context,
        "modify_message_labels",
        message_id=message_id,
        add_label_ids=add_label_ids,
        remove_label_ids=remove_label_ids,
    )


async def gmail_modify_thread_labels(
    thread_id: str,
    add_label_ids: list[str],
    remove_label_ids: list[str],
    *,
    tool_context: ToolContext,
) -> dict[str, Any]:
    """Modify only non-system labels on one Gmail thread."""
    return await _call_gmail(
        tool_context,
        "modify_thread_labels",
        thread_id=thread_id,
        add_label_ids=add_label_ids,
        remove_label_ids=remove_label_ids,
    )


_TOOL_FUNCTIONS: tuple[Callable[..., Any], ...] = (
    gmail_search_messages,
    gmail_get_message,
    gmail_get_thread,
    gmail_download_attachment,
    gmail_list_drafts,
    gmail_get_draft,
    gmail_create_draft,
    gmail_send_draft,
    gmail_list_labels,
    gmail_create_label,
    gmail_modify_message_labels,
    gmail_modify_thread_labels,
)


class GmailToolset(BaseToolset):
    """Expose Gmail tools only to connected private Telegram users."""

    def __init__(
        self,
        *,
        config: GmailConfig,
        storage: SqliteGmailStorage,
        http_client: httpx.AsyncClient | None = None,
        service: GmailService | None = None,
    ) -> None:
        super().__init__()
        # A user's connection may become available after skill activation.
        self._use_invocation_cache = False
        self.config = config
        self.storage = storage
        self._service = service or GmailService(
            config, storage, http_client=http_client
        )
        self._owns_service = service is None
        self._tools = self._build_tools()

    def _build_tools(self) -> list[BaseTool]:
        tools: list[BaseTool] = []
        for function in _TOOL_FUNCTIONS:

            @wraps(function)
            async def bound(
                *args: Any,
                _function: Callable[..., Any] = function,
                **kwargs: Any,
            ) -> Any:
                token = _ACTIVE_SERVICE.set(self._service)
                try:
                    return await _function(*args, **kwargs)
                except GmailError as exc:
                    return _safe_gmail_error_result(exc)
                except Exception as exc:
                    logger.error(
                        "Unexpected Gmail connector exception in %s (%s)",
                        _function.__name__,
                        type(exc).__name__,
                    )
                    return {
                        "status": "error",
                        "error": "Gmail operation failed unexpectedly",
                    }
                finally:
                    _ACTIVE_SERVICE.reset(token)

            tools.append(
                FunctionTool(
                    cast(Callable[..., Any], bound),
                    require_confirmation=function is gmail_send_draft,
                )
            )
        return tools

    async def get_tools(
        self,
        readonly_context: ReadonlyContext | None = None,
    ) -> list[BaseTool]:
        """Return tools only for a connected canonical private Telegram identity."""
        if readonly_context is None:
            return []
        user_id = canonical_gmail_user_id(readonly_context.user_id)
        if user_id is None:
            return []
        await _ensure_storage_ready(self.storage)
        if not await self.storage.has_connection(user_id):
            return []
        return list(self._tools)

    async def close(self) -> None:
        """Close the service owned by this toolset."""
        if self._owns_service:
            await self._service.close()


def create_gmail_toolset(
    *,
    config: GmailConfig | None = None,
    storage: SqliteGmailStorage | None = None,
    http_client: httpx.AsyncClient | None = None,
) -> GmailToolset:
    """Create the private Gmail toolset from validated shared configuration."""
    resolved_config = config or GmailConfig.from_environment()
    if resolved_config is None:
        raise GmailConfigurationError(
            "Gmail is disabled or its shared OAuth configuration is incomplete"
        )
    return GmailToolset(
        config=resolved_config,
        storage=_resolve_storage(storage),
        http_client=http_client,
    )
