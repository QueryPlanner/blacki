"""Tests for Gmail ADK tool exposure and confirmation boundaries."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from google.adk.tools.tool_confirmation import ToolConfirmation

from blacki.core.storage.sqlite import create_connection
from blacki.features.gmail import tools as gt
from blacki.features.gmail.client import GmailAttachmentDownload, GmailService
from blacki.features.gmail.errors import (
    GmailApiError,
    GmailConfigurationError,
    GmailCredentialError,
    GmailError,
    GmailInputError,
)
from blacki.features.gmail.storage import SqliteGmailStorage

from .conftest import USER_ID, gmail_storage, make_config

_EXPECTED_TOOLS = {
    "gmail_search_messages",
    "gmail_get_message",
    "gmail_get_thread",
    "gmail_download_attachment",
    "gmail_list_drafts",
    "gmail_get_draft",
    "gmail_create_draft",
    "gmail_send_draft",
    "gmail_list_labels",
    "gmail_create_label",
    "gmail_modify_message_labels",
    "gmail_modify_thread_labels",
}


class _ToolContext:
    def __init__(
        self,
        user_id: str = USER_ID,
        confirmation: ToolConfirmation | None = None,
        state: dict[str, Any] | None = None,
    ) -> None:
        self.user_id = user_id
        self.invocation_id = "invocation-1"
        self.tool_confirmation = confirmation
        self.state: dict[str, Any] = dict(state or {})
        self.actions = SimpleNamespace(skip_summarization=False)
        self.confirmation_requested = False

    def request_confirmation(self, **_: Any) -> None:
        self.confirmation_requested = True


def _ctx(
    user_id: str = USER_ID,
    confirmation: ToolConfirmation | None = None,
    state: dict[str, Any] | None = None,
) -> Any:
    return _ToolContext(user_id, confirmation=confirmation, state=state)


def _sandbox_manager(
    *,
    sandbox: Any = None,
    error: str | None = None,
    write_side_effect: Exception | None = None,
    delete_side_effect: Exception | None = None,
) -> tuple[MagicMock, MagicMock]:
    if sandbox is None and error is None:
        sandbox = MagicMock()
        sandbox.files.write_file = AsyncMock(side_effect=write_side_effect)
        sandbox.files.delete_files = AsyncMock(side_effect=delete_side_effect)
    manager = MagicMock()
    manager.get_or_create_sandbox = AsyncMock(
        return_value={"sandbox": sandbox, "error": error}
    )
    return manager, sandbox


def _fake_attachment(filename: str = "invoice.pdf") -> GmailAttachmentDownload:
    return GmailAttachmentDownload(
        filename=filename, mime_type="application/pdf", size_bytes=4, data=b"data"
    )


@asynccontextmanager
async def _ready_toolset(
    tmp_path: Path,
) -> AsyncIterator[tuple[gt.GmailToolset, Any, SqliteGmailStorage]]:
    async with gmail_storage(tmp_path, connect_users={USER_ID: "refresh"}) as (
        _,
        storage,
        config,
    ):
        service: Any = GmailService(config, storage)
        service.search_messages = AsyncMock(return_value={"messages": []})
        service.send_draft = AsyncMock(return_value={"sent": True})
        toolset = gt.GmailToolset(config=config, storage=storage, service=service)
        try:
            yield toolset, service, storage
        finally:
            await toolset.close()
            await service.close()


async def test_toolset_filters_private_connected_users_and_allows_topic_identity(
    tmp_path: Path,
) -> None:
    async with _ready_toolset(tmp_path) as (toolset, _, _):
        connected = await toolset.get_tools(_ctx("telegram-chat-42-thread-9"))
        assert {tool.name for tool in connected} == _EXPECTED_TOOLS
        for bad_ctx in (
            _ctx("telegram-chat-43"),
            _ctx("telegram-chat--100"),
            _ctx("local"),
            None,
        ):
            assert await toolset.get_tools(bad_ctx) == []
        assert toolset._use_invocation_cache is False


async def test_tool_calls_use_context_user_and_send_pauses_for_confirmation(
    tmp_path: Path,
) -> None:
    send_args = {
        "draft_id": "draft-1",
        "expected_to": "person@example.com",
        "expected_cc": "",
        "expected_bcc": "",
        "expected_subject": "Subject",
        "expected_content_sha256": "a" * 64,
    }
    async with _ready_toolset(tmp_path) as (toolset, service, _):
        tools = {t.name: t for t in await toolset.get_tools(_ctx())}
        result = await tools["gmail_search_messages"].run_async(
            args={"query": "invoices"}, tool_context=_ctx("telegram-chat-42-thread-1")
        )
        assert result == {"messages": []}
        service.search_messages.assert_awaited_once_with(
            USER_ID, query="invoices", max_results=10, page_token=None
        )

        pending_ctx = _ctx()
        pending = await tools["gmail_send_draft"].run_async(
            args=send_args, tool_context=pending_ctx
        )
        assert "requires confirmation" in pending["error"]
        assert pending_ctx.confirmation_requested is True
        service.send_draft.assert_not_awaited()

        approved = _ctx(confirmation=ToolConfirmation(confirmed=True))
        assert await tools["gmail_send_draft"].run_async(
            args=send_args, tool_context=approved
        ) == {"sent": True}
        service.send_draft.assert_awaited_once_with(USER_ID, **send_args)


@pytest.mark.parametrize(
    ("error", "expected_result"),
    [
        (
            GmailInputError("Gmail query is invalid"),
            {"status": "error", "error": "Gmail query is invalid"},
        ),
        (
            GmailApiError("Gmail request failed", error_code="backendError"),
            {
                "status": "error",
                "error": "Gmail request failed",
                "error_code": "backendError",
            },
        ),
        (
            RuntimeError("private email body"),
            {"status": "error", "error": "Gmail operation failed unexpectedly"},
        ),
    ],
)
async def test_gmail_tool_maps_known_and_unexpected_errors_safely(
    tmp_path: Path,
    error: Exception,
    expected_result: dict[str, Any],
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.ERROR, logger="blacki.features.gmail.tools")
    async with _ready_toolset(tmp_path) as (toolset, service, _):
        service.search_messages.side_effect = error
        search = next(
            t
            for t in await toolset.get_tools(_ctx())
            if t.name == "gmail_search_messages"
        )
        assert (
            await search.run_async(args={"query": "invoices"}, tool_context=_ctx())
            == expected_result
        )
        assert gt._ACTIVE_SERVICE.get() is None
        if type(error) is RuntimeError:
            assert (
                "RuntimeError" in caplog.text
                and "private email body" not in caplog.text
            )


async def test_large_gmail_results_spill_to_sandbox_or_truncate() -> None:
    ctx = _ctx()
    large = {
        "messages": [
            {
                "id": "message-1",
                "text_body": "x" * 9_000,
                "html_body": "<p>html</p>",
                "metadata": ["kept"],
            }
        ]
    }
    manager, sandbox = _sandbox_manager()
    with patch("blacki.features.gmail.tools.get_sandbox_manager", return_value=manager):
        compact = await gt._materialize_large_gmail_result(
            large, identity="message:message-1", tool_context=ctx
        )
    assert compact["body_storage"] == "sandbox"
    assert compact["sandbox_path"].startswith("/workspace/uploads/gmail-result-")
    assert compact["body_size_bytes"] == 9_000 + len("<p>html</p>")
    assert compact["messages"][0]["text_body"] == ""
    assert sandbox.files.write_file.await_args.args[0] == compact["sandbox_path"]
    assert json.loads(sandbox.files.write_file.await_args.args[1]) == large

    multi = {
        "messages": [
            {"text_body": "a" * 3_000, "html_body": "b" * 3_000},
            {"text_body": "c" * 3_000},
        ]
    }
    disabled_mgr, _ = _sandbox_manager(error="disabled")
    with patch(
        "blacki.features.gmail.tools.get_sandbox_manager", return_value=disabled_mgr
    ):
        trunc = await gt._materialize_large_gmail_result(
            multi, identity="thread:thread-1", tool_context=ctx
        )
    assert (
        trunc["body_storage"] == "inline_truncated" and trunc["body_truncated"] is True
    )
    assert len(trunc["messages"][0]["text_body"]) == 2_000
    assert len(trunc["messages"][0]["html_body"]) == 2_000
    assert len(trunc["messages"][1]["text_body"]) == 2_000

    failing_mgr, _ = _sandbox_manager(write_side_effect=RuntimeError("write failed"))
    with patch(
        "blacki.features.gmail.tools.get_sandbox_manager", return_value=failing_mgr
    ):
        failed = await gt._materialize_large_gmail_result(
            {"text_body": "x" * 9_000}, identity="message:write-fails", tool_context=ctx
        )
    assert failed["body_storage"] == "inline_truncated"

    for unchanged in ({"text_body": "", "html_body": None}, {"text_body": "small"}):
        assert (
            await gt._materialize_large_gmail_result(
                unchanged, identity="message:skip", tool_context=ctx
            )
            is unchanged
        )

    unserializable = {
        "text_body": "body",
        "html_body": 1,
        "bad": object(),
        "items": ["v"],
    }
    assert gt._map_gmail_bodies(unserializable, lambda _: "")["text_body"] == ""
    assert gt._truncate_gmail_result(unserializable)["html_body"] == 1
    with patch("blacki.features.gmail.tools.get_sandbox_manager") as get_mgr:
        fallback = await gt._materialize_large_gmail_result(
            unserializable, identity="message:bad", tool_context=ctx
        )
        get_mgr.assert_not_called()
    assert fallback["body_storage"] == "inline_truncated"


@pytest.mark.parametrize("cleanup_fails", [False, True])
async def test_gmail_attachment_download_failure_paths(
    cleanup_fails: bool, caplog: pytest.LogCaptureFixture
) -> None:
    service = MagicMock()
    service.storage = MagicMock(
        is_initialized=True, has_connection=AsyncMock(return_value=True)
    )
    service.download_attachment = AsyncMock(
        return_value=_fake_attachment("../private.pdf")
    )
    manager, sandbox = _sandbox_manager(
        write_side_effect=RuntimeError("write secret"),
        delete_side_effect=RuntimeError("cleanup secret") if cleanup_fails else None,
    )
    caplog.set_level(logging.WARNING, logger="blacki.features.gmail.tools")
    token = gt._ACTIVE_SERVICE.set(service)
    try:
        with (
            patch(
                "blacki.features.gmail.tools.get_sandbox_manager", return_value=manager
            ),
            pytest.raises(GmailError, match="could not be written"),
        ):
            await gt.gmail_download_attachment("message-1", "1", tool_context=_ctx())
        sandbox.files.delete_files.assert_awaited_once_with(
            ["/workspace/uploads/gmail-ee189c10d3f76374-private.pdf"]
        )
        if cleanup_fails:
            assert "cleanup secret" not in caplog.text

        disabled_mgr, _ = _sandbox_manager(error="sandbox disabled")
        with (
            patch(
                "blacki.features.gmail.tools.get_sandbox_manager",
                return_value=disabled_mgr,
            ),
            pytest.raises(GmailCredentialError, match="unavailable"),
        ):
            await gt.gmail_download_attachment("message-1", "1", tool_context=_ctx())
    finally:
        gt._ACTIVE_SERVICE.reset(token)


async def test_all_gmail_wrappers_use_the_active_user_scoped_service(
    tmp_path: Path,
) -> None:
    async with _ready_toolset(tmp_path) as (_, service, _):
        for name, rv in (
            ("get_message", {"message": True}),
            ("get_thread", {"thread": True}),
            ("list_drafts", {"drafts": []}),
            ("get_draft", {"draft": True}),
            ("create_draft", {"created": True}),
            ("list_labels", {"labels": []}),
            ("create_label", {"label": True}),
            ("modify_message_labels", {"message": True}),
            ("modify_thread_labels", {"thread": True}),
            ("download_attachment", _fake_attachment()),
        ):
            setattr(service, name, AsyncMock(return_value=rv))

        ctx = _ctx("telegram-chat-42-thread-5")
        manager, _ = _sandbox_manager()
        expected_path = "/workspace/uploads/gmail-ee189c10d3f76374-invoice.pdf"
        token = gt._ACTIVE_SERVICE.set(service)
        try:
            assert await gt.gmail_search_messages("query", tool_context=ctx) == {
                "messages": []
            }
            assert await gt.gmail_get_message("message-1", tool_context=ctx) == {
                "message": True
            }
            assert await gt.gmail_get_thread("thread-1", tool_context=ctx) == {
                "thread": True
            }
            with patch(
                "blacki.features.gmail.tools.get_sandbox_manager", return_value=manager
            ):
                assert await gt.gmail_download_attachment(
                    "message-1", "1", tool_context=ctx
                ) == {
                    "status": "success",
                    "filename": "invoice.pdf",
                    "mime_type": "application/pdf",
                    "size_bytes": 4,
                    "sandbox_path": expected_path,
                }
            assert await gt.gmail_list_drafts(tool_context=ctx) == {"drafts": []}
            assert await gt.gmail_get_draft("draft-1", tool_context=ctx) == {
                "draft": True
            }
            assert await gt.gmail_create_draft(
                "person@example.com", "Subject", "body", tool_context=ctx
            ) == {"created": True}
            assert await gt.gmail_send_draft(
                "draft-1",
                "person@example.com",
                "",
                "",
                "Subject",
                "a" * 64,
                tool_context=ctx,
            ) == {"sent": True}
            assert await gt.gmail_list_labels(tool_context=ctx) == {"labels": []}
            assert await gt.gmail_create_label("Projects", tool_context=ctx) == {
                "label": True
            }
            assert await gt.gmail_modify_message_labels(
                "message-1", ["Label_1"], [], tool_context=ctx
            ) == {"message": True}
            assert await gt.gmail_modify_thread_labels(
                "thread-1", ["Label_1"], [], tool_context=ctx
            ) == {"thread": True}
        finally:
            gt._ACTIVE_SERVICE.reset(token)

        service.get_message.assert_awaited_once_with(USER_ID, message_id="message-1")
        service.get_thread.assert_awaited_once_with(
            USER_ID, thread_id="thread-1", max_messages=25
        )
        service.download_attachment.assert_awaited_once_with(
            USER_ID, message_id="message-1", part_id="1"
        )
        service.create_draft.assert_awaited_once_with(
            USER_ID,
            to="person@example.com",
            subject="Subject",
            body="body",
            cc=None,
            bcc=None,
            reply_to_message_id=None,
        )


@pytest.mark.parametrize(
    ("user_id", "state"),
    [
        ("local", {}),
        (USER_ID, {"telegram_chat_type": "group"}),
        (USER_ID, {"user_id": "telegram-chat-43"}),
        (USER_ID, {"telegram_chat_id": 43}),
        (USER_ID, {"telegram_chat_id": 42, "temp:telegram_sender_user_id": 43}),
    ],
)
async def test_service_context_rejects_mismatched_session_metadata(
    user_id: str, state: dict[str, Any]
) -> None:
    with pytest.raises(GmailCredentialError):
        async with gt._service_for_context(_ctx(user_id, state=state)):
            raise AssertionError("context should not open")


async def test_service_context_factory_and_storage_lifecycle(tmp_path: Path) -> None:
    cfg = make_config()
    async with _ready_toolset(tmp_path) as (_, service, storage):
        token = gt._ACTIVE_SERVICE.set(service)
        try:
            with pytest.raises(GmailCredentialError):
                await gt.gmail_search_messages(
                    "q", tool_context=_ctx("telegram-chat-43")
                )
        finally:
            gt._ACTIVE_SERVICE.reset(token)

        with patch(
            "blacki.features.gmail.tools.GmailConfig.from_environment",
            return_value=None,
        ):
            with pytest.raises(GmailConfigurationError):
                async with gt._service_for_context(_ctx()):
                    raise AssertionError("context should not open")
            with pytest.raises(GmailConfigurationError):
                gt.create_gmail_toolset()

        with (
            patch(
                "blacki.features.gmail.tools.GmailConfig.from_environment",
                return_value=cfg,
            ),
            patch(
                "blacki.features.gmail.tools.get_container",
                side_effect=RuntimeError("container unavailable"),
            ),
        ):
            with pytest.raises(GmailCredentialError):
                async with gt._service_for_context(_ctx()):
                    raise AssertionError("context should not open")
            with pytest.raises(GmailCredentialError):
                gt.create_gmail_toolset(config=cfg)

        with (
            patch(
                "blacki.features.gmail.tools.GmailConfig.from_environment",
                return_value=cfg,
            ),
            patch(
                "blacki.features.gmail.tools.get_container",
                return_value=SimpleNamespace(gmail_storage=storage),
            ),
        ):
            async with gt._service_for_context(_ctx()) as (owned_svc, uid):
                assert uid == USER_ID and owned_svc is not service
            with pytest.raises(GmailCredentialError):
                async with gt._service_for_context(_ctx("telegram-chat-43")):
                    raise AssertionError("unconnected context should not open")

        raw_conn = await create_connection(tmp_path / "uninitialized.db")
        uninit_storage = SqliteGmailStorage(raw_conn, asyncio.Lock())
        uninit_service = GmailService(cfg, uninit_storage)
        token = gt._ACTIVE_SERVICE.set(uninit_service)
        try:
            with pytest.raises(GmailCredentialError):
                await gt.gmail_search_messages("q", tool_context=_ctx())
            assert uninit_storage.is_initialized is True
        finally:
            gt._ACTIVE_SERVICE.reset(token)
            await uninit_service.close()
            await raw_conn.close()

        await gt.GmailToolset(config=cfg, storage=storage).close()
        await gt.create_gmail_toolset(config=cfg, storage=storage).close()
