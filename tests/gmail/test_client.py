"""HTTP-boundary tests for Gmail REST operations and credential refresh."""

from __future__ import annotations

import asyncio
import base64
import json
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from blacki.features.gmail import client as gc
from blacki.features.gmail import errors as ge
from blacki.features.gmail.config import GMAIL_SCOPE

from .conftest import (
    TOKEN_URL,
    USER_ID,
    b64url,
    gmail_session,
    json_response,
    make_config,
    make_message,
    token_payload,
)


def _decode_raw(raw: str) -> str:
    return base64.urlsafe_b64decode(raw + "=" * (-len(raw) % 4)).decode()


async def test_search_read_thread_and_pagination(tmp_path: Path) -> None:
    calls: list[httpx.Request] = []

    def check_list(req: httpx.Request) -> dict[str, Any]:
        assert req.url.params["includeSpamTrash"] == "false"
        assert req.url.params["pageToken"] == "page-2"
        return {
            "messages": [{"id": "message-1", "threadId": "thread-1"}],
            "nextPageToken": "page-3",
            "resultSizeEstimate": 1,
        }

    routes = {
        "/messages": check_list,
        "/messages/message-1": make_message(),
        "/threads/thread-1": {
            "id": "thread-1",
            "messages": [make_message(), make_message("message-2")],
        },
    }
    async with gmail_session(tmp_path, routes, calls=calls) as (service, *_):
        result = await service.search_messages(
            USER_ID, query="from:sender@example.com", max_results=5, page_token="page-2"
        )
        assert result["messages"] == [{"id": "message-1", "thread_id": "thread-1"}]
        assert result["next_page_token"].startswith("page-")
        assert result["next_page_token"].endswith("3")
        message = await service.get_message(USER_ID, message_id="message-1")
        assert message["text_body"] == "hello" and message["subject"] == "Subject"
        thread = await service.get_thread(USER_ID, thread_id="thread-1", max_messages=1)
        assert len(thread["messages"]) == 1 and len(calls) == 4


@pytest.mark.parametrize(
    ("headers", "expected"),
    [
        (
            [
                {"name": "From", "value": "s@e.com"},
                {"name": "X-No-Value"},
                {"name": "Subject", "value": "S"},
            ],
            {"from": "s@e.com", "x-no-value": "", "subject": "S"},
        ),
        (
            [
                {"name": "From", "value": "s@e.com"},
                {"name": "X-Empty", "value": ""},
                {"name": "Subject", "value": "S"},
            ],
            {"from": "s@e.com", "x-empty": "", "subject": "S"},
        ),
        (
            [
                {"name": None, "value": "ignored"},
                {"name": "To", "value": "p@e.com"},
                {"name": "Subject", "value": "S"},
            ],
            {"to": "p@e.com", "subject": "S"},
        ),
        (
            [
                {"name": "From", "value": "s@e.com"},
                "malformed",
                {"name": "Subject", "value": "S"},
            ],
            {"from": "s@e.com", "subject": "S"},
        ),
    ],
)
async def test_message_headers_are_tolerant_per_entry(
    tmp_path: Path, headers: list[Any], expected: dict[str, str]
) -> None:
    async with gmail_session(tmp_path, {"": make_message(headers=headers)}) as (
        service,
        *_,
    ):
        msg = await service.get_message(USER_ID, message_id="message-1")
        assert msg["text_body"] == "hello" and msg["headers"] == expected


@pytest.mark.parametrize(
    "payload",
    [
        {"threadId": "thread-1", "payload": {}},
        {"id": "message-1", "payload": {}},
        {"id": "message-1", "threadId": "thread-1"},
    ],
)
def test_message_required_fields_remain_strict(payload: dict[str, Any]) -> None:
    with pytest.raises(ge.GmailMalformedResponseError):
        gc._normalize_message(payload)


async def test_mime_decoding_keeps_attachment_metadata_only(tmp_path: Path) -> None:
    part = {
        "partId": "1",
        "mimeType": "application/pdf",
        "filename": "invoice.pdf",
        "body": {"attachmentId": "attachment-1", "size": 4096},
    }
    async with gmail_session(tmp_path, {"": make_message(extra_parts=[part])}) as (
        service,
        *_,
    ):
        msg = await service.get_message(USER_ID, message_id="message-1")
        assert msg["attachments"] == [
            {
                "filename": "invoice.pdf",
                "mime_type": "application/pdf",
                "size": 4096,
                "attachment_id": "attachment-1",
                "part_id": "1",
            }
        ]


async def test_draft_creation_reply_and_send_recheck(tmp_path: Path) -> None:
    draft_subject = "Draft subject"
    calls: list[httpx.Request] = []

    def create_draft(req: httpx.Request) -> dict[str, Any]:
        body = json.loads(req.content)
        decoded = _decode_raw(body["message"]["raw"])
        assert "To: person@example.com" in decoded
        assert "In-Reply-To: <message@example.com>" in decoded
        assert body["message"]["threadId"] == "thread-1"
        return {"id": "draft-1", "message": make_message(body="draft body")}

    routes = {
        "/messages/message-1": make_message(subject="Original", body="original"),
        "POST /drafts": create_draft,
        "/drafts/draft-1": lambda _: {
            "id": "draft-1",
            "message": make_message(subject=draft_subject),
        },
        "/drafts/send": {"id": "sent-1", "threadId": "thread-1"},
    }
    send_kwargs: dict[str, Any] = {
        "draft_id": "draft-1",
        "expected_to": "person@example.com",
        "expected_cc": "",
        "expected_bcc": "",
        "expected_subject": "Draft subject",
        "expected_content_sha256": gc._normalize_message(
            make_message(subject="Draft subject")
        )["content_sha256"],
    }
    async with gmail_session(tmp_path, routes, calls=calls) as (service, *_):
        draft = await service.create_draft(
            USER_ID,
            to="person@example.com",
            subject="Reply",
            body="draft body",
            reply_to_message_id="message-1",
        )
        assert draft["draft_id"] == "draft-1"
        result = await service.send_draft(USER_ID, **send_kwargs)
        assert result["sent"] is True and result["message"]["id"] == "sent-1"
        assert any(r.url.path.endswith("/drafts/send") for r in calls)

        draft_subject = "Changed"
        with pytest.raises(ge.GmailDraftChangedError):
            await service.send_draft(USER_ID, **send_kwargs)


async def test_draft_creation_optional_recipients_and_missing_headers(
    tmp_path: Path,
) -> None:
    no_msg_id = [
        {"name": "From", "value": "sender@example.com"},
        {"name": "To", "value": "person@example.com"},
        {"name": "Subject", "value": "Original"},
    ]

    def check_draft(req: httpx.Request) -> dict[str, Any]:
        body = json.loads(req.content)
        decoded = _decode_raw(body["message"]["raw"])
        assert "Cc: copy@example.com" in decoded and "Bcc: blind@example.com" in decoded
        assert (
            "In-Reply-To:" not in decoded and body["message"]["threadId"] == "thread-1"
        )
        return {"id": "draft-1", "message": make_message()}

    routes = {
        "/messages/original": make_message(headers=no_msg_id),
        "/drafts": check_draft,
    }
    async with gmail_session(tmp_path, routes) as (service, *_):
        result = await service.create_draft(
            USER_ID,
            to="person@example.com",
            subject="Subject",
            body="body",
            cc="copy@example.com",
            bcc="blind@example.com",
            reply_to_message_id="original",
        )
        assert result["draft_id"] == "draft-1"


@pytest.mark.parametrize("missing_header", ["To", "Subject"])
async def test_draft_missing_recipient_or_subject_never_sends(
    tmp_path: Path, missing_header: str
) -> None:
    headers = [
        h
        for h in (
            {"name": "From", "value": "sender@example.com"},
            {"name": "To", "value": "person@example.com"},
            {"name": "Subject", "value": "Subject"},
        )
        if h["name"] != missing_header
    ]
    calls: list[httpx.Request] = []
    routes = {
        "/drafts/draft-1": {"id": "draft-1", "message": make_message(headers=headers)}
    }
    async with gmail_session(tmp_path, routes, calls=calls) as (service, *_):
        with pytest.raises(ge.GmailDraftChangedError):
            await service.send_draft(
                USER_ID,
                draft_id="draft-1",
                expected_to="person@example.com",
                expected_cc="",
                expected_bcc="",
                expected_subject="Subject",
                expected_content_sha256="0" * 64,
            )
        assert not any(r.url.path.endswith("/drafts/send") for r in calls)


async def test_labels_and_input_bounds(tmp_path: Path) -> None:
    routes = {
        "GET /labels": {
            "labels": [{"id": "Label_1", "name": "Projects", "type": "user"}]
        },
        "POST /labels": {"id": "Label_2", "name": "Later", "type": "user"},
        "GET /messages/message-1": make_message(),
        "/messages/message-1/modify": {
            "id": "message-1",
            "threadId": "thread-1",
            "labelIds": ["Label_1"],
        },
    }
    async with gmail_session(tmp_path, routes) as (service, *_):
        assert (await service.list_labels(USER_ID))["labels"][0]["name"] == "Projects"
        assert (await service.create_label(USER_ID, name="Later"))["id"] == "Label_2"
        modified = await service.modify_message_labels(
            USER_ID,
            message_id="message-1",
            add_label_ids=["Label_1"],
            remove_label_ids=[],
        )
        assert modified["label_ids"] == ["Label_1"]
        for coro in (
            service.search_messages(USER_ID, query="in:trash"),
            service.modify_message_labels(
                USER_ID,
                message_id="message-1",
                add_label_ids=["TRASH"],
                remove_label_ids=[],
            ),
            service.create_label(USER_ID, name="SENT"),
            service.search_messages(USER_ID, query="x", max_results=101),
            service.search_messages(USER_ID, query="x", page_token=" "),
            service.api.modify_labels(
                USER_ID,
                resource="users",
                resource_id="m1",
                add_label_ids=[],
                remove_label_ids=[],
            ),
            service.api.modify_labels(
                USER_ID,
                resource="messages",
                resource_id="m1",
                add_label_ids=["Label_1"],
                remove_label_ids=["Label_1"],
            ),
        ):
            with pytest.raises(ge.GmailInputError):
                await coro


async def test_refresh_serialization_and_token_cache_tracking(tmp_path: Path) -> None:
    refresh_calls = 0
    invalid = False

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal refresh_calls
        assert request.url == TOKEN_URL
        if invalid:
            return json_response(request, {"error": "invalid_grant"}, 400)
        refresh_calls += 1
        await asyncio.sleep(0.01)
        return json_response(
            request, {"access_token": f"access-{refresh_calls}", "expires_in": 3600}
        )

    async with gmail_session(tmp_path, handler, auto_token=False) as (
        service,
        storage,
        connection,
        _,
    ):
        tokens = await asyncio.gather(
            service.credentials.get_access_token(USER_ID),
            service.credentials.get_access_token(USER_ID),
        )
        assert list(tokens) == ["access-1", "access-1"] and refresh_calls == 1

        # Credential replacement invalidates cached token automatically
        await connection.execute(
            "UPDATE gmail_connections SET encrypted_refresh_token = ?, "
            "status = 'connected' WHERE telegram_user_id = ?",
            (service.config.cipher.encrypt("replacement-refresh"), USER_ID),
        )
        await connection.commit()
        assert await service.credentials.get_access_token(USER_ID) == "access-2"
        assert refresh_calls == 2

        # invalid_grant marks connection for reauthorization
        invalid = True
        service.credentials.invalidate(USER_ID)
        with pytest.raises(ge.GmailAuthorizationRequiredError):
            await service.credentials.get_access_token(USER_ID)
        row = await storage.get_connection(USER_ID)
        assert row is not None and row.status == "reauthorization_required"
        with pytest.raises(ge.GmailAuthorizationRequiredError):
            await service.credentials.get_access_token(USER_ID)


async def test_api_errors_retry_auth_and_malformed_responses(tmp_path: Path) -> None:
    api_calls = 0
    mode = "retry_rate_limit"

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal api_calls
        if request.url == TOKEN_URL:
            return json_response(
                request, token_payload(access_token=f"access-{api_calls}")
            )
        if mode == "malformed":
            return json_response(request, {"messages": "not-a-list"})
        api_calls += 1
        if api_calls == 1:
            return json_response(request, {"error": {"status": "UNAUTHENTICATED"}}, 401)
        return json_response(
            request,
            {"error": {"status": "RATE_LIMITED"}},
            429,
            headers={"Retry-After": "2"},
        )

    async with gmail_session(tmp_path, handler, auto_token=False) as (service, *_):
        with pytest.raises(ge.GmailRateLimitError) as error:
            await service.search_messages(USER_ID, query="x")
        assert error.value.retry_after_seconds == 2 and api_calls == 2
        mode = "malformed"
        with pytest.raises(ge.GmailMalformedResponseError):
            await service.search_messages(USER_ID, query="x")


async def test_body_limit_drafts_threads_and_spam_trash_guards(tmp_path: Path) -> None:
    calls: list[httpx.Request] = []
    routes = {
        "GET /drafts": {
            "drafts": [{"id": "draft-1", "message": {"id": "message-1"}}],
            "nextPageToken": "next",
            "resultSizeEstimate": 1,
        },
        "/drafts/draft-1": {"id": "draft-1", "message": make_message()},
        "POST /drafts": {"id": "draft-2", "message": make_message()},
        "/drafts/send": 204,
        "GET /threads/thread-1": {"id": "thread-1", "messages": [make_message()]},
        "/threads/thread-1/modify": 204,
        "/messages/big": make_message(body="x" * (gc.MAX_MESSAGE_BODY_BYTES + 1)),
        "/messages/spam-message": make_message("spam-message", label_ids=["SPAM"]),
        "/threads/trash-thread": {
            "id": "trash-thread",
            "messages": [
                make_message("trash-message", "trash-thread", label_ids=["TRASH"])
            ],
        },
    }
    async with gmail_session(tmp_path, routes, calls=calls) as (service, *_):
        assert await service.list_drafts(
            USER_ID, max_results=2, page_token="next-1"
        ) == {
            "drafts": [{"id": "draft-1", "message": {"id": "message-1"}}],
            "next_page_token": "next",
            "result_size_estimate": 1,
        }
        assert (await service.get_draft(USER_ID, draft_id="draft-1"))[
            "draft_id"
        ] == "draft-1"
        assert (await service.api.create_draft(USER_ID, raw_message="raw"))[
            "draft_id"
        ] == "draft-2"
        assert await service.api.send_draft(USER_ID, draft_id="draft-1") == {
            "sent": True,
            "draft_id": "draft-1",
        }
        assert await service.modify_thread_labels(
            USER_ID,
            thread_id="thread-1",
            add_label_ids=["Label_1"],
            remove_label_ids=[],
        ) == {"id": "thread-1", "label_ids": []}
        with pytest.raises(ge.GmailInputError):
            await service.get_message(USER_ID, message_id="big")

        calls.clear()
        for coro in (
            service.get_message(USER_ID, message_id="spam-message"),
            service.modify_message_labels(
                USER_ID,
                message_id="spam-message",
                add_label_ids=["Label_1"],
                remove_label_ids=[],
            ),
            service.get_thread(USER_ID, thread_id="trash-thread"),
            service.modify_thread_labels(
                USER_ID,
                thread_id="trash-thread",
                add_label_ids=["Label_1"],
                remove_label_ids=[],
            ),
        ):
            with pytest.raises(ge.GmailAccessDeniedError):
                await coro
        assert all(r.method == "GET" for r in calls)


async def test_send_draft_normalizes_returned_message(tmp_path: Path) -> None:
    routes = {"/drafts/send": make_message(message_id="sent-1")}
    async with gmail_session(tmp_path, routes) as (service, *_):
        result = await service.api.send_draft(USER_ID, draft_id="draft-1")
        assert result["sent"] is True and result["message"]["id"] == "sent-1"


async def test_api_request_empty_transport_auth_revocation_and_owned_clients(
    tmp_path: Path,
) -> None:
    mode = "empty"
    api_calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal api_calls
        if mode == "transport":
            raise httpx.ConnectError("network unavailable", request=request)
        api_calls += 1
        if mode == "auth":
            return httpx.Response(401, request=request)
        if request.url.path.endswith("/no-content"):
            return httpx.Response(204, request=request)
        return httpx.Response(200, content=b"", request=request)

    async with gmail_session(tmp_path, handler) as (service, storage, _, _):
        assert await service.api._request(USER_ID, "GET", "empty") == {}
        assert await service.api._request(USER_ID, "GET", "no-content") == {}

        mode = "transport"
        with pytest.raises(ge.GmailTransportError):
            await service.api._request(USER_ID, "GET", "transport")
        assert await service.api.revoke("refresh") is False

        mode = "auth"
        with pytest.raises(ge.GmailAuthError):
            await service.api._request(USER_ID, "GET", "auth")
        assert api_calls >= 4

        manager = gc.GmailCredentialManager(service.config, storage)
        owned_mgr_client = await manager._client()
        await manager.close()
        assert owned_mgr_client.is_closed is True

        api_creds = gc.GmailCredentialManager(service.config, storage)
        api = gc.GmailApiClient(api_creds)
        owned_api_client = await api._client()
        await api.close()
        assert owned_api_client.is_closed is True
        await api_creds.close()


async def test_credential_manager_metadata_scopes_rotation_and_ciphertext(
    tmp_path: Path,
) -> None:
    response_body: dict[str, Any] = token_payload(refresh_token="rotated-refresh")

    async def handler(request: httpx.Request) -> httpx.Response:
        return json_response(request, response_body)

    async with gmail_session(tmp_path, handler, auto_token=False) as (
        service,
        storage,
        connection,
        _,
    ):
        with pytest.raises(ge.GmailCredentialError):
            await service.credentials.get_access_token("telegram-chat-43")

        await connection.execute(
            "UPDATE gmail_connections SET scopes_json = '[]' "
            "WHERE telegram_user_id = ?",
            (USER_ID,),
        )
        await connection.commit()
        with pytest.raises(ge.GmailMissingScopeError):
            await service.credentials.get_access_token(USER_ID)
        stored = await storage.get_connection(USER_ID)
        assert stored is not None and stored.status == "reauthorization_required"

        await connection.execute(
            "UPDATE gmail_connections SET encrypted_refresh_token = '', "
            "status = 'connected' WHERE telegram_user_id = ?",
            (USER_ID,),
        )
        await connection.commit()
        service.credentials.invalidate(USER_ID)
        with pytest.raises(ge.GmailCredentialError):
            await service.credentials.get_access_token(USER_ID)

        await connection.execute(
            "UPDATE gmail_connections SET scopes_json = ?, "
            "encrypted_refresh_token = ?, status = 'connected' "
            "WHERE telegram_user_id = ?",
            (
                json.dumps([GMAIL_SCOPE]),
                service.config.cipher.encrypt("refresh"),
                USER_ID,
            ),
        )
        await connection.commit()
        service.credentials.invalidate(USER_ID)
        assert await service.credentials.get_access_token(USER_ID) == "access"
        stored = await storage.get_connection(USER_ID)
        assert stored is not None
        assert (
            service.config.cipher.decrypt(stored.encrypted_refresh_token)
            == "rotated-refresh"
        )

        service.credentials.invalidate(USER_ID)
        with (
            patch.object(
                storage, "replace_refresh_token", AsyncMock(return_value=False)
            ),
            pytest.raises(ge.GmailAuthorizationRequiredError),
        ):
            await service.credentials.get_access_token(USER_ID)

        response_body = token_payload(scope="other.scope")
        service.credentials.invalidate(USER_ID)
        with pytest.raises(ge.GmailMissingScopeError):
            await service.credentials.get_access_token(USER_ID)
        stored = await storage.get_connection(USER_ID)
        assert stored is not None and stored.status == "reauthorization_required"

        await connection.execute(
            "UPDATE gmail_connections SET encrypted_refresh_token = ?, "
            "status = 'connected' WHERE telegram_user_id = ?",
            ("not-a-valid-ciphertext", USER_ID),
        )
        await connection.commit()
        service.credentials.invalidate(USER_ID)
        with pytest.raises(ge.GmailAuthorizationRequiredError):
            await service.credentials.get_access_token(USER_ID)


async def test_credential_refresh_and_code_exchange_error_mapping(
    tmp_path: Path,
) -> None:
    responses: dict[str, Callable[[httpx.Request], httpx.Response]] = {
        "rate_limit": lambda r: json_response(
            r, {"error": "slow_down"}, 429, headers={"Retry-After": "3"}
        ),
        "api_error": lambda r: json_response(r, {"error": "backend"}, 500),
        "malformed": lambda r: json_response(r, {"expires_in": 3600}),
        "invalid_grant": lambda r: json_response(r, {"error": "invalid_grant"}, 400),
        "bad_json": lambda r: httpx.Response(200, content=b"not-json", request=r),
        "no_access": lambda r: json_response(r, {"refresh_token": "refresh"}),
        "no_refresh": lambda r: json_response(r, {"access_token": "access"}),
        "missing_scope": lambda r: json_response(
            r, {"access_token": "access", "refresh_token": "refresh"}
        ),
        "ok": lambda r: json_response(r, token_payload(refresh_token="refresh")),
    }
    mode = "transport"

    async def handler(request: httpx.Request) -> httpx.Response:
        if mode == "transport":
            raise httpx.ConnectError("oauth unavailable", request=request)
        return responses[mode](request)

    async with gmail_session(tmp_path, handler, auto_token=False) as (
        service,
        _,
        _,
        client,
    ):
        for current_mode, exc_type in (
            ("transport", ge.GmailTransportError),
            ("rate_limit", ge.GmailRateLimitError),
            ("api_error", ge.GmailApiError),
            ("malformed", ge.GmailMalformedResponseError),
        ):
            mode = current_mode
            with pytest.raises(exc_type) as err:
                await service.credentials._refresh("refresh")
            if current_mode == "rate_limit":
                assert isinstance(err.value, ge.GmailRateLimitError)
                assert err.value.retry_after_seconds == 3

        with pytest.raises(ge.GmailInputError):
            await gc.exchange_code_for_tokens(
                code="", config=service.config, http_client=client
            )
        for current_mode, exchange_exc in (
            ("transport", ge.GmailTransportError),
            ("invalid_grant", ge.GmailAuthorizationRequiredError),
            ("api_error", ge.GmailApiError),
            ("bad_json", ge.GmailMalformedResponseError),
            ("no_access", ge.GmailMalformedResponseError),
            ("no_refresh", ge.GmailCredentialError),
            ("missing_scope", ge.GmailMissingScopeError),
        ):
            mode = current_mode
            with pytest.raises(exchange_exc):
                await gc.exchange_code_for_tokens(
                    code="code", config=service.config, http_client=client
                )

    mode = "ok"
    owned_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    with patch(
        "blacki.features.gmail.client.httpx.AsyncClient", return_value=owned_client
    ):
        result = await gc.exchange_code_for_tokens(code="code", config=make_config())
    expected_access = "access"
    assert result["access_token"] == expected_access and owned_client.is_closed is True


def test_gmail_response_and_http_error_helpers() -> None:
    assert gc._headers(None) == {}
    assert gc._header_map({"headers": {"Subject": "Hello", 1: "ignored"}}) == {
        "subject": "Hello"
    }
    assert gc._header_map({"headers": ["not-a-map"]}) == {}
    assert gc._optional_string(" value ") == "value"
    assert gc._optional_string(" ") is None and gc._optional_string(1) is None
    assert gc._optional_int(None) is None and gc._optional_int(2.9) == 2
    assert gc._positive_expiry(2) == 2.0
    assert gc._scope_set(None) == set()
    assert gc._scope_set(f"{GMAIL_SCOPE} other") == {GMAIL_SCOPE, "other"}
    assert gc._object({"id": "one"}, "object") == {"id": "one"}
    assert gc._object_list(None, "items", "objects") == []
    assert gc._string_list(["one"], "items") == ["one"]
    assert gc._required_string({"id": " value "}, "id") == "value"
    html_part = {
        "mimeType": "text/html",
        "filename": "",
        "body": {"data": b64url("<p>hello</p>"), "size": 12},
        "parts": None,
    }
    assert (
        gc._normalize_message(make_message(extra_parts=[html_part]))["html_body"]
        == "<p>hello</p>"
    )

    for bad_call in (
        lambda: gc._headers("not-a-list"),
        lambda: gc._optional_int("2"),
        lambda: gc._positive_expiry(0),
        lambda: gc._scope_set([GMAIL_SCOPE]),
        lambda: gc._object([], "object"),
        lambda: gc._object_list({}, "items", "objects"),
        lambda: gc._string_list([1], "items"),
        lambda: gc._required_string({}, "id"),
        lambda: gc._decode_body("not-base64!"),
        lambda: gc._response_object(httpx.Response(200, content=b"bad"), "Gmail"),
        lambda: gc._response_object(httpx.Response(200, json=[]), "Gmail"),
    ):
        with pytest.raises(ge.GmailMalformedResponseError):
            bad_call()

    with pytest.raises(ge.GmailInputError):
        gc._decode_body("x" * (gc.MAX_MESSAGE_BODY_BYTES * 2))
    with pytest.raises(ge.GmailAccessDeniedError):
        gc._require_user_id("local")

    assert gc._response_error_code(httpx.Response(500, content=b"bad")) is None
    assert gc._response_error_code(httpx.Response(500, json=[])) is None
    assert (
        gc._response_error_code(
            httpx.Response(500, json={"error": {"status": "STATUS"}})
        )
        == "STATUS"
    )
    assert (
        gc._response_error_code(httpx.Response(500, json={"error": "backend"}))
        == "backend"
    )
    assert gc._response_error_code(httpx.Response(500, json={"error": {}})) is None
    assert gc._retry_after(httpx.Response(429)) is None
    assert gc._retry_after(httpx.Response(429, headers={"Retry-After": "bad"})) is None
    assert (
        gc._retry_after(httpx.Response(429, headers={"Retry-After": "999999"})) is None
    )
    assert gc._retry_after(httpx.Response(429, headers={"Retry-After": "1.5"})) == 1.5
    with pytest.raises(ge.GmailAuthError):
        gc._raise_api_error(httpx.Response(401, json={"error": "auth"}))
    with pytest.raises(ge.GmailApiError):
        gc._raise_api_error(httpx.Response(500, json={"error": "server"}))
    assert ge.safe_provider_error_code(" safe_code-1") == "safe_code-1"
    for bad_code in (1, "café", "bad code", "x" * 81):
        assert ge.safe_provider_error_code(bad_code) is None


def test_gmail_input_validation_helpers() -> None:
    params: dict[str, str] = {}
    gc._add_page_token(params, None)
    assert params == {}
    gc._add_page_token(params, "next")
    assert params == {"pageToken": "next"}
    assert gc._parse_recipients(None, field_name="cc", required=False) == ()

    too_many = ", ".join(f"p{i}@example.com" for i in range(gc.MAX_RECIPIENTS + 1))
    for bad_call in (
        lambda: gc._add_page_token({}, " "),
        lambda: gc._add_page_token({}, "x" * (gc.MAX_PAGE_TOKEN_LENGTH + 1)),
        lambda: gc._validate_query(""),
        lambda: gc._validate_query("x\x00"),
        lambda: gc._validate_query("x" * (gc.MAX_QUERY_LENGTH + 1)),
        lambda: gc._validate_count(0, 10, "count"),
        lambda: gc._validate_resource_id("bad id", "message_id"),
        lambda: gc._validate_subject(""),
        lambda: gc._validate_body("x" * (gc.MAX_BODY_LENGTH + 1)),
        lambda: gc._parse_recipients(None, field_name="to", required=True),
        lambda: gc._parse_recipients("bad address", field_name="to", required=True),
        lambda: gc._parse_recipients(too_many, field_name="to", required=True),
        lambda: gc._parse_recipients("x\x00@y.example", field_name="to", required=True),
        lambda: gc._validate_label_name("TRASH"),
        lambda: gc._validate_label_ids("Label_1", "labels"),
        lambda: gc._validate_label_ids(["Label_1"] * (gc.MAX_LABEL_IDS + 1), "labels"),
        lambda: gc._validate_label_ids(["x" * (gc.MAX_LABEL_ID_LENGTH + 1)], "labels"),
    ):
        with pytest.raises(ge.GmailInputError):
            bad_call()


@pytest.mark.parametrize(
    ("headers", "overrides", "expected"),
    [
        ({"to": "person@example.com", "subject": "Subject"}, {}, True),
        ({"subject": "Subject"}, {}, False),
        ({"to": "person@example.com"}, {}, False),
        (
            {"to": "person@example.com", "subject": "Subject"},
            {"expected_subject": ""},
            False,
        ),
        (
            {"to": "person@example.com", "subject": "Subject"},
            {"expected_content_sha256": "b" * 64},
            False,
        ),
    ],
)
def test_draft_match_requires_send_metadata(
    headers: dict[str, str], overrides: dict[str, str], expected: bool
) -> None:
    msg = {"headers": headers, "content_sha256": "a" * 64}
    kwargs = {
        "expected_to": "person@example.com",
        "expected_cc": "",
        "expected_bcc": "",
        "expected_subject": "Subject",
        "expected_content_sha256": "a" * 64,
        **overrides,
    }
    assert gc._draft_matches(msg, **kwargs) is expected


async def test_external_inline_and_bad_attachment_downloads(tmp_path: Path) -> None:
    ext_bytes, inline_bytes = b"pdf-data", b"inline"
    ext_part = {
        "partId": "1",
        "mimeType": "application/pdf",
        "filename": "invoice.pdf",
        "body": {"attachmentId": "attachment-1", "size": len(ext_bytes)},
    }
    inline_part = {
        "partId": "2",
        "mimeType": "text/plain",
        "filename": "note.txt",
        "body": {"data": b64url(inline_bytes), "size": len(inline_bytes)},
    }
    bad_b64 = {
        "partId": "3",
        "mimeType": "application/pdf",
        "filename": "bad.pdf",
        "body": {"attachmentId": "bad-b64", "size": 4},
    }
    bad_len = {
        "partId": "4",
        "mimeType": "application/pdf",
        "filename": "len.pdf",
        "body": {"attachmentId": "bad-len", "size": 3},
    }
    calls: list[httpx.Request] = []
    routes = {
        "/messages/message-1": make_message(
            extra_parts=[ext_part, inline_part, bad_b64, bad_len]
        ),
        "/attachments/attachment-1": {"data": b64url(ext_bytes)},
        "/attachments/bad-b64": {"data": "not-base64!"},
        "/attachments/bad-len": {"data": b64url("four")},
    }
    async with gmail_session(tmp_path, routes, calls=calls) as (service, *_):
        assert await service.download_attachment(
            USER_ID, message_id="message-1", part_id="1"
        ) == gc.GmailAttachmentDownload(
            "invoice.pdf", "application/pdf", len(ext_bytes), ext_bytes
        )

        calls.clear()
        inline = await service.download_attachment(
            USER_ID, message_id="message-1", part_id="2"
        )
        assert inline.data == inline_bytes and inline.filename == "note.txt"
        assert not any("/attachments/" in r.url.path for r in calls)

        for bad_part_id in ("3", "4"):
            with pytest.raises(ge.GmailMalformedResponseError):
                await service.download_attachment(
                    USER_ID, message_id="message-1", part_id=bad_part_id
                )


async def test_attachment_download_size_missing_and_negative_checks(
    tmp_path: Path,
) -> None:
    body: dict[str, Any] = {"data": b64url("12345"), "size": 5}
    routes = {
        "": lambda _: make_message(
            extra_parts=[
                {
                    "partId": "1",
                    "mimeType": "application/octet-stream",
                    "filename": "large.bin",
                    "body": body,
                }
            ]
        )
    }
    async with gmail_session(
        tmp_path, routes, config=make_config(max_attachment_bytes=4)
    ) as (
        service,
        *_,
    ):
        for part_id in ("missing", "1"):
            with pytest.raises(ge.GmailInputError):
                await service.download_attachment(
                    USER_ID, message_id="message-1", part_id=part_id
                )

        body = {"data": b64url("data")}
        assert (
            await service.download_attachment(
                USER_ID, message_id="message-1", part_id="1"
            )
        ).data == b"data"

        body = {"data": b64url("data"), "size": -1}
        with pytest.raises(ge.GmailMalformedResponseError):
            await service.download_attachment(
                USER_ID, message_id="message-1", part_id="1"
            )


def test_attachment_data_decoder_and_mime_traversal_limits() -> None:
    for bad_val, exc_type in (
        (None, ge.GmailMalformedResponseError),
        ("not-base64!", ge.GmailMalformedResponseError),
        ("A" * 100, ge.GmailInputError),
        (b64url("12345"), ge.GmailInputError),
    ):
        with pytest.raises(exc_type):
            gc._decode_attachment_data(bad_val, max_bytes=4)
    with (
        patch("blacki.features.gmail.client.base64.b64decode", return_value=b""),
        pytest.raises(ge.GmailMalformedResponseError),
    ):
        gc._decode_attachment_data("AA", max_bytes=4)

    deep: dict[str, Any] = {"partId": "root", "body": {}}
    cursor = deep
    for index in range(gc.MAX_MIME_DEPTH + 1):
        child: dict[str, Any] = {"partId": str(index), "body": {}}
        cursor["parts"] = [child]
        cursor = child
    with pytest.raises(ge.GmailMalformedResponseError):
        gc._find_message_part({"payload": deep}, "missing")
    deep_msg = make_message()
    deep_msg["payload"] = deep
    with pytest.raises(ge.GmailMalformedResponseError):
        gc._normalize_message(deep_msg)

    for count in (gc.MAX_MIME_PARTS + 1, gc.MAX_MIME_PARTS):
        with pytest.raises(ge.GmailMalformedResponseError):
            gc._find_message_part(
                {"payload": {"body": {}, "parts": [{}] * count}}, "missing"
            )
    assert gc._find_message_part({"payload": {"body": {}}}, "missing") is None
    assert (
        gc._find_message_part({"payload": {"body": {}, "parts": None}}, "missing")
        is None
    )

    too_many_parts = make_message()
    too_many_parts["payload"]["parts"] = [
        {"body": {}, "partId": str(i)} for i in range(gc.MAX_MIME_PARTS)
    ]
    with pytest.raises(ge.GmailMalformedResponseError):
        gc._normalize_message(too_many_parts)

    too_many_attachments = make_message()
    too_many_attachments["payload"]["parts"] = [
        {"body": {}, "filename": f"file-{i}.bin", "partId": str(i)}
        for i in range(gc.MAX_MIME_ATTACHMENTS + 1)
    ]
    with pytest.raises(ge.GmailMalformedResponseError):
        gc._normalize_message(too_many_attachments)


async def test_disconnect_and_empty_thread_and_raw_message_edge_cases(
    tmp_path: Path,
) -> None:
    routes = {"GET /threads/thread-1": {"id": "thread-1", "messages": []}}
    async with gmail_session(tmp_path, routes) as (service, storage, connection, _):
        with pytest.raises(ge.GmailMalformedResponseError, match="no messages"):
            await service.modify_thread_labels(
                USER_ID,
                thread_id="thread-1",
                add_label_ids=["Label_1"],
                remove_label_ids=[],
            )
        await connection.execute(
            "UPDATE gmail_connections SET encrypted_refresh_token = ? "
            "WHERE telegram_user_id = ?",
            ("bad-ciphertext", USER_ID),
        )
        await connection.commit()
        assert await service.disconnect(USER_ID) is True
        assert await storage.get_connection(USER_ID) is None

    mock_svc = MagicMock()
    raw, thread_id = await gc._build_raw_message(
        mock_svc,
        USER_ID,
        to="person@example.com",
        subject="Subject",
        body="body",
        cc=None,
        bcc=None,
        reply_to_message_id=None,
    )
    assert raw and thread_id is None
    mock_svc.get_message.assert_not_called()

    bare = gc.GmailService.__new__(gc.GmailService)
    bare.storage = MagicMock(
        get_connection=AsyncMock(
            return_value=SimpleNamespace(encrypted_refresh_token="")
        ),
        remove_connection=AsyncMock(),
    )
    bare.credentials = MagicMock()
    bare.config = make_config()
    bare.api = MagicMock()
    assert await bare.disconnect(USER_ID) is True
    bare.api.revoke.assert_not_called()
    bare.storage.remove_connection.assert_awaited_once_with(USER_ID)
    bare.credentials.invalidate.assert_called_once_with(USER_ID)
