"""Shared helpers for Gmail unit and HTTP-boundary tests."""

from __future__ import annotations

import asyncio
import base64
from collections.abc import AsyncIterator, Callable, Coroutine, Mapping
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import aiosqlite
import httpx
from cryptography.fernet import Fernet

from blacki.core.storage.sqlite import create_connection
from blacki.features.gmail.client import GmailService
from blacki.features.gmail.config import GMAIL_SCOPE, GmailConfig
from blacki.features.gmail.storage import SqliteGmailStorage

USER_ID = "telegram-chat-42"
TOKEN_URL = httpx.URL("https://oauth2.googleapis.com/token")
Handler = Callable[[httpx.Request], Coroutine[None, None, httpx.Response]]


def make_config(**overrides: Any) -> GmailConfig:
    return GmailConfig(
        **{
            "client_id": "client-id",
            "client_secret": "client-secret",
            "redirect_uri": "https://example.test/integrations/gmail/callback",
            "token_encryption_key": Fernet.generate_key().decode(),
            **overrides,
        }
    )


def b64url(value: str | bytes) -> str:
    raw = value.encode() if isinstance(value, str) else value
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def json_response(
    request: httpx.Request, payload: Any, status_code: int = 200, **kwargs: Any
) -> httpx.Response:
    return httpx.Response(status_code, json=payload, request=request, **kwargs)


def token_payload(**overrides: Any) -> dict[str, Any]:
    return {
        "access_token": "access",
        "expires_in": 3600,
        "scope": GMAIL_SCOPE,
        **overrides,
    }


def extract_state(url: str) -> str:
    return parse_qs(urlsplit(url).query)["state"][0]


def make_message(
    message_id: str = "message-1",
    thread_id: str = "thread-1",
    *,
    subject: str = "Subject",
    to: str = "person@example.com",
    body: str = "hello",
    extra_parts: list[dict[str, Any]] | None = None,
    headers: list[Any] | None = None,
    label_ids: list[str] | None = None,
) -> dict[str, Any]:
    parts: list[dict[str, Any]] = [
        {
            "mimeType": "text/plain",
            "filename": "",
            "body": {"data": b64url(body), "size": len(body)},
        }
    ]
    if extra_parts:
        parts.extend(extra_parts)
    default_headers = [
        {"name": "From", "value": "sender@example.com"},
        {"name": "To", "value": to},
        {"name": "Subject", "value": subject},
        {"name": "Message-ID", "value": "<message@example.com>"},
    ]
    return {
        "id": message_id,
        "threadId": thread_id,
        "labelIds": ["INBOX"] if label_ids is None else label_ids,
        "snippet": body[:30],
        "internalDate": "1700000000000",
        "payload": {
            "mimeType": "multipart/alternative",
            "headers": default_headers if headers is None else headers,
            "parts": parts,
        },
    }


def _match_route(request: httpx.Request, routes: Mapping[str, Any]) -> httpx.Response:
    for key, value in routes.items():
        method, _, suffix = key.partition(" ")
        matched = (
            request.method == method and request.url.path.endswith(suffix)
            if suffix
            else request.url.path.endswith(key)
        )
        if not matched:
            continue
        resolved = value(request) if callable(value) else value
        if isinstance(resolved, httpx.Response):
            return resolved
        if isinstance(resolved, int):
            return httpx.Response(resolved, request=request)
        return json_response(request, resolved)
    raise AssertionError(request.url)


@asynccontextmanager
async def mock_http(handler: Handler) -> AsyncIterator[httpx.AsyncClient]:
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        yield client
    finally:
        await client.aclose()


@asynccontextmanager
async def gmail_storage(
    tmp_path: Path,
    *,
    config: GmailConfig | None = None,
    connect_users: dict[str, str] | None = None,
) -> AsyncIterator[tuple[aiosqlite.Connection, SqliteGmailStorage, GmailConfig]]:
    cfg = config or make_config()
    connection = await create_connection(tmp_path / "tools.db")
    storage = SqliteGmailStorage(connection, asyncio.Lock())
    await storage.initialize()
    for user_id, token in (connect_users or {}).items():
        await storage.save_connection(
            telegram_user_id=user_id,
            encrypted_refresh_token=cfg.cipher.encrypt(token),
            scopes=(GMAIL_SCOPE,),
        )
    try:
        yield connection, storage, cfg
    finally:
        await connection.close()


@asynccontextmanager
async def gmail_session(
    tmp_path: Path,
    handler: Handler | Mapping[str, Any],
    *,
    config: GmailConfig | None = None,
    auto_token: bool = True,
    calls: list[httpx.Request] | None = None,
) -> AsyncIterator[
    tuple[GmailService, SqliteGmailStorage, aiosqlite.Connection, httpx.AsyncClient]
]:
    async def dispatch(request: httpx.Request) -> httpx.Response:
        if calls is not None:
            calls.append(request)
        if auto_token and request.url == TOKEN_URL:
            return json_response(request, token_payload())
        if isinstance(handler, Mapping):
            return _match_route(request, handler)
        return await handler(request)

    async with (
        gmail_storage(
            tmp_path, config=config, connect_users={USER_ID: "refresh-token"}
        ) as (
            connection,
            storage,
            cfg,
        ),
        mock_http(dispatch) as client,
    ):
        service = GmailService(cfg, storage, http_client=client)
        try:
            yield service, storage, connection, client
        finally:
            await service.close()
