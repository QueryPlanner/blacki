"""Tests for Gmail's user-bound OAuth lifecycle."""

from __future__ import annotations

import hashlib
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from blacki.features.gmail.client import GmailService
from blacki.features.gmail.config import GMAIL_SCOPE
from blacki.features.gmail.errors import (
    GmailAlreadyConnectedError,
    GmailCredentialError,
    GmailInputError,
    GmailMissingScopeError,
)
from blacki.features.gmail.oauth import (
    GmailOAuthError,
    GmailOAuthService,
    _hash_state,
    begin_gmail_authorization,
    complete_web_authorization,
    create_gmail_authorization_url,
)

from .conftest import (
    TOKEN_URL,
    USER_ID,
    extract_state,
    gmail_storage,
    json_response,
    make_config,
    mock_http,
    token_payload,
)


async def test_oauth_state_is_bound_to_user_and_consumed_before_exchange(
    tmp_path: Path,
) -> None:
    async with gmail_storage(tmp_path) as (connection, storage, config):
        service = GmailOAuthService(config, storage)
        try:
            state = extract_state(
                await service.begin_authorization("telegram-chat-42-thread-3")
            )
            assert state
            async with connection.execute(
                "SELECT state_hash, telegram_user_id FROM gmail_oauth_states"
            ) as cursor:
                row = await cursor.fetchone()
            assert row is not None
            assert row[0] == hashlib.sha256(state.encode()).hexdigest() != state
            assert row[1] == USER_ID
            with pytest.raises(GmailOAuthError, match="did not include a code"):
                await service.complete_authorization(state=state, code=None)
            assert await storage.consume_oauth_state(row[0], now=0) is None
        finally:
            await service.close()


async def test_oauth_completion_encrypts_refresh_token_and_refuses_reconnect(
    tmp_path: Path,
) -> None:
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return json_response(request, token_payload(refresh_token="refresh-token"))

    async with (
        gmail_storage(tmp_path) as (_, storage, config),
        mock_http(handler) as client,
    ):
        service = GmailOAuthService(config, storage, http_client=client)
        try:
            state = extract_state(await service.begin_authorization(USER_ID))
            completion = await service.complete_authorization(
                state=state, code="authorization-code"
            )
            assert completion.connected is True
            assert completion.telegram_user_id == USER_ID
            row = await storage.get_connection(USER_ID)
            assert row is not None
            assert b"refresh-token" not in row.encrypted_refresh_token.encode()
            assert config.cipher.decrypt(row.encrypted_refresh_token) == "refresh-token"
            assert requests[0].url == TOKEN_URL
            with pytest.raises(GmailAlreadyConnectedError):
                await service.begin_authorization("telegram-chat-42-thread-4")
        finally:
            await service.close()


async def test_oauth_cancellation_and_missing_scope_are_safe(tmp_path: Path) -> None:
    async def missing_scope(request: httpx.Request) -> httpx.Response:
        return json_response(
            request,
            token_payload(
                refresh_token="refresh-token",
                scope="https://www.googleapis.com/auth/gmail.readonly",
            ),
        )

    async with (
        gmail_storage(tmp_path) as (_, storage, config),
        mock_http(missing_scope) as client,
    ):
        service = GmailOAuthService(config, storage, http_client=client)
        try:
            cancel_state = extract_state(await service.begin_authorization(USER_ID))
            cancelled = await service.complete_authorization(
                state=cancel_state, code=None, error="access_denied"
            )
            assert cancelled.connected is False
            assert await storage.get_connection(USER_ID) is None

            missing_state = extract_state(await service.begin_authorization(USER_ID))
            with pytest.raises(GmailMissingScopeError):
                await service.complete_authorization(
                    state=missing_state, code="authorization-code"
                )
            with pytest.raises(GmailOAuthError):
                await service.complete_authorization(
                    state=missing_state, code="authorization-code"
                )
        finally:
            await service.close()


async def test_disconnect_revokes_then_removes_only_one_user(tmp_path: Path) -> None:
    revoked: list[bytes] = []
    status = 200

    async def revoke_handler(request: httpx.Request) -> httpx.Response:
        revoked.append(request.content)
        return httpx.Response(status, request=request)

    users = {USER_ID: "token-one", "telegram-chat-43": "token-two"}
    async with (
        gmail_storage(tmp_path, connect_users=users) as (_, storage, config),
        mock_http(revoke_handler) as client,
    ):
        service = GmailOAuthService(config, storage, http_client=client)
        try:
            assert await service.disconnect("telegram-chat-42-thread-8") is True
            assert await storage.get_connection(USER_ID) is None
            assert await storage.get_connection("telegram-chat-43") is not None
            assert revoked and b"token-one" in revoked[0]
            assert await service.disconnect(USER_ID) is False

            status = 503
            await storage.save_connection(
                telegram_user_id=USER_ID,
                encrypted_refresh_token=config.cipher.encrypt("token-again"),
                scopes=(GMAIL_SCOPE,),
            )
            failed_service = GmailService(config, storage, http_client=client)
            try:
                assert await failed_service.disconnect(USER_ID) is True
                assert await storage.get_connection(USER_ID) is None
            finally:
                await failed_service.close()
        finally:
            await service.close()


async def test_convenience_oauth_wrappers_and_missing_dependencies(
    tmp_path: Path,
) -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return json_response(request, token_payload(refresh_token="refresh"))

    async with (
        gmail_storage(tmp_path) as (_, storage, config),
        mock_http(handler) as client,
    ):
        state = extract_state(
            await begin_gmail_authorization(USER_ID, config=config, storage=storage)
        )
        completion = await complete_web_authorization(
            code="code", state=state, config=config, storage=storage, http_client=client
        )
        assert completion.connected is True

        with (
            patch(
                "blacki.features.gmail.oauth.GmailConfig.from_environment",
                return_value=None,
            ),
            pytest.raises(GmailOAuthError, match="not configured"),
        ):
            await complete_web_authorization(
                code="code", state="state", config=None, storage=storage
            )
        with (
            patch(
                "blacki.features.gmail.oauth.get_container",
                side_effect=RuntimeError("container secret"),
            ),
            pytest.raises(GmailOAuthError, match="storage is not available"),
        ):
            await complete_web_authorization(
                code="code", state="state", config=config, storage=None
            )


async def test_oauth_owned_client_private_ids_and_completion_edge_cases(
    tmp_path: Path,
) -> None:
    async with gmail_storage(tmp_path) as (_, storage, config):
        owned = GmailOAuthService(config, storage)
        try:
            client = await owned._client()
            assert not bool(client.is_closed)
            with pytest.raises(GmailOAuthError):
                await owned.begin_authorization("local")
        finally:
            await owned.close()
        assert client.is_closed is True

        service = GmailOAuthService(config, storage, http_client=AsyncMock())
        try:
            state = extract_state(await service.begin_authorization(USER_ID))
            await storage.save_connection(
                telegram_user_id=USER_ID,
                encrypted_refresh_token=config.cipher.encrypt("existing"),
                scopes=(GMAIL_SCOPE,),
            )
            with pytest.raises(GmailAlreadyConnectedError):
                await service.complete_authorization(state=state, code="code")

            await storage.remove_connection(USER_ID)
            next_state = extract_state(await service.begin_authorization(USER_ID))
            with (
                patch(
                    "blacki.features.gmail.oauth.exchange_code_for_tokens",
                    new=AsyncMock(return_value={"scope": GMAIL_SCOPE}),
                ),
                pytest.raises(GmailCredentialError, match="refresh token"),
            ):
                await service.complete_authorization(state=next_state, code="code")
        finally:
            await service.close()


def test_oauth_state_and_authorization_url_validation() -> None:
    config = make_config()
    for bad_state in ("invalid state", "x" * 513):
        with pytest.raises(GmailOAuthError):
            _hash_state(bad_state)
    with pytest.raises(GmailInputError):
        create_gmail_authorization_url(config=config, state="invalid state")
    assert "state=valid" in create_gmail_authorization_url(config=config, state="valid")
