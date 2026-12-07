"""Tests for Gmail configuration and SQLite credential isolation."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import pytest
from cryptography.fernet import Fernet

from blacki.features.gmail.config import (
    GMAIL_SCOPE,
    GmailConfig,
    canonical_gmail_user_id,
    gmail_user_id_for_chat,
    resolve_gmail_redirect_uri,
)
from blacki.features.gmail.errors import (
    GmailAlreadyConnectedError,
    GmailConfigurationError,
    GmailCredentialError,
)
from blacki.features.gmail.storage import _connection_from_row

from .conftest import USER_ID, gmail_storage, make_config


def test_gmail_config_uses_one_restricted_scope_and_safe_redirect() -> None:
    env = {
        "GOOGLE_HEALTH_CLIENT_ID": " client ",
        "GOOGLE_HEALTH_CLIENT_SECRET": " secret ",
        "GOOGLE_HEALTH_TOKEN_ENCRYPTION_KEY": Fernet.generate_key().decode(),
        "GOOGLE_HEALTH_REDIRECT_URI": "https://example.test/integrations/google-health/callback",
    }
    config = GmailConfig.from_environment(env)
    assert config is not None
    assert config.client_id == "client"
    assert config.redirect_uri.endswith("/integrations/gmail/callback")
    auth_url = config.authorization_url("state")
    params = parse_qs(urlsplit(auth_url).query)
    assert params["scope"] == [GMAIL_SCOPE]
    assert "mail.google.com" not in auth_url
    assert "include_granted_scopes" not in params


@pytest.mark.parametrize(
    ("user_id", "expected"),
    [
        (USER_ID, USER_ID),
        ("telegram-chat-42-thread-7", USER_ID),
        ("telegram-chat-0", None),
        ("telegram-chat--100", None),
        ("local", None),
        ("telegram-chat-42-thread-x", None),
        (42, None),
    ],
)
def test_gmail_identity_is_private_and_topic_independent(
    user_id: object, expected: str | None
) -> None:
    assert canonical_gmail_user_id(user_id) == expected


def test_gmail_config_validation_and_redirects() -> None:
    assert GmailConfig.from_environment({}) is None
    assert (
        resolve_gmail_redirect_uri({})
        == "http://127.0.0.1:8080/integrations/gmail/callback"
    )
    assert (
        resolve_gmail_redirect_uri(
            {"GMAIL_REDIRECT_URI": "https://gmail.example.test/callback"}
        )
        == "https://gmail.example.test/callback"
    )
    assert (
        resolve_gmail_redirect_uri(
            {"GMAIL_REDIRECT_URI": "http://localhost:8080/callback"}
        )
        == "http://localhost:8080/callback"
    )
    assert gmail_user_id_for_chat(42) == USER_ID
    with pytest.raises(GmailConfigurationError):
        gmail_user_id_for_chat(-42)

    valid_env = {
        "GOOGLE_HEALTH_CLIENT_ID": "client",
        "GOOGLE_HEALTH_CLIENT_SECRET": "secret",
        "GOOGLE_HEALTH_TOKEN_ENCRYPTION_KEY": Fernet.generate_key().decode(),
    }
    configured = GmailConfig.from_environment(
        {**valid_env, "GMAIL_MAX_ATTACHMENT_BYTES": "4"}
    )
    assert configured is not None and configured.max_attachment_bytes == 4

    for env_override, pattern in (
        ({"GOOGLE_HEALTH_CLIENT_ID": "client"}, "incomplete"),
        ({**valid_env, "GMAIL_REDIRECT_URI": "http://example.test/callback"}, "HTTPS"),
        (
            {**valid_env, "GMAIL_MAX_ATTACHMENT_BYTES": "not-an-integer"},
            "positive integer",
        ),
        ({**valid_env, "GMAIL_MAX_ATTACHMENT_BYTES": "0"}, "positive integer"),
        ({**valid_env, "GOOGLE_HEALTH_TOKEN_ENCRYPTION_KEY": "not-a-fernet-key"}, None),
    ):
        with pytest.raises(GmailConfigurationError, match=pattern):
            GmailConfig.from_environment(env_override)
    with pytest.raises(GmailConfigurationError, match="positive integer"):
        make_config(max_attachment_bytes=0)


async def test_gmail_storage_state_is_hashed_single_use_and_expiring(
    tmp_path: Path,
) -> None:
    async with gmail_storage(tmp_path) as (connection, storage, _):
        state_hash = hashlib.sha256(b"unreturned-oauth-state").hexdigest()
        await storage.store_oauth_state(
            state_hash, "telegram-chat-42-thread-9", expires_at=200, now=100
        )
        assert await storage.consume_oauth_state(state_hash, now=150) == USER_ID
        assert await storage.consume_oauth_state(state_hash, now=150) is None

        expired_hash = hashlib.sha256(b"expired").hexdigest()
        await storage.store_oauth_state(
            expired_hash, "telegram-chat-43", expires_at=200, now=100
        )
        assert await storage.consume_oauth_state(expired_hash, now=200) is None

        with pytest.raises(GmailCredentialError):
            await storage.store_oauth_state("not-a-hash", USER_ID, expires_at=200)
        with pytest.raises(GmailCredentialError):
            await storage.store_oauth_state(
                state_hash, USER_ID, expires_at=100, now=100
            )
        async with connection.execute(
            "SELECT COUNT(*) FROM gmail_oauth_states"
        ) as cursor:
            row = await cursor.fetchone()
        assert row is not None and row[0] == 0


@pytest.mark.parametrize(
    "overrides",
    [
        {"scopes_json": None},
        {"scopes_json": "not-json"},
        {"scopes_json": "{}"},
        {"scopes_json": "[1]"},
        {"scopes_json": "[]", "encrypted_refresh_token": 1},
        {"scopes_json": "[]", "status": 1},
    ],
)
def test_gmail_storage_rejects_corrupt_connection_rows(
    overrides: dict[str, Any],
) -> None:
    row: dict[str, Any] = {
        "telegram_user_id": USER_ID,
        "scopes_json": "[]",
        "encrypted_refresh_token": "ciphertext",
        "status": "connected",
        "connected_at": 1,
        **overrides,
    }
    with pytest.raises(GmailCredentialError):
        _connection_from_row(row)


async def test_gmail_storage_rotation_encryption_and_isolation(tmp_path: Path) -> None:
    async with gmail_storage(tmp_path) as (connection, storage, config):
        enc1 = config.cipher.encrypt("refresh-one")
        await storage.save_connection(
            telegram_user_id="telegram-chat-42-thread-1",
            encrypted_refresh_token=enc1,
            scopes=(GMAIL_SCOPE,),
            connected_at=1,
        )
        await storage.save_connection(
            telegram_user_id="telegram-chat-43",
            encrypted_refresh_token=config.cipher.encrypt("refresh-two"),
            scopes=(GMAIL_SCOPE,),
            connected_at=2,
        )
        assert await storage.has_connection(USER_ID) is True
        assert await storage.has_connection("telegram-chat-43") is True
        with pytest.raises(GmailAlreadyConnectedError):
            await storage.save_connection(
                telegram_user_id=USER_ID,
                encrypted_refresh_token=config.cipher.encrypt("replacement"),
                scopes=(GMAIL_SCOPE,),
            )

        async with connection.execute(
            "SELECT encrypted_refresh_token FROM gmail_connections "
            "WHERE telegram_user_id = ?",
            (USER_ID,),
        ) as cursor:
            row = await cursor.fetchone()
        assert row is not None and row[0] == enc1 and "refresh-one" not in row[0]

        with pytest.raises(GmailCredentialError):
            await storage.replace_refresh_token(USER_ID, "")
        await storage.replace_refresh_token(USER_ID, config.cipher.encrypt("new-token"))
        stored = await storage.get_connection(USER_ID)
        assert stored is not None
        assert config.cipher.decrypt(stored.encrypted_refresh_token) == "new-token"

        await storage.mark_reauthorization_required(USER_ID)
        assert await storage.has_connection(USER_ID) is False
        await storage.save_connection(
            telegram_user_id=USER_ID,
            encrypted_refresh_token=config.cipher.encrypt("refresh-new"),
            scopes=(GMAIL_SCOPE,),
        )
        assert await storage.remove_connection(USER_ID) is not None
        assert await storage.has_connection(USER_ID) is False
        assert await storage.has_connection("telegram-chat-43") is True

        with pytest.raises(GmailCredentialError):
            await storage.get_connection("local")
        with pytest.raises(GmailCredentialError):
            await storage.save_connection(
                telegram_user_id="telegram-chat-44",
                encrypted_refresh_token="",
                scopes=(GMAIL_SCOPE,),
            )
        with pytest.raises(GmailCredentialError):
            await storage.save_connection(
                telegram_user_id="telegram-chat-44",
                encrypted_refresh_token=config.cipher.encrypt("no-scope"),
                scopes=(),
            )
