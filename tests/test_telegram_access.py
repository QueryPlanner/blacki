"""Tests for local Telegram authorization and identity storage."""

import asyncio
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any, cast
from unittest.mock import AsyncMock, create_autospec, patch

import pytest

from blacki.core.storage.sqlite import create_connection
from blacki.surfaces.telegram import TelegramConfig
from blacki.surfaces.telegram.access import (
    TelegramAccessStorage,
    TelegramIdentity,
    get_telegram_access_storage,
)
from blacki.surfaces.telegram.api import TelegramApiClient, TelegramApiError
from blacki.surfaces.telegram.bot import TelegramBot
from blacki.surfaces.telegram.types import Update


@pytest.fixture
async def storage(tmp_path: Path) -> AsyncIterator[TelegramAccessStorage]:
    connection = await create_connection(tmp_path / "tools.db")
    result = TelegramAccessStorage(connection, asyncio.Lock())
    await result.initialize()
    try:
        yield result
    finally:
        await connection.close()


class _Runtime:
    def __init__(self, has_history: bool) -> None:
        self.has_history = has_history

    async def has_existing_session(self, **_kwargs: object) -> bool:
        return self.has_history


def _update(text: str, *, chat_type: str = "private", sender_id: int = 42) -> Update:
    return Update.model_validate(
        {
            "update_id": 1,
            "message": {
                "message_id": 2,
                "date": "2026-08-20T00:00:00Z",
                "chat": {"id": 42, "type": chat_type},
                "from": {"id": sender_id, "first_name": "Ada", "username": "ada"},
                "text": text,
            },
        }
    )


def _callback_update(*, message: dict[str, object] | None) -> Update:
    return Update.model_validate(
        {
            "update_id": 1,
            "callback_query": {
                "id": "callback-1",
                "from": {"id": 42, "first_name": "Ada"},
                "chat_instance": "instance-1",
                "data": "setting:model",
                "message": message,
            },
        }
    )


def _bot(
    storage: TelegramAccessStorage,
    *,
    has_history: bool = False,
    access_code: str | None = "test-access-code",
) -> TelegramBot:
    config = TelegramConfig.model_validate(
        {
            "TELEGRAM_ENABLED": True,
            "TELEGRAM_BOT_TOKEN": "test-token-123",
            "TELEGRAM_ACCESS_CODE": access_code,
        }
    )
    bot = TelegramBot(config, _Runtime(has_history), access_storage=storage)  # type: ignore[arg-type]
    api = create_autospec(TelegramApiClient, instance=True)
    api.send_message = AsyncMock()
    api.delete_message = AsyncMock()
    bot._api = api
    return bot


async def test_storage_authorization_and_identity(
    storage: TelegramAccessStorage,
) -> None:
    await storage.grant(
        42, source="passphrase", access_code_fingerprint="before-rotation"
    )
    assert await storage.is_authorized(42, "before-rotation") is True
    assert await storage.is_authorized(42, "after-rotation") is False
    assert await storage.has_authorization_record(42) is True

    await storage.grant(42, source="legacy")
    assert await storage.is_authorized(42, "after-rotation") is True

    await storage.record_identity(TelegramIdentity(42, "First Name", "first"))
    await storage.record_identity(TelegramIdentity(42, "New Name", "new"))
    row = await storage._fetch_one(
        "SELECT display_name, username FROM telegram_identities"
        " WHERE telegram_user_id = ?",
        (42,),
    )
    assert row == {"display_name": "New Name", "username": "new"}


async def test_get_telegram_access_storage_uses_initialized_container(
    tmp_path: Path,
) -> None:
    from blacki.container import (
        reset_container_for_tests,
        set_container_from_connection,
    )

    connection = await create_connection(tmp_path / "tools.db")
    container = set_container_from_connection(connection)
    try:
        with pytest.raises(RuntimeError, match="not initialized"):
            get_telegram_access_storage()
        await container.telegram_access_storage.initialize()
        assert get_telegram_access_storage() is container.telegram_access_storage
    finally:
        reset_container_for_tests()
        await connection.close()


async def test_start_access_code_and_legacy_authorization(
    storage: TelegramAccessStorage,
) -> None:
    bot = _bot(storage)
    assert await bot._authorize_update(_update("/start test-access-code")) is False
    assert await storage.is_authorized(42, bot._access_code_fingerprint()) is True
    assert cast(AsyncMock, cast(Any, bot.api).delete_message).await_count == 1
    assert await bot._authorize_update(_update("normal message")) is True


async def test_historical_chat_grandfathered_and_rotated_passphrase_blocked(
    storage: TelegramAccessStorage,
) -> None:
    bot = _bot(storage, has_history=True)
    assert await bot._authorize_update(_update("normal message")) is True
    assert await storage.is_authorized(42, "rotated-code") is True

    await storage.grant(42, source="passphrase", access_code_fingerprint="old-code")
    assert await bot._authorize_update(_update("normal message")) is False
    assert await storage.is_authorized(42, bot._access_code_fingerprint()) is False


async def test_open_mode_identity_recording_and_fallbacks(
    storage: TelegramAccessStorage,
) -> None:
    bot = _bot(storage, access_code=None)
    assert await bot._authorize_update(_update("normal message")) is True
    row = await storage._fetch_one(
        "SELECT display_name, username FROM telegram_identities"
        " WHERE telegram_user_id = ?",
        (42,),
    )
    assert row == {"display_name": "Ada", "username": "ada"}

    bot.access_storage = None
    with patch(
        "blacki.surfaces.telegram.bot.get_telegram_access_storage",
        side_effect=RuntimeError("storage is not initialized"),
    ):
        assert await bot._authorize_update(_update("normal message")) is True

    await storage._conn.close()
    bot.access_storage = storage
    assert await bot._authorize_update(_update("normal message")) is True


async def test_denied_and_invalid_updates(storage: TelegramAccessStorage) -> None:
    bot = _bot(storage)
    api = cast(Any, bot.api)

    assert await bot._authorize_update(_update("hello")) is False
    api.send_message.assert_awaited_once()

    api.send_message.reset_mock()
    api.delete_message.side_effect = TelegramApiError("delete failed", 400)
    assert await bot._authorize_update(_update("/start wrong-code")) is False
    assert await storage.is_authorized(42, bot._access_code_fingerprint()) is False
    api.delete_message.assert_awaited_once()
    api.send_message.assert_awaited_once()

    assert await bot._authorize_update(_update("hello", chat_type="group")) is False
    assert await bot._authorize_update(_update("hello", sender_id=7)) is False

    assert await bot._authorize_update(_callback_update(message=None)) is False
    private_msg = {
        "message_id": 2,
        "date": "2026-08-20T00:00:00Z",
        "chat": {"id": 42, "type": "private"},
        "from": {"id": 42, "first_name": "Ada"},
        "text": "Settings",
    }
    assert await bot._authorize_update(_callback_update(message=private_msg)) is False
    assert api.answer_callback_query.await_count == 2

    cast(Any, storage).is_authorized = AsyncMock(side_effect=RuntimeError("database"))
    assert await bot._authorize_update(_update("hello")) is False

    handle_update = AsyncMock()
    with patch.object(bot, "_handle_update", new=handle_update):
        await bot._safe_handle_update(_update("hello"))
    handle_update.assert_not_awaited()
