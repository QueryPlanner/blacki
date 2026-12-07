# mypy: disable-error-code="no-untyped-def,method-assign"
"""Tests for the dependency injection container."""

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import aiosqlite
import pytest

from blacki.container import (
    AppContainer,
    close_container,
    get_container,
    init_container,
    reset_container_for_tests,
    set_container,
    set_container_from_connection,
)
from blacki.surfaces.miniapp.store import MiniAppStore


@pytest.fixture(autouse=True)
def _reset_global_container():
    reset_container_for_tests()
    yield
    reset_container_for_tests()


@pytest.fixture
async def conn():
    c = await aiosqlite.connect(":memory:", isolation_level=None)
    yield c
    await c.close()


async def test_container_globals_and_lifecycle(conn) -> None:
    with pytest.raises(RuntimeError, match="not initialized"):
        get_container()

    mock_container = MagicMock(spec=AppContainer)
    mock_container.close = AsyncMock()
    set_container(mock_container)
    assert get_container() is mock_container

    await close_container()
    mock_container.close.assert_called_once()
    with pytest.raises(RuntimeError, match="not initialized"):
        get_container()
    await close_container()  # safe when None

    set_container(mock_container)
    set_container(None)
    with pytest.raises(RuntimeError, match="not initialized"):
        get_container()

    custom_lock = asyncio.Lock()
    c1 = set_container_from_connection(conn)
    assert c1.conn is conn and get_container() is c1
    c2 = set_container_from_connection(conn, lock=custom_lock)
    assert c2.lock is custom_lock

    with patch.object(AppContainer, "create", new_callable=AsyncMock) as mock_create:
        mock_create.return_value = mock_container
        assert await init_container("/tmp/test.db") is mock_container
        mock_create.assert_called_once_with("/tmp/test.db")
        assert get_container() is mock_container


@pytest.mark.parametrize(
    ("prop", "private_attr"),
    [
        ("reminder_storage", "_reminder_storage"),
        ("calorie_storage", "_calorie_storage"),
        ("workout_storage", "_workout_storage"),
        ("preferences_storage", "_preferences_storage"),
        ("telegram_access_storage", "_telegram_access_storage"),
        ("miniapp_store", "_miniapp_store"),
        ("declarative_db_storage", "_declarative_db_storage"),
        ("gmail_storage", "_gmail_storage"),
    ],
)
async def test_lazy_storage_properties(conn, prop: str, private_attr: str) -> None:
    container = AppContainer(conn=conn, _lock=asyncio.Lock())
    assert getattr(container, private_attr) is None
    first = getattr(container, prop)
    assert first is not None and getattr(container, private_attr) is first
    assert getattr(container, prop) is first
    if prop == "miniapp_store":
        assert isinstance(first, MiniAppStore)


async def test_close_and_initialize_storages(conn, tmp_path: Path) -> None:
    container = AppContainer(conn=conn, _lock=asyncio.Lock())
    storages = [
        container.reminder_storage,
        container.calorie_storage,
        container.workout_storage,
        container.preferences_storage,
        container.user_file_storage,
    ]
    mocks = [AsyncMock() for _ in storages]
    for s, m in zip(storages, mocks, strict=True):
        s.initialize = m
    await container.initialize_all_storages()
    for m in mocks:
        m.assert_called_once()

    declarative = container.declarative_db_storage
    user_files = container.user_file_storage
    user_files.close = AsyncMock()
    declarative.close = AsyncMock()
    await container._close_storages()
    for attr in (
        "_reminder_storage",
        "_calorie_storage",
        "_workout_storage",
        "_preferences_storage",
        "_declarative_db_storage",
        "_user_file_storage",
    ):
        assert getattr(container, attr) is None
    user_files.close.assert_awaited_once()
    declarative.close.assert_called_once()

    # Partial init close & full AppContainer.create + close
    _ = container.calorie_storage
    await container._close_storages()
    assert container._calorie_storage is None

    created = await AppContainer.create(tmp_path / "test.db")
    assert created.conn is not None and created.lock is not None
    rem = created.reminder_storage
    rem.close = AsyncMock()
    await created.close()
    rem.close.assert_called_once()
