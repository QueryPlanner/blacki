# mypy: disable-error-code="no-untyped-def"
"""Unit tests for SqlStorage base class."""

import asyncio
from unittest.mock import AsyncMock

import aiosqlite
import pytest

from blacki.storage.base import SqlStorage


class ConcreteStorage(SqlStorage):
    """Concrete implementation for testing abstract base class."""

    async def _create_tables(self) -> None:
        await self._conn.execute(
            "CREATE TABLE IF NOT EXISTS test_table (id INTEGER PRIMARY KEY, value TEXT)"
        )


@pytest.fixture
async def conn():
    """Create an in-memory SQLite connection for testing."""
    conn = await aiosqlite.connect(":memory:", isolation_level=None)
    conn.row_factory = aiosqlite.Row
    yield conn
    await conn.close()


@pytest.fixture
def lock():
    """Create a lock for write operations."""
    return asyncio.Lock()


@pytest.fixture
async def storage(conn, lock):
    """Create a storage instance with the test connection."""
    storage = ConcreteStorage(conn, lock)
    await storage.initialize()
    yield storage
    await storage.close()


class TestSqlStorageExecute:
    """Tests for _execute method."""

    @pytest.mark.asyncio
    async def test_execute_with_lock(self, storage) -> None:
        """Should execute query with lock by default."""
        rid = await storage._execute(
            "INSERT INTO test_table (value) VALUES (?)", ("test_value",)
        )

        assert rid == 1

        row = await storage._fetch_one("SELECT * FROM test_table WHERE id = ?", (rid,))
        assert row is not None
        assert row["value"] == "test_value"

    @pytest.mark.asyncio
    async def test_execute_without_lock(self, storage) -> None:
        """Should execute query without lock when use_lock=False."""
        rid = await storage._execute(
            "INSERT INTO test_table (value) VALUES (?)",
            ("test_value",),
            use_lock=False,
        )

        assert rid == 1

        row = await storage._fetch_one("SELECT * FROM test_table WHERE id = ?", (rid,))
        assert row is not None
        assert row["value"] == "test_value"

    @pytest.mark.asyncio
    async def test_execute_raises_runtime_error_when_lastrowid_none(
        self, conn, lock
    ) -> None:
        """Should raise RuntimeError when lastrowid is None after insert."""
        from unittest.mock import MagicMock

        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_cursor.lastrowid = None

        async_cm = MagicMock()
        async_cm.__aenter__ = AsyncMock(return_value=mock_cursor)
        async_cm.__aexit__ = AsyncMock(return_value=None)
        mock_conn.execute.return_value = async_cm

        storage = ConcreteStorage(mock_conn, lock)

        with pytest.raises(RuntimeError, match="Failed to get lastrowid after insert"):
            await storage._execute(
                "INSERT INTO test_table (value) VALUES (?)", ("test",)
            )

    @pytest.mark.asyncio
    async def test_execute_without_lock_raises_runtime_error_when_lastrowid_none(
        self, conn, lock
    ) -> None:
        """Should raise RuntimeError when lastrowid is None with use_lock=False."""
        from unittest.mock import MagicMock

        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_cursor.lastrowid = None

        async_cm = MagicMock()
        async_cm.__aenter__ = AsyncMock(return_value=mock_cursor)
        async_cm.__aexit__ = AsyncMock(return_value=None)
        mock_conn.execute.return_value = async_cm

        storage = ConcreteStorage(mock_conn, lock)

        with pytest.raises(RuntimeError, match="Failed to get lastrowid after insert"):
            await storage._execute(
                "INSERT INTO test_table (value) VALUES (?)",
                ("test",),
                use_lock=False,
            )


class TestSqlStorageConn:
    """Tests for conn property."""

    @pytest.mark.asyncio
    async def test_conn_returns_underlying_connection(self, storage, conn) -> None:
        """Should return the underlying connection."""
        result = storage.conn

        assert result is conn
