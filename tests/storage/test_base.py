# mypy: disable-error-code="no-untyped-def"
"""Unit tests for SqlStorage base class."""

import asyncio
from unittest.mock import AsyncMock

import aiosqlite
import pytest

from blacki.core.storage.base import SqlStorage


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

    async def test_execute_with_lock(self, storage) -> None:
        """Should execute query with lock by default."""
        rid = await storage._execute(
            "INSERT INTO test_table (value) VALUES (?)", ("test_value",)
        )

        assert rid == 1

        row = await storage._fetch_one("SELECT * FROM test_table WHERE id = ?", (rid,))
        assert row is not None
        assert row["value"] == "test_value"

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
    """Tests for conn property and shared SQLite helpers."""

    async def test_conn_returns_underlying_connection(self, storage, conn) -> None:
        """Should return the underlying connection."""
        assert storage.is_initialized
        await storage.initialize()
        assert storage.conn is conn

    async def test_transaction_commits_and_rolls_back(self, storage) -> None:
        async with storage._transaction():
            await storage._execute(
                "INSERT INTO test_table (value) VALUES (?)", ("ok",), use_lock=False
            )
        with pytest.raises(RuntimeError, match="boom"):
            async with storage._transaction():
                await storage._execute(
                    "INSERT INTO test_table (value) VALUES (?)",
                    ("bad",),
                    use_lock=False,
                )
                raise RuntimeError("boom")
        rows = await storage._fetch_all("SELECT value FROM test_table")
        assert rows == [{"value": "ok"}]

    async def test_transaction_rolls_back_failed_commit(self, storage) -> None:
        await storage.conn.execute("PRAGMA foreign_keys = ON")
        await storage.conn.execute("CREATE TABLE parent (id INTEGER PRIMARY KEY)")
        await storage.conn.execute(
            "CREATE TABLE child ("
            "id INTEGER PRIMARY KEY, "
            "parent_id INTEGER REFERENCES parent(id) DEFERRABLE INITIALLY DEFERRED"
            ")"
        )
        with pytest.raises(aiosqlite.IntegrityError):
            async with storage._transaction():
                await storage._execute(
                    "INSERT INTO child (parent_id) VALUES (?)", (999,), use_lock=False
                )
        async with storage._transaction():
            await storage._execute(
                "INSERT INTO test_table (value) VALUES (?)",
                ("after-commit-error",),
                use_lock=False,
            )
        rows = await storage._fetch_all("SELECT value FROM test_table")
        assert rows == [{"value": "after-commit-error"}]

    async def test_execute_write_and_ensure_columns(self, storage) -> None:
        rid = await storage._execute(
            "INSERT INTO test_table (value) VALUES (?)", ("v1",)
        )
        assert (
            await storage._execute_write(
                "UPDATE test_table SET value = ? WHERE id = ?", ("v2", rid)
            )
            == 1
        )
        assert (
            await storage._execute_write(
                "DELETE FROM test_table WHERE id = ?", (rid,), use_lock=False
            )
            == 1
        )
        await storage._ensure_columns(
            "test_table", {"value": "TEXT", "extra": "TEXT DEFAULT ''"}
        )
        await storage._ensure_columns("test_table", {"extra": "TEXT DEFAULT ''"})
        async with storage.conn.execute("PRAGMA table_info(test_table)") as cursor:
            cols = {row[1] for row in await cursor.fetchall()}
        assert "extra" in cols
