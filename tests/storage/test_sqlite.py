# mypy: disable-error-code="no-untyped-def"
"""Unit tests for SQLite connection management."""

from pathlib import Path

from blacki.core.storage.sqlite import create_connection


class TestCreateConnection:
    """Tests for create_connection function."""

    async def test_create_connection_creates_file(self, tmp_path: Path) -> None:
        """Should create database file and parent directories."""
        db_path = tmp_path / "subdir" / "test.db"

        conn = await create_connection(db_path)

        assert db_path.exists()
        assert db_path.parent.exists()

        await conn.close()

    async def test_create_connection_sets_row_factory(self, tmp_path: Path) -> None:
        """Should set row_factory to aiosqlite.Row."""
        db_path = tmp_path / "test.db"

        conn = await create_connection(db_path)

        assert conn.row_factory is not None

        await conn.close()

    async def test_create_connection_configures_pragmas(self, tmp_path: Path) -> None:
        """Should configure WAL mode and other pragmas."""
        db_path = tmp_path / "test.db"

        conn = await create_connection(db_path)

        async with conn.execute("PRAGMA journal_mode") as cursor:
            row = await cursor.fetchone()
            assert row is not None
            assert row[0].lower() == "wal"

        async with conn.execute("PRAGMA foreign_keys") as cursor:
            row = await cursor.fetchone()
            assert row is not None
            assert row[0] == 1

        await conn.close()
