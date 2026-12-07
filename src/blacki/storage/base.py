"""Base class for SQLite-backed storage implementations."""

from __future__ import annotations

import asyncio
import logging
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager, nullcontext, suppress
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import aiosqlite

logger = logging.getLogger(__name__)


class SqlStorage(ABC):
    """Abstract base class for SQLite-backed storage.

    Provides common initialization pattern with thread-safe schema creation
    and unified query helpers that abstract away SQLite-specific patterns.

    Attributes:
        _conn: The aiosqlite connection.
        _lock: Async lock for thread-safe operations (shared across storages).
        _schema_ready: Whether schema has been created.
    """

    def __init__(self, conn: aiosqlite.Connection, lock: asyncio.Lock) -> None:
        """Initialize storage with a SQLite connection.

        Args:
            conn: aiosqlite connection.
            lock: Shared lock for write operations.
        """
        self._conn = conn
        self._lock = lock
        self._schema_ready = False

    async def initialize(self) -> None:
        """Ensure schema is created.

        Thread-safe: uses lock to prevent concurrent initialization.
        Idempotent: returns early if already initialized.
        """
        async with self._lock:
            if self._schema_ready:
                return
            await self._create_tables()
            self._schema_ready = True
            logger.info("%s schema ready (SQLite)", self.__class__.__name__)

    async def close(self) -> None:
        """Mark storage as uninitialized.

        Note: Connection lifecycle is managed externally (by AppContainer).
        """
        async with self._lock:
            self._schema_ready = False

    @property
    def is_initialized(self) -> bool:
        """Return True if storage has been initialized."""
        return self._schema_ready

    @abstractmethod
    async def _create_tables(self) -> None:
        """Create tables and indexes.

        Override in subclasses to define schema.
        """

    async def _execute(
        self,
        query: str,
        params: tuple[Any, ...] = (),
        *,
        use_lock: bool = True,
    ) -> int:
        """Execute a write query and return lastrowid.

        Args:
            query: SQL query with ? placeholders.
            params: Query parameters.
            use_lock: Whether to acquire the write lock.

        Returns:
            The last inserted row ID.

        Raises:
            RuntimeError: If lastrowid is None after insert.
        """
        async with (
            self._lock if use_lock else nullcontext(),
            self._conn.execute(query, params) as cursor,
        ):
            if cursor.lastrowid is None:
                raise RuntimeError("Failed to get lastrowid after insert")
            return cursor.lastrowid

    async def _fetch_one(
        self,
        query: str,
        params: tuple[Any, ...] = (),
    ) -> dict[str, Any] | None:
        """Execute a query and return a single row as dict.

        Args:
            query: SQL query with ? placeholders.
            params: Query parameters.

        Returns:
            A dict representing the row, or None if no result.
        """
        async with self._conn.execute(query, params) as cursor:
            row = await cursor.fetchone()
            return dict(row) if row else None

    async def _fetch_all(
        self,
        query: str,
        params: tuple[Any, ...] = (),
    ) -> list[dict[str, Any]]:
        """Execute a query and return all rows as dicts.

        Args:
            query: SQL query with ? placeholders.
            params: Query parameters.

        Returns:
            A list of dicts representing the rows.
        """
        async with self._conn.execute(query, params) as cursor:
            rows = await cursor.fetchall()
            return [dict(r) for r in rows]

    @asynccontextmanager
    async def _transaction(self, begin_sql: str = "BEGIN") -> AsyncIterator[None]:
        """Run a locked SQLite transaction, rolling back on any failure."""
        async with self._lock:
            await self._conn.execute(begin_sql)
            try:
                yield
                await self._conn.execute("COMMIT")
            except BaseException:
                with suppress(Exception):
                    await self._conn.execute("ROLLBACK")
                raise

    async def _execute_write(
        self,
        query: str,
        params: tuple[Any, ...] = (),
        *,
        use_lock: bool = True,
    ) -> int:
        """Execute a write query and return affected rowcount."""
        async with (
            self._lock if use_lock else nullcontext(),
            self._conn.execute(query, params) as cursor,
        ):
            return cursor.rowcount

    async def _ensure_columns(
        self,
        table: str,
        columns: Mapping[str, str],
    ) -> None:
        """Add missing columns to an existing SQLite table."""
        async with self._conn.execute(f"PRAGMA table_info({table})") as cursor:
            existing = {str(row[1]) for row in await cursor.fetchall()}
        for name, definition in columns.items():
            if name not in existing:
                await self._conn.execute(
                    f"ALTER TABLE {table} ADD COLUMN {name} {definition}"
                )

    @property
    def conn(self) -> aiosqlite.Connection:
        """Get the underlying connection for advanced operations.

        Use with caution - bypasses the write lock.
        """
        return self._conn
