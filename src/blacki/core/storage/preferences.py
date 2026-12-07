"""Persistent storage for user preferences backed by SQLite."""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from typing import Any

from blacki.core.storage.base import SqlStorage
from blacki.core.timezone import now_utc

logger = logging.getLogger(__name__)
_MISSING = object()
_UPSERT_SQL = """
    INSERT INTO user_preferences (user_id, key, value, updated_at)
    VALUES (?, ?, ?, ?)
    ON CONFLICT (user_id, key) DO UPDATE
    SET value = excluded.value, updated_at = excluded.updated_at
"""


class PreferenceConflictError(RuntimeError):
    """Raised when an atomic preference update is based on stale state."""


class SqlitePreferencesStorage(SqlStorage):
    """Storage for user preferences using SQLite via aiosqlite."""

    async def _create_tables(self) -> None:
        await self._conn.execute("""
            CREATE TABLE IF NOT EXISTS user_preferences (
                user_id TEXT NOT NULL,
                key TEXT NOT NULL,
                value TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (user_id, key)
            )
        """)

    async def get(self, user_id: str, key: str, default: Any = None) -> Any:
        """Get a preference value."""
        row = await self._fetch_one(
            "SELECT value FROM user_preferences WHERE user_id = ? AND key = ?",
            (user_id, key),
        )
        return default if row is None else json.loads(row["value"])

    async def set(self, user_id: str, key: str, value: Any) -> None:
        """Set a preference value."""
        now = now_utc().isoformat(timespec="seconds")
        await self._execute_write(_UPSERT_SQL, (user_id, key, json.dumps(value), now))
        logger.info("Updated preference %s for user %s", key, user_id)

    async def update_dict(
        self,
        user_id: str,
        key: str,
        updates: Mapping[str, Any],
        *,
        defaults: Mapping[str, Any] | None = None,
        expected: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Atomically merge JSON object fields into one preference."""
        now = now_utc().isoformat(timespec="seconds")
        async with self._lock:
            row = await self._fetch_one(
                "SELECT value FROM user_preferences WHERE user_id = ? AND key = ?",
                (user_id, key),
            )
            current: dict[str, Any] = {}
            if row is not None:
                try:
                    decoded = json.loads(row["value"])
                except (TypeError, json.JSONDecodeError):
                    decoded = None
                if isinstance(decoded, dict):
                    current.update(decoded)

            for field, value in (defaults or {}).items():
                current.setdefault(field, value)
            conflicts = [
                field
                for field, value in (expected or {}).items()
                if current.get(field, _MISSING) != value
            ]
            if conflicts:
                names = ", ".join(sorted(conflicts))
                raise PreferenceConflictError(
                    f"Preference fields changed during update: {names}"
                )

            current.update(dict(updates))
            await self._execute_write(
                _UPSERT_SQL, (user_id, key, json.dumps(current), now), use_lock=False
            )

        logger.info("Updated preference fields %s for user %s", key, user_id)
        return current

    async def delete(self, user_id: str, key: str) -> bool:
        """Delete a preference."""
        return (
            await self._execute_write(
                "DELETE FROM user_preferences WHERE user_id = ? AND key = ?",
                (user_id, key),
            )
            > 0
        )


def get_preferences_storage() -> SqlitePreferencesStorage:
    """Return the process-wide singleton SqlitePreferencesStorage instance."""
    from blacki.container import get_container

    storage = get_container().preferences_storage
    if not storage.is_initialized:
        raise RuntimeError(
            "Preferences storage not initialized. Call storage.initialize() first."
        )
    return storage
