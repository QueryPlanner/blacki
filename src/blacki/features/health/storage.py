"""SQLite persistence for Google Health credentials and normalized records."""

from __future__ import annotations

import asyncio
import json
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import aiosqlite

from blacki.core.storage.base import SqlStorage
from blacki.core.timezone import now_utc

from .archive import HealthArchiveStorage
from .catalog import HEALTH_STREAMS, SCOPE_PREFIX
from .config import (
    GOOGLE_HEALTH_ARCHIVE_CONSENT_VERSION,
    GOOGLE_HEALTH_NUTRITION_SCOPES,
    safe_error_code,
)
from .nutrition_storage import NutritionStorage

_CONNECTION_COLS = (
    "telegram_user_id, encrypted_refresh_token, health_user_id, "
    "legacy_fitbit_user_id, scopes_json, status, connected_at, "
    "last_synced_at, last_refresh_requested_at, last_sync_error, "
    "generation, archive_consent_version"
)


@dataclass(frozen=True, slots=True)
class HealthConnection:
    """Stored Google Health connection metadata."""

    telegram_user_id: str
    encrypted_refresh_token: str | None
    health_user_id: str
    legacy_fitbit_user_id: str | None
    scopes: tuple[str, ...]
    status: str
    connected_at: str
    last_synced_at: str | None
    last_refresh_requested_at: str | None
    last_sync_error: str | None
    generation: str = ""
    archive_consent_version: int = 0

    @property
    def has_nutrition_scopes(self) -> bool:
        """Return whether this connection grants both nutrition permissions."""
        return set(GOOGLE_HEALTH_NUTRITION_SCOPES) <= set(self.scopes)

    @property
    def can_export_nutrition(self) -> bool:
        """Return whether this connection can dispatch provider meal writes."""
        return (
            self.status == "connected"
            and self.encrypted_refresh_token is not None
            and self.has_nutrition_scopes
        )


class SqliteGoogleHealthStorage(SqlStorage):
    """Store encrypted credentials, OAuth state, and normalized daily records."""

    def __init__(self, conn: aiosqlite.Connection, lock: asyncio.Lock) -> None:
        super().__init__(conn, lock)
        self._nutrition = NutritionStorage(conn, lock)
        self.archive = HealthArchiveStorage(conn, lock)

    async def _create_tables(self) -> None:
        for ddl in (
            """CREATE TABLE IF NOT EXISTS google_health_connections (
                telegram_user_id TEXT PRIMARY KEY, encrypted_refresh_token TEXT,
                health_user_id TEXT NOT NULL, legacy_fitbit_user_id TEXT,
                scopes_json TEXT NOT NULL, status TEXT NOT NULL,
                connected_at TEXT NOT NULL, last_synced_at TEXT,
                last_refresh_requested_at TEXT, last_sync_error TEXT)""",
            """CREATE TABLE IF NOT EXISTS google_health_oauth_states (
                state_hash TEXT PRIMARY KEY, telegram_user_id TEXT NOT NULL,
                expires_at TEXT NOT NULL, created_at TEXT NOT NULL)""",
            """CREATE TABLE IF NOT EXISTS google_health_daily_summaries (
                telegram_user_id TEXT NOT NULL, summary_date TEXT NOT NULL,
                summary_json TEXT NOT NULL, updated_at TEXT NOT NULL,
                PRIMARY KEY (telegram_user_id, summary_date))""",
            "CREATE INDEX IF NOT EXISTS idx_google_health_states_expiry "
            "ON google_health_oauth_states (expires_at)",
        ):
            await self._conn.execute(ddl)
        await self._ensure_columns(
            "google_health_connections",
            {
                "generation": "TEXT NOT NULL DEFAULT ''",
                "archive_consent_version": "INTEGER NOT NULL DEFAULT 0",
            },
        )
        await self._ensure_columns(
            "google_health_oauth_states",
            {"archive_consent_version": "INTEGER NOT NULL DEFAULT 0"},
        )
        # Called while health storage owns the shared lock; avoid nested initialize().
        await self.archive._create_tables()
        await self._nutrition._create_tables()
        self._nutrition._schema_ready = True

    @property
    def nutrition(self) -> NutritionStorage:
        """Return durable meal export storage on this same connection."""
        return self._nutrition

    async def close(self) -> None:
        """Reset both health schemas without acquiring the lock twice."""
        async with self._lock:
            self._schema_ready = False
            self._nutrition._schema_ready = False

    async def store_oauth_state(
        self,
        state_hash: str,
        telegram_user_id: str,
        *,
        expires_at: datetime,
        archive_consent_version: int = 0,
    ) -> None:
        """Store a hashed, short-lived, single-use OAuth state value."""
        now = now_utc()
        async with self._lock:
            await self._conn.execute(
                "DELETE FROM google_health_oauth_states WHERE expires_at <= ?",
                (_iso(now),),
            )
            await self._conn.execute(
                """
                INSERT INTO google_health_oauth_states
                    (state_hash, telegram_user_id, expires_at, created_at,
                     archive_consent_version)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    state_hash,
                    telegram_user_id,
                    _iso(expires_at),
                    _iso(now),
                    archive_consent_version,
                ),
            )

    async def consume_oauth_state(
        self, state_hash: str, *, now: datetime | None = None
    ) -> tuple[str, int] | None:
        """Consume the bound identity and the disclosure version shown to it."""
        reference_time = now or now_utc()
        async with self._lock:
            row = await self._fetch_one(
                """
                SELECT telegram_user_id, expires_at, archive_consent_version
                FROM google_health_oauth_states WHERE state_hash = ?
                """,
                (state_hash,),
            )
            if row is None:
                return None
            await self._conn.execute(
                "DELETE FROM google_health_oauth_states WHERE state_hash = ?",
                (state_hash,),
            )
            if _parse_timestamp(row["expires_at"]) <= reference_time.astimezone(UTC):
                return None
            return str(row["telegram_user_id"]), int(row["archive_consent_version"])

    async def upsert_connection(
        self,
        *,
        telegram_user_id: str,
        encrypted_refresh_token: str,
        health_user_id: str,
        legacy_fitbit_user_id: str | None,
        scopes: tuple[str, ...],
        archive_consent_version: int = 0,
    ) -> None:
        """Create or replace a connected account without storing plaintext tokens."""
        connected_at = _iso(now_utc())
        async with self._transaction():
            existing = await self._fetch_one(
                "SELECT health_user_id FROM google_health_connections "
                "WHERE telegram_user_id = ?",
                (telegram_user_id,),
            )
            identity_changed = (
                existing is not None
                and str(existing["health_user_id"]) != health_user_id
            ) or await self._nutrition.has_other_account(
                telegram_user_id, health_user_id
            )
            await self.archive.clear(telegram_user_id, records=identity_changed)
            if identity_changed:
                await self._conn.execute(
                    "DELETE FROM google_health_daily_summaries "
                    "WHERE telegram_user_id = ?",
                    (telegram_user_id,),
                )
                await self._nutrition.cancel(telegram_user_id, cancel_revisions=True)

            await self._conn.execute(
                """
                INSERT INTO google_health_connections (
                    telegram_user_id, encrypted_refresh_token, health_user_id,
                    legacy_fitbit_user_id, scopes_json, status, connected_at,
                    last_synced_at, last_refresh_requested_at,
                    last_sync_error, generation, archive_consent_version
                ) VALUES (?, ?, ?, ?, ?, 'connected', ?, NULL, NULL, NULL, ?, ?)
                ON CONFLICT (telegram_user_id) DO UPDATE SET
                    encrypted_refresh_token = excluded.encrypted_refresh_token,
                    health_user_id = excluded.health_user_id,
                    legacy_fitbit_user_id = excluded.legacy_fitbit_user_id,
                    scopes_json = excluded.scopes_json,
                    status = 'connected',
                    connected_at = excluded.connected_at,
                    generation = excluded.generation,
                    archive_consent_version = excluded.archive_consent_version,
                    last_synced_at = CASE
                        WHEN google_health_connections.health_user_id
                            != excluded.health_user_id
                        THEN NULL
                        ELSE google_health_connections.last_synced_at
                    END,
                    last_refresh_requested_at = CASE
                        WHEN google_health_connections.health_user_id
                            != excluded.health_user_id
                        THEN NULL
                        ELSE google_health_connections.last_refresh_requested_at
                    END,
                    last_sync_error = NULL
                """,
                (
                    telegram_user_id,
                    encrypted_refresh_token,
                    health_user_id,
                    legacy_fitbit_user_id,
                    json.dumps(sorted(scopes)),
                    connected_at,
                    uuid.uuid4().hex,
                    archive_consent_version,
                ),
            )
            if not identity_changed and set(GOOGLE_HEALTH_NUTRITION_SCOPES) <= set(
                scopes
            ):
                await self._nutrition.resume(telegram_user_id, health_user_id)

    async def get_connection(self, telegram_user_id: str) -> HealthConnection | None:
        """Return one connection without decrypting its token."""
        row = await self._fetch_one(
            f"SELECT {_CONNECTION_COLS} FROM google_health_connections "  # noqa: S608
            "WHERE telegram_user_id = ?",
            (telegram_user_id,),
        )
        return _connection_from_row(row) if row is not None else None

    async def list_active_connections(self) -> list[HealthConnection]:
        """Return only connections that still have usable local credentials."""
        rows = await self._fetch_all(
            f"SELECT {_CONNECTION_COLS} FROM google_health_connections "  # noqa: S608
            "WHERE encrypted_refresh_token IS NOT NULL AND status = 'connected'"
        )
        return [_connection_from_row(row) for row in rows]

    async def mark_synced(self, telegram_user_id: str) -> None:
        """Record a successful sync without storing raw provider responses."""
        await self._execute_write(
            "UPDATE google_health_connections "
            "SET last_synced_at = ?, last_sync_error = NULL "
            "WHERE telegram_user_id = ?",
            (_iso(now_utc()), telegram_user_id),
        )

    async def mark_reauthorization_required(
        self,
        telegram_user_id: str,
        error_code: str = "authorization_required",
        *,
        expected: HealthConnection | None = None,
    ) -> bool:
        """Disable scheduled pulls while retaining only safe status metadata."""
        safe_error = (
            safe_error_code(error_code, "authorization_required")
            if len(error_code) <= 80
            else "authorization_required"
        )
        async with self._transaction():
            if expected is not None and not await self._same_link(expected):
                return False
            await self._conn.execute(
                """
                UPDATE google_health_connections
                SET encrypted_refresh_token = NULL,
                    status = 'reauthorization_required',
                    last_sync_error = ?
                WHERE telegram_user_id = ?
                """,
                (safe_error, telegram_user_id),
            )
            await self._conn.execute(
                """
                UPDATE nutrition_exports
                SET status = 'authorization_required', error_code = ?
                WHERE telegram_user_id = ? AND status = 'pending'
                """,
                (safe_error, telegram_user_id),
            )

        return True

    async def _same_link(self, prior: HealthConnection) -> bool:
        current = await self.get_connection(prior.telegram_user_id)
        return (
            current is not None
            and current.status == "connected"
            and current.generation == prior.generation
            and current.health_user_id == prior.health_user_id
            and current.last_synced_at == prior.last_synced_at
            and current.archive_consent_version == prior.archive_consent_version
            and current.scopes == prior.scopes
        )

    async def claim_manual_refresh(
        self,
        telegram_user_id: str,
        *,
        cooldown_seconds: int,
        now: datetime | None = None,
    ) -> tuple[bool, datetime | None]:
        """Claim the manual refresh slot for a user under the shared write lock."""
        reference_time = now or now_utc()
        async with self._lock:
            row = await self._fetch_one(
                """
                SELECT encrypted_refresh_token, status, last_refresh_requested_at
                FROM google_health_connections WHERE telegram_user_id = ?
                """,
                (telegram_user_id,),
            )
            if (
                row is None
                or row["encrypted_refresh_token"] is None
                or row["status"] != "connected"
            ):
                return False, None
            last_requested = row["last_refresh_requested_at"]
            if isinstance(last_requested, str):
                next_allowed = _parse_timestamp(last_requested) + timedelta(
                    seconds=cooldown_seconds
                )
                if next_allowed > reference_time.astimezone(UTC):
                    return False, next_allowed
            await self._conn.execute(
                "UPDATE google_health_connections "
                "SET last_refresh_requested_at = ? WHERE telegram_user_id = ?",
                (_iso(reference_time), telegram_user_id),
            )
            return True, None

    async def upsert_daily_summaries(
        self,
        telegram_user_id: str,
        summaries: list[Mapping[str, Any]],
    ) -> None:
        """Upsert normalized days by Telegram identity and civil date."""
        rows = _summary_rows(telegram_user_id, summaries)
        if not rows:
            return
        async with self._lock:
            await self._conn.executemany(
                """
                INSERT INTO google_health_daily_summaries
                    (telegram_user_id, summary_date, summary_json, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT (telegram_user_id, summary_date) DO UPDATE SET
                    summary_json = excluded.summary_json,
                    updated_at = excluded.updated_at
                """,
                rows,
            )

    async def replace_daily_summaries(
        self,
        telegram_user_id: str,
        summaries: list[Mapping[str, Any]],
        *,
        start_date: str,
        end_date: str,
        sync: tuple[HealthConnection, dict[str, list[dict[str, Any]]]] | None = None,
    ) -> bool:
        """Publish a refresh atomically, without advancing historical imports."""
        rows = _summary_rows(telegram_user_id, summaries)
        async with self._transaction():
            if sync is not None:
                prior, points = sync
                if (
                    prior.telegram_user_id != telegram_user_id
                    or not await self._same_link(prior)
                ):
                    return False
                stamp = now_utc().isoformat()
                if (
                    prior.archive_consent_version
                    >= GOOGLE_HEALTH_ARCHIVE_CONSENT_VERSION
                ):
                    await self._archive_recent(prior, points, stamp)
                await self._conn.execute(
                    "UPDATE google_health_connections SET last_synced_at = ?, "
                    "last_sync_error = NULL WHERE telegram_user_id = ?",
                    (stamp, telegram_user_id),
                )
            await self._conn.execute(
                """
                DELETE FROM google_health_daily_summaries
                WHERE telegram_user_id = ?
                  AND summary_date >= ? AND summary_date < ?
                """,
                (telegram_user_id, start_date, end_date),
            )
            if rows:
                await self._conn.executemany(
                    """
                    INSERT INTO google_health_daily_summaries
                        (telegram_user_id, summary_date, summary_json, updated_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    rows,
                )

        return True

    async def _archive_recent(
        self,
        link: HealthConnection,
        points: dict[str, list[dict[str, Any]]],
        stamp: str,
    ) -> None:
        for spec in HEALTH_STREAMS:
            if (
                spec.method != "list"
                or not points.get(spec.key)
                or SCOPE_PREFIX + spec.scope not in link.scopes
            ):
                continue
            records = [
                {"representation": f"{spec.version}:{spec.method}", "data": item}
                for item in points[spec.key]
            ]
            await self.archive.store_observations(
                link.telegram_user_id, link.health_user_id, spec.key, records, stamp
            )
            # Bump only the projection revision. Import cursors, bounds and
            # coverage belong to the independent backfill worker.
            await self._conn.execute(
                "UPDATE google_health_imports SET updated_at = ? "
                "WHERE owner = ? AND generation = ? AND stream = ?",
                (stamp, link.telegram_user_id, link.generation, spec.key),
            )

    async def get_daily_summaries(
        self,
        telegram_user_id: str,
        *,
        start_date: str,
        end_date: str,
    ) -> list[dict[str, Any]]:
        """Read only normalized records in a closed-open date range."""
        rows = await self._fetch_all(
            """
            SELECT summary_json FROM google_health_daily_summaries
            WHERE telegram_user_id = ? AND summary_date >= ? AND summary_date < ?
            ORDER BY summary_date ASC
            """,
            (telegram_user_id, start_date, end_date),
        )
        summaries: list[dict[str, Any]] = []
        for row in rows:
            try:
                decoded = json.loads(row["summary_json"])
            except (TypeError, json.JSONDecodeError):
                continue
            if isinstance(decoded, dict):
                summaries.append(decoded)
        return summaries

    async def delete_connection(self, telegram_user_id: str) -> bool:
        """Delete credentials, OAuth state, and normalized health data."""
        async with self._transaction():
            await self._nutrition.cancel(telegram_user_id)
            await self.archive.clear(telegram_user_id)
            deleted = (
                await self._execute_write(
                    "DELETE FROM google_health_connections WHERE telegram_user_id = ?",
                    (telegram_user_id,),
                    use_lock=False,
                )
                > 0
            )
            for table in (
                "google_health_oauth_states",
                "google_health_daily_summaries",
            ):
                await self._conn.execute(
                    f"DELETE FROM {table} WHERE telegram_user_id = ?",  # noqa: S608
                    (telegram_user_id,),
                )
        return deleted


def _summary_rows(
    telegram_user_id: str, summaries: list[Mapping[str, Any]]
) -> list[tuple[str, str, str, str]]:
    now = _iso(now_utc())
    return [
        (telegram_user_id, summary_date, json.dumps(dict(summary)), now)
        for summary in summaries
        if isinstance(summary_date := summary.get("date"), str) and summary_date
    ]


def _opt_str(value: Any) -> str | None:
    return str(value) if value is not None else None


def _connection_from_row(row: Mapping[str, Any]) -> HealthConnection:
    try:
        scopes_value = json.loads(row["scopes_json"])
    except (TypeError, json.JSONDecodeError):
        scopes_value = []
    scopes = (
        tuple(item for item in scopes_value if isinstance(item, str))
        if isinstance(scopes_value, list)
        else ()
    )
    return HealthConnection(
        telegram_user_id=str(row["telegram_user_id"]),
        encrypted_refresh_token=_opt_str(row["encrypted_refresh_token"]),
        health_user_id=str(row["health_user_id"]),
        legacy_fitbit_user_id=_opt_str(row["legacy_fitbit_user_id"]),
        scopes=scopes,
        status=str(row["status"]),
        connected_at=str(row["connected_at"]),
        generation=str(row["generation"]),
        archive_consent_version=int(row["archive_consent_version"]),
        last_synced_at=_opt_str(row["last_synced_at"]),
        last_refresh_requested_at=_opt_str(row["last_refresh_requested_at"]),
        last_sync_error=_opt_str(row["last_sync_error"]),
    )


def _iso(value: datetime) -> str:
    return value.astimezone(UTC).isoformat(timespec="seconds")


def _parse_timestamp(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return (
        parsed.replace(tzinfo=UTC) if parsed.tzinfo is None else parsed.astimezone(UTC)
    )
