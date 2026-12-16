"""Private, account-bound archive of provider observations and ingestion progress.

This is an archive, not a mirror: provider deletions do not erase observations.
No payloads are exposed to the model, sandbox, Telegram, or R2.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import sqlite3
from collections.abc import Mapping
from contextlib import closing
from datetime import date
from pathlib import Path
from time import monotonic
from typing import Any

from blacki.core.storage.base import SqlStorage
from blacki.core.timezone import now_utc

from .config import GOOGLE_HEALTH_ARCHIVE_CONSENT_VERSION
from .step_index import SCHEMA, index_steps

_SCHEMA_DDL = (
    *SCHEMA,
    """CREATE TABLE IF NOT EXISTS google_health_archive (
        owner TEXT NOT NULL, account TEXT NOT NULL, stream TEXT NOT NULL,
        digest TEXT NOT NULL, payload TEXT NOT NULL,
        first_seen TEXT NOT NULL, last_seen TEXT NOT NULL,
        PRIMARY KEY (owner, account, stream, digest))""",
    """CREATE TABLE IF NOT EXISTS google_health_imports (
        owner TEXT NOT NULL, stream TEXT NOT NULL, generation TEXT NOT NULL,
        checkpoint TEXT NOT NULL, updated_at TEXT NOT NULL,
        PRIMARY KEY (owner, stream))""",
    """CREATE TABLE IF NOT EXISTS google_health_import_tokens (
        owner TEXT NOT NULL, stream TEXT NOT NULL, scan TEXT NOT NULL,
        digest TEXT NOT NULL, PRIMARY KEY (owner, stream, scan, digest))""",
    """CREATE TABLE IF NOT EXISTS google_health_archive_bounds (
        owner TEXT NOT NULL, account TEXT NOT NULL, observed_start TEXT NOT NULL,
        PRIMARY KEY (owner, account))""",
)

_COVERAGE_KEYS = frozenset(
    {
        "status",
        "representation",
        "completed",
        "attempted",
        "error",
        "historyStart",
        "coveredStart",
        "rangeStart",
        "rangeEnd",
        "recordsSeen",
        "mediaStatus",
    }
)


def _token_digest(request: str, token: str) -> str:
    return hashlib.sha256(f"{request}:{token}".encode()).hexdigest()


def _observation_count(path: str, owner: str, budget: float = 0.25) -> int | None:
    """An optional statistic must not queue a table scan ahead of reminders."""
    if not path:  # No independent reader for an in-memory database.
        return None
    deadline = monotonic() + budget
    try:
        uri = Path(path).resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True, timeout=budget)) as reader:
            reader.set_progress_handler(lambda: int(monotonic() >= deadline), 1000)
            return int(
                reader.execute(
                    "SELECT count(*) FROM google_health_archive WHERE owner = ?",
                    (owner,),
                ).fetchone()[0]
            )
    except sqlite3.OperationalError:
        # Null means unknown. A busy or large archive is not an empty archive.
        return None


class HealthArchiveStorage(SqlStorage):
    """Persist bounded pages and their checkpoints in the same transaction."""

    async def _create_tables(self) -> None:
        for ddl in _SCHEMA_DDL:
            await self._conn.execute(ddl)

    async def observed_start(self, owner: str) -> str | None:
        rows = await self._fetch_all(
            "SELECT min(observed_start) AS oldest FROM google_health_archive_bounds "
            "WHERE owner = ?",
            (owner,),
        )
        value = rows[0]["oldest"]
        return str(value) if value is not None else None

    async def history_start(
        self, owner: str, account: str, configured: str | None
    ) -> str | None:
        membership = await self.membership_start(owner, account)
        observed = await self.observed_start(owner)
        candidates = [value for value in (membership, observed, configured) if value]
        return min(candidates) if candidates else None

    async def cursor_seen(
        self, owner: str, stream: str, scan: str, token: str, request: str = ""
    ) -> bool:
        row = await self._fetch_one(
            "SELECT 1 FROM google_health_import_tokens "
            "WHERE owner = ? AND stream = ? AND scan = ? AND digest = ?",
            (owner, stream, scan, _token_digest(request, token)),
        )
        return row is not None

    async def clear(self, owner: str, *, records: bool = True) -> None:
        """Clear within the caller's connection lifecycle transaction."""
        tables = ["google_health_imports", "google_health_import_tokens"]
        if records:
            tables.extend(
                [
                    "google_health_step_index",
                    "google_health_step_progress",
                    "google_health_archive_bounds",
                    "google_health_archive",
                ]
            )
        for table in tables:
            await self._conn.execute(
                f"DELETE FROM {table} WHERE owner = ?",  # noqa: S608
                (owner,),
            )

    async def progress(self, owner: str) -> dict[str, dict[str, Any]]:
        rows = await self._fetch_all(
            "SELECT stream, checkpoint FROM google_health_imports WHERE owner = ?",
            (owner,),
        )
        return {str(row["stream"]): json.loads(row["checkpoint"]) for row in rows}

    async def membership_start(self, owner: str, account: str) -> str | None:
        row = await self._fetch_one(
            "SELECT payload FROM google_health_archive WHERE owner = ? AND account = ? "
            "AND stream = 'profile' ORDER BY last_seen DESC LIMIT 1",
            (owner, account),
        )
        if row is None:
            return None
        value = (
            json.loads(row["payload"]).get("data", {}).get("membershipStartDate", {})
        )
        try:
            return date(value["year"], value["month"], value["day"]).isoformat()
        except (KeyError, TypeError, ValueError):
            return None

    async def store_observations(
        self,
        owner: str,
        account: str,
        stream: str,
        records: list[dict[str, Any]],
        timestamp: str,
    ) -> None:
        """Insert observations inside the caller's account-checked transaction."""
        if records:
            rows = await asyncio.to_thread(
                _observation_rows, owner, account, stream, records, timestamp
            )
            await self._conn.executemany(
                "INSERT INTO google_health_archive VALUES (?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(owner, account, stream, digest) DO UPDATE "
                "SET last_seen = excluded.last_seen",
                rows,
            )

            if stream == "steps":
                await index_steps(
                    self._conn, owner, account, ((r[3], r[4], r[6]) for r in rows)
                )

    async def backfill_steps(
        self, owner: str, account: str, generation: str, *, limit: int = 500
    ) -> bool:
        """Resume by digest, never exposing a partial index as a complete scan."""
        async with self._transaction("BEGIN IMMEDIATE"):
            link = await self._fetch_one(
                """SELECT p.cursor,p.complete FROM google_health_connections c
                   LEFT JOIN google_health_step_progress p
                     ON p.owner=c.telegram_user_id AND p.account=c.health_user_id
                   WHERE c.telegram_user_id=? AND c.health_user_id=?
                     AND c.generation=? AND c.status='connected'
                     AND c.archive_consent_version>=?""",
                (owner, account, generation, GOOGLE_HEALTH_ARCHIVE_CONSENT_VERSION),
            )
            if not link or link["complete"]:
                return True
            cursor = link["cursor"] or ""
            size = max(1, min(limit, 1000))
            rows = await self._fetch_all(
                """SELECT digest,payload,last_seen FROM google_health_archive
                   WHERE owner=? AND account=? AND stream='steps' AND digest>?
                   ORDER BY digest LIMIT ?""",
                (owner, account, cursor, size),
            )
            if rows:
                await index_steps(
                    self._conn,
                    owner,
                    account,
                    ((r["digest"], r["payload"], r["last_seen"]) for r in rows),
                )
                cursor = rows[-1]["digest"]
            complete = len(rows) < size
            await self._conn.execute(
                """INSERT INTO google_health_step_progress VALUES(?,?,?,?)
                   ON CONFLICT(owner,account) DO UPDATE SET
                     cursor=excluded.cursor,complete=excluded.complete""",
                (owner, account, cursor, complete),
            )
            return complete

    async def commit_page(
        self,
        *,
        owner: str,
        account: str,
        generation: str,
        stream: str,
        expected: Mapping[str, Any] | None,
        checkpoint: Mapping[str, Any],
        records: list[dict[str, Any]],
        observed_start: str | None = None,
    ) -> bool:
        """Reject stale work after disconnect, reconsent, or another page commit."""
        timestamp = now_utc().isoformat()
        async with self._transaction():
            connection = await self._fetch_one(
                "SELECT health_user_id, generation, status "
                "FROM google_health_connections WHERE telegram_user_id = ?",
                (owner,),
            )
            previous = await self._fetch_one(
                "SELECT checkpoint FROM google_health_imports "
                "WHERE owner = ? AND stream = ?",
                (owner, stream),
            )
            actual = json.loads(previous["checkpoint"]) if previous else None
            if (
                connection is None
                or connection["health_user_id"] != account
                or connection["generation"] != generation
                or connection["status"] != "connected"
                or actual != expected
            ):
                return False
            if checkpoint.get("scanId"):
                await self._conn.execute(
                    "DELETE FROM google_health_import_tokens "
                    "WHERE owner = ? AND stream = ? AND scan != ?",
                    (owner, stream, checkpoint["scanId"]),
                )
            if checkpoint.get("pageToken"):
                await self._conn.execute(
                    "INSERT OR IGNORE INTO google_health_import_tokens "
                    "VALUES (?, ?, ?, ?)",
                    (
                        owner,
                        stream,
                        checkpoint["scanId"],
                        _token_digest(
                            str(checkpoint.get("requestSignature", "")),
                            str(checkpoint["pageToken"]),
                        ),
                    ),
                )
            if observed_start:
                await self._conn.execute(
                    "INSERT INTO google_health_archive_bounds VALUES (?, ?, ?) "
                    "ON CONFLICT(owner, account) DO UPDATE SET "
                    "observed_start = min(observed_start, excluded.observed_start)",
                    (owner, account, observed_start),
                )
            await self.store_observations(owner, account, stream, records, timestamp)
            await self._conn.execute(
                "INSERT INTO google_health_imports VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT(owner, stream) DO UPDATE "
                "SET generation = excluded.generation, "
                "checkpoint = excluded.checkpoint, updated_at = excluded.updated_at",
                (
                    owner,
                    stream,
                    generation,
                    json.dumps(dict(checkpoint), sort_keys=True),
                    timestamp,
                ),
            )
        return True

    async def database_path(self) -> str:
        """Resolve the host database without exposing its path to the model."""
        rows = await self._fetch_all("PRAGMA database_list")
        return str(rows[0]["file"])

    async def stream_statuses(self, owner: str) -> dict[str, dict[str, Any]]:
        """Read only the small checkpoint and bounds tables for stream queries."""
        from .catalog import HEALTH_STREAMS

        progress = await self.progress(owner)
        statuses = {
            spec.key: {
                k: v
                for k, v in progress.get(spec.key, {"status": "pending"}).items()
                if k in _COVERAGE_KEYS
            }
            for spec in HEALTH_STREAMS
        }
        observed = await self.observed_start(owner)
        for spec in HEALTH_STREAMS:
            state = statuses[spec.key]
            covered = progress.get(spec.key, {}).get(
                "coveredStart", state.get("historyStart")
            )
            if (
                spec.method == "rollUp"
                and state.get("status") == "complete"
                and observed
                and covered
                and observed < covered
            ):
                state["status"] = "extension_pending"
        return statuses

    async def coverage(self, owner: str) -> dict[str, Any]:
        """Return status metadata without health payloads or provider identifiers."""
        from .catalog import UNREADABLE_DATA_TYPES

        statuses = await self.stream_statuses(owner)
        count = await asyncio.to_thread(
            _observation_count, await self.database_path(), owner
        )
        return {
            "observations_stored": count,
            "storage": "private_host_database",
            "semantics": "observation_archive",
            "streams": statuses,
            "unreadable_types": list(UNREADABLE_DATA_TYPES),
            "complete": all(
                v.get("status") == "complete"
                and v.get("mediaStatus") not in {"unavailable", "permission_required"}
                for v in statuses.values()
            ),
        }


def _observation_rows(
    owner: str, account: str, stream: str, records: list[dict[str, Any]], stamp: str
) -> list[tuple[str, ...]]:
    rows: list[tuple[str, ...]] = []
    for record in records:
        payload = json.dumps(
            record, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        digest = hashlib.sha256(payload.encode()).hexdigest()
        rows.append((owner, account, stream, digest, payload, stamp, stamp))
    return rows
