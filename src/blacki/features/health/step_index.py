"""Compact, owner-bound step metadata for bounded archive and Mini App reads."""

from __future__ import annotations

import asyncio
import hashlib
import json
import sqlite3
from collections.abc import Iterable
from typing import Any

import aiosqlite

from .catalog import HEALTH_STREAMS
from .normalize import _date_for_component, _number

_STEPS = next(s for s in HEALTH_STREAMS if s.key == "steps")
SCHEMA = (
    """CREATE TABLE IF NOT EXISTS google_health_step_index (
        owner TEXT NOT NULL, account TEXT NOT NULL, digest TEXT NOT NULL,
        representation TEXT, provider_id, raw_day TEXT, local_day TEXT,
        local_key TEXT NOT NULL, platform TEXT NOT NULL, step_count INTEGER,
        seen TEXT NOT NULL, ordinal INTEGER NOT NULL,
        PRIMARY KEY (owner,account,digest))""",
    """CREATE INDEX IF NOT EXISTS step_raw_dates ON google_health_step_index
        (owner,account,representation,raw_day)""",
    """CREATE INDEX IF NOT EXISTS step_versions ON google_health_step_index
        (owner,account,representation,coalesce(provider_id,digest))""",
    """CREATE INDEX IF NOT EXISTS step_totals ON google_health_step_index
        (owner,account,local_key,seen DESC,ordinal DESC,
         local_day,platform,step_count)""",
    """CREATE TABLE IF NOT EXISTS google_health_step_progress (
        owner TEXT NOT NULL, account TEXT NOT NULL, cursor TEXT NOT NULL,
        complete INTEGER NOT NULL, PRIMARY KEY (owner,account))""",
)


def ready(db: sqlite3.Connection, owner: str, account: str) -> bool:
    """Old databases and partial builds must continue using the archive."""
    if not db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' "
        "AND name='google_health_step_progress'"
    ).fetchone():
        return False
    return (
        db.execute(
            "SELECT 1 FROM google_health_step_progress "
            "WHERE owner=? AND account=? AND complete=1",
            (owner, account),
        ).fetchone()
        is not None
    )


def local_key(inner: dict[str, Any], digest: str) -> str:
    """Corrections from the same source and interval replace earlier local samples."""
    if identity := inner.get("name") or inner.get("dataPointName"):
        return str(identity)
    body = inner.get("steps")
    if isinstance(body, dict) and body.get("interval") and inner.get("dataSource"):
        source = json.dumps([inner["dataSource"], body["interval"]], sort_keys=True)
        return "interval:" + hashlib.sha256(source.encode()).hexdigest()
    return digest


def _metadata(
    owner: str, account: str, rows: Iterable[tuple[str, str, str]]
) -> list[tuple[Any, ...]]:
    # Use exactly the same UTC and local calendars as the two existing readers.
    from .query import _day

    result = []
    for digest, payload, stamp in rows:
        item = json.loads(payload)
        inner = item["data"] if isinstance(item.get("data"), dict) else {}
        body = inner.get("steps")
        body = body if isinstance(body, dict) else {}
        source = inner.get("dataSource")
        platform = source.get("platform") if isinstance(source, dict) else None
        count = _number(body.get("count"))
        result.append(
            (
                owner,
                account,
                digest,
                _day(payload, _STEPS) if isinstance(item.get("data"), dict) else None,
                _date_for_component(body, "steps"),
                local_key(inner, digest),
                str(platform or "?"),
                int(count) if count is not None and 0 <= count < 2**63 else None,
                stamp,
                owner,
                account,
                digest,
            )
        )
    return result


async def index_steps(
    conn: aiosqlite.Connection,
    owner: str,
    account: str,
    rows: Iterable[tuple[str, str, str]],
) -> None:
    """Index immutable payloads in the same transaction as each observation."""
    values = await asyncio.to_thread(_metadata, owner, account, rows)
    # The digest is the durable identity. Ordinal is only a tie breaker when
    # two versions arrived with the same timestamp in a single provider page.
    await conn.executemany(
        """INSERT INTO google_health_step_index
           SELECT ?,?,?,json_extract(payload,'$.representation'),
                  coalesce(nullif(json_extract(payload,'$.data.name'),''),
                           nullif(json_extract(payload,'$.data.dataPointName'),'')),
                  ?,?,?,?,?,?,rowid FROM google_health_archive
           WHERE owner=? AND account=? AND stream='steps' AND digest=?
           ON CONFLICT(owner,account,digest) DO UPDATE SET
               seen=excluded.seen,ordinal=excluded.ordinal""",
        values,
    )
