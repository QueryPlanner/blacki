"""The compact step projection must agree with the original archive reader."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import AsyncIterator
from contextlib import closing
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pytest

from blacki.container import AppContainer
from blacki.features.health.config import (
    GOOGLE_HEALTH_ARCHIVE_CONSENT_VERSION,
    GOOGLE_HEALTH_SCOPES,
)
from blacki.features.health.step_index import ready
from blacki.surfaces.miniapp.sources import (
    ArchiveProjections,
    MiniAppUser,
    SourceContext,
    _step_projection,
    _today,
    resolve,
)

_USER = MiniAppUser(401)
_OWNER = _USER.chat_user_id
_ACCOUNT = "tracker"


@pytest.fixture
async def archive(tmp_path: Path) -> AsyncIterator[tuple[AppContainer, str]]:
    app = await AppContainer.create(tmp_path / "archive.db")
    try:
        storage = app.google_health_storage
        await storage.initialize()
        await storage.upsert_connection(
            telegram_user_id=_OWNER,
            health_user_id=_ACCOUNT,
            legacy_fitbit_user_id=None,
            encrypted_refresh_token="unused",
            scopes=GOOGLE_HEALTH_SCOPES,
            archive_consent_version=GOOGLE_HEALTH_ARCHIVE_CONSENT_VERSION,
        )
        conn = await storage.get_connection(_OWNER)
        assert conn
        yield app, conn.generation
    finally:
        await app.close()


def _point(
    day: date, count: int, name: str = "", platform: str = "watch"
) -> dict[str, Any]:
    data: dict[str, Any] = {
        "dataSource": {"platform": platform},
        "steps": {"interval": {"startTime": f"{day}T08:00:00Z"}, "count": count},
    }
    if name:
        data["name"] = name
    return {"representation": "v4:list", "data": data}


async def _legacy(
    app: AppContainer,
    records: list[dict[str, Any]],
) -> None:
    # Simulate observations already stored before this index was introduced.
    stamp = "2024-01-01T00:00:00+00:00"
    for record in records:
        payload = json.dumps(record, sort_keys=True, separators=(",", ":"))
        digest = hashlib.sha256(payload.encode()).hexdigest()
        await app.conn.execute(
            "INSERT INTO google_health_archive "
            "(owner,account,stream,digest,payload,first_seen,last_seen) "
            "VALUES (?,?,'steps',?,?,?,?)",
            (_OWNER, _ACCOUNT, digest, payload, stamp, stamp),
        )


def _no_payload(
    action: int,
    table: str | None,
    column: str | None,
    _db: str | None,
    _trigger: str | None,
) -> int:
    if (
        action == sqlite3.SQLITE_READ
        and table == "google_health_archive"
        and column == "payload"
    ):
        return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK


async def test_indexed_windows_match_fallback_even_for_invalid_or_moved_corrections(
    archive: tuple[AppContainer, str],
) -> None:
    app, generation = archive
    storage = app.google_health_storage.archive
    today = _today()
    start = today - timedelta(days=89)
    yesterday = today - timedelta(days=1)
    offset = _point(yesterday, 10, "night")
    offset["data"]["steps"]["interval"] = {
        "startTime": f"{yesterday}T23:00:00Z",
        "startUtcOffset": "19800s",
    }
    invalid = _point(start + timedelta(days=2), -1)
    invalid["data"]["dataPointName"] = "invalid"
    await _legacy(
        app,
        [
            _point(start, 11, "boundary"),
            _point(start + timedelta(days=1), 42, "moved"),
            _point(start - timedelta(days=1), 44, "moved"),
            _point(start + timedelta(days=2), 77, "invalid"),
            invalid,
            _point(yesterday, 0, "zero"),
            _point(today, 120, "tie"),
            _point(today, 125, "tie"),
            _point(today, 25),
            _point(today, 50),
            _point(today, 170, "other", "phone"),
            offset,
            _point(today + timedelta(days=1), 500, "future"),
        ],
    )
    # Both raw and indexed readers must ignore newer versions in other scopes.
    async with storage._transaction():
        for owner, account in [("other", _ACCOUNT), (_OWNER, "other")]:
            await storage.store_observations(
                owner,
                account,
                "steps",
                [_point(today, 900, "tie")],
                "2024-01-02T00:00:00+00:00",
            )
    expected = [
        {"date": start.isoformat(), "value": 11},
        {"date": yesterday.isoformat(), "value": 0},
        {"date": today.isoformat(), "value": 185},
    ]
    path = await storage.database_path()
    with closing(sqlite3.connect(path)) as db:
        assert not await storage.backfill_steps(_OWNER, _ACCOUNT, generation, limit=1)
        assert not ready(db, _OWNER, _ACCOUNT)
        assert _step_projection(db, _OWNER, _ACCOUNT, start, today) == expected
        assert await storage.backfill_steps(_OWNER, _ACCOUNT, generation, limit=500)
        assert ready(db, _OWNER, _ACCOUNT)
        # Once ready, even cold reads work if SQLite denies raw payload access.
        db.set_authorizer(_no_payload)
        assert _step_projection(db, _OWNER, _ACCOUNT, start, today) == expected
    result = await resolve(
        SourceContext(_USER, app, app.miniapp_store),
        "health.daily",
        {"metric": "steps", "days": 90},
    )
    assert result == {"status": "ok", "rows": expected}


async def test_indexed_cache_refresh_preserves_original_ordinal(
    archive: tuple[AppContainer, str],
) -> None:
    app, generation = archive
    storage = app.google_health_storage.archive
    today = _today()
    old = _point(today, 10, "counter")
    new = _point(today, 20, "counter")
    await _legacy(app, [old, new])
    assert await storage.backfill_steps(_OWNER, _ACCOUNT, generation, limit=500)
    cache = ArchiveProjections()
    args = (await storage.database_path(), _OWNER, _ACCOUNT, generation, "steps", today)
    for page, (records, count) in enumerate([([], 20), ([old], 10), ([new, old], 20)]):
        assert await storage.commit_page(
            owner=_OWNER,
            account=_ACCOUNT,
            generation=generation,
            stream="steps",
            expected={"page": page - 1} if page else None,
            checkpoint={"page": page},
            records=records,
        )
        assert cache.read(*args, cached_only=True) is None
        first = cache.read(*args)
        assert first == [{"date": today.isoformat(), "value": count}]
        assert cache.read(*args, cached_only=True) == first
        with closing(sqlite3.connect(args[0])) as db:
            assert ready(db, _OWNER, _ACCOUNT)
