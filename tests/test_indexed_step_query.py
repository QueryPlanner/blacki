"""Parity between legacy UTC archive reads and the bounded step index."""

from __future__ import annotations

import sqlite3
from collections.abc import AsyncIterator
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest

from blacki.container import AppContainer
from blacki.features.health.archive import _observation_rows
from blacki.features.health.config import (
    GOOGLE_HEALTH_ARCHIVE_CONSENT_VERSION,
    GOOGLE_HEALTH_SCOPES,
)
from blacki.features.health.query import _INDEXED_STEPS, query_archive
from blacki.features.health.step_index import ready

OWNER, ACCOUNT = "telegram-chat-42", "fitbit"
DAY = "2026-11-04"


@pytest.fixture
async def app(tmp_path: Path) -> AsyncIterator[AppContainer]:
    container = await AppContainer.create(tmp_path / "host.db")
    try:
        storage = container.google_health_storage
        await storage.initialize()
        await storage.upsert_connection(
            telegram_user_id=OWNER,
            health_user_id=ACCOUNT,
            encrypted_refresh_token="placeholder",
            legacy_fitbit_user_id=None,
            scopes=GOOGLE_HEALTH_SCOPES,
            archive_consent_version=GOOGLE_HEALTH_ARCHIVE_CONSENT_VERSION,
        )
        yield container
    finally:
        await container.close()


def _sample(
    count: Any, name: str = "", start: str = DAY + "T12:00:00Z", **extra: Any
) -> dict[str, Any]:
    return {
        "representation": "v4:list",
        "data": {
            "name": name,
            "steps": {"interval": {"startTime": start}, "count": count},
            "dataSource": {"platform": "watch"},
            **extra,
        },
    }


async def _legacy(
    app: AppContainer,
    records: list[dict[str, Any]],
    owner: str = OWNER,
    account: str = ACCOUNT,
) -> None:
    # Simulate observations predating the new tables, including last_seen ties.
    await app.conn.executemany(
        "INSERT INTO google_health_archive VALUES(?, ?, ?, ?, ?, ?, ?)",
        _observation_rows(owner, account, "steps", records, "2025-01-01T00:00:00Z"),
    )


async def _query(app: AppContainer, **options: Any) -> dict[str, Any]:
    return await query_archive(
        app.google_health_storage,
        OWNER,
        data_type="steps",
        start_date=DAY,
        end_date=DAY,
        **options,
    )


async def _index(app: AppContainer, limit: int = 500) -> bool:
    storage = app.google_health_storage
    conn = await storage.get_connection(OWNER)
    assert conn is not None
    return await storage.archive.backfill_steps(
        OWNER, ACCOUNT, conn.generation, limit=limit
    )


async def test_indexed_winners_across_dates_representations_and_owners(
    app: AppContainer,
) -> None:
    first = _sample(10, "changed")
    await _legacy(
        app,
        [
            first,
            _sample(11, "changed"),
            _sample(99, "moved"),
            _sample(999, "moved", "2026-11-05T09:00:00Z"),
            _sample(42, "undated"),
            _sample(500, "undated", "invalid"),
            _sample("16", "", "2026-11-05T00:15:00+01:00", dataPointName="alias"),
            _sample("997", "utc-previous", "2026-11-04T00:15:00+01:00"),
            {**_sample(998, "changed"), "representation": "v4:other"},
        ],
    )
    await _legacy(app, [_sample(66, "changed")], owner="telegram-chat-99")
    await _legacy(app, [_sample(77, "changed")], account="other")
    fields = ["steps.count"]
    before = await _query(app, fields=fields)
    assert [r["data"]["steps.count"] for r in before["records"]] == [11, "16"]
    first_page = await _query(app, fields=fields, limit=1)
    assert not await _index(app, limit=1)
    assert await _query(app, fields=fields) == before
    assert await _index(app)
    assert await _query(app, fields=fields) == before
    second = await _query(app, fields=fields, limit=1, cursor=first_page["next_cursor"])
    assert second["records"] == before["records"][1:] and not second["has_more"]
    # Re-observing the oldest digest bumps last_seen without changing its rowid.
    storage = app.google_health_storage
    conn = await storage.get_connection(OWNER)
    assert conn is not None
    assert await storage.archive.commit_page(
        owner=OWNER,
        account=ACCOUNT,
        generation=conn.generation,
        stream="steps",
        expected=None,
        checkpoint={"status": "running"},
        records=[first],
    )
    latest = await _query(app, fields=fields)
    assert latest["records"][0]["data"] == {"steps.count": 10}
    with closing(sqlite3.connect(await storage.archive.database_path())) as db:
        assert ready(db, OWNER, ACCOUNT)
        plan = db.execute(
            "".join(
                ("EXPLAIN QUERY PLAN ", _INDEXED_STEPS, " SELECT rid FROM matched")
            ),
            (OWNER, ACCOUNT, "steps", "v4:list", DAY, "2026-11-05"),
        ).fetchall()
        assert any("SEARCH s " in p[3] and "raw_day" in p[3] for p in plan)
        assert any("SEARCH t " in p[3] and "<expr>" in p[3] for p in plan)


async def test_indexed_aggregates_keep_anonymous_and_numeric_semantics(
    app: AppContainer,
) -> None:
    # The same source and interval may be collapsed in the Mini App, but the
    # raw query preserves anonymous observations and enforces an explicit basis.
    await _legacy(
        app,
        [
            _sample(25),
            _sample("35"),
            _sample(2, "watch"),
            _sample(5, "watch"),
            _sample(False, "boolean"),
            _sample("35.2", "decimal"),
            _sample(-1, "negative"),
        ],
    )
    options = {"operation": "aggregate", "metric": "steps.count"}
    original = await _query(app, aggregation="sum", **options)
    assert original["status"] == "ambiguous_identity"
    assert await _index(app)
    assert await _query(app, aggregation="sum", **options) == original
    assert (await _query(app, operation="aggregate"))["value"] == 6
    for aggregation, expected in [
        ("sum", 64),
        ("count", 4),
        ("avg", 16),
        ("min", -1),
        ("max", 35),
    ]:
        result = await _query(
            app,
            aggregation=aggregation,
            aggregation_basis="observations",
            **options,
        )
        assert result["value"] == expected
        assert result["matched_records"] == 6
        assert result["numeric_inputs"] == 4 and result["anonymous_inputs"] == 2


async def test_provider_name_can_match_an_anonymous_digest(app: AppContainer) -> None:
    anonymous = _sample(6)
    digest = _observation_rows(OWNER, ACCOUNT, "steps", [anonymous], DAY)[0][3]
    await _legacy(app, [anonymous, _sample(7, digest)])
    before = await _query(app)
    assert len(before["records"]) == 1
    assert await _index(app)
    assert await _query(app) == before
