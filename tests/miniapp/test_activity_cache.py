"""Private, dated Mini App activity projections and the cold Today path."""

from __future__ import annotations

import asyncio
import sqlite3
from collections.abc import AsyncIterator
from contextlib import closing
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pytest

from blacki.container import AppContainer
from blacki.features.health.config import GOOGLE_HEALTH_ARCHIVE_CONSENT_VERSION
from blacki.surfaces.miniapp.service import MiniAppService
from blacki.surfaces.miniapp.sources import (
    ArchiveProjections,
    MiniAppUser,
    _today,
    resolve,
)

from .conftest import archive_row, seed_meal, setup_archive_db


@pytest.fixture
async def live_app(tmp_path: Path) -> AsyncIterator[MiniAppService]:
    """Use the real health store and its transactional checkpoint writer."""
    container = await AppContainer.create(tmp_path / "app.db")
    try:
        await container.initialize_all_storages()
        await container.miniapp_store.initialize()
        yield MiniAppService(container, container.miniapp_store)
    finally:
        await container.close()


async def _link(app: MiniAppService, user: MiniAppUser, account: str) -> None:
    await app.container.google_health_storage.upsert_connection(
        telegram_user_id=user.chat_user_id,
        encrypted_refresh_token="placeholder",
        health_user_id=account,
        legacy_fitbit_user_id=None,
        scopes=(),
        archive_consent_version=GOOGLE_HEALTH_ARCHIVE_CONSENT_VERSION,
    )


async def _ingest(
    app: MiniAppService, user: MiniAppUser, stream: str, data: list[dict[str, Any]]
) -> None:
    storage = app.container.google_health_storage
    owner = user.chat_user_id
    conn = await storage.get_connection(owner)
    assert conn is not None
    prior = (await storage.archive.progress(owner)).get(stream)
    assert await storage.archive.commit_page(
        owner=owner,
        account=conn.health_user_id,
        generation=conn.generation,
        stream=stream,
        expected=prior,
        checkpoint={"recordsSeen": len(data)},
        records=[{"data": record} for record in data],
    )


def _steps(day: date, count: int, name: str = "same") -> dict[str, Any]:
    return {
        "name": name,
        "steps": {
            "count": count,
            "interval": {"startTime": f"{day}T12:00:00Z"},
        },
    }


def _workout(day: date, sport: str = "Running") -> dict[str, Any]:
    return {
        "name": "training-" + str(day),
        "tcx": (
            f'<Activity Sport="{sport}"><Id>{day}T07:00:00Z</Id>'
            "<TotalTimeSeconds>1200</TotalTimeSeconds></Activity>"
        ),
    }


def _sleep(day: date, name: str, hour: int = 0, hours: int = 6) -> dict[str, Any]:
    interval = {
        "startTime": f"{day}T{hour:02d}:00:00Z",
        "endTime": f"{day}T{hour + hours:02d}:00:00Z",
    }
    return {
        "name": name,
        "sleep": {
            "interval": interval,
            "stages": [{"type": "DEEP", **interval}],
        },
    }


async def test_sleep_preview_order_ties_windows_and_corrections(
    live_app: MiniAppService, user: MiniAppUser
) -> None:
    app = live_app
    today = _today()
    oldest = today - timedelta(days=89)
    await _link(app, user, "fitbit")
    await _ingest(
        app,
        user,
        "sleep",
        [
            _sleep(today, "private-record"),
            _sleep(today, "equal-later", hour=1),
            _sleep(oldest, "boundary"),
            _sleep(oldest - timedelta(days=1), "too-old"),
            _sleep(today + timedelta(days=1), "future"),
        ],
    )
    with app._projections._lock:
        async with asyncio.timeout(5):
            preview = await app.load_initial(user, "today")
    assert preview["deferred"]
    assert preview["data"]["days"]["rows"][-1]["asleep"] == 360
    assert len(app._projections._cache) == 1
    assert "private-record" not in repr(app._projections._cache)
    assert "stages" not in repr(app._projections._cache)
    ctx = app._context(user, "health")
    nights = (await resolve(ctx, "health.sleep", {"days": 90}))["rows"]
    assert [n["date"] for n in nights] == [oldest.isoformat(), today.isoformat()]
    assert nights[-1]["bed"] == "00:00"
    assert (await resolve(ctx, "health.sleep", {"days": 7}))["rows"] == nights[-1:]
    await _ingest(app, user, "sleep", [_sleep(today, "private-record", hours=4)])
    updated = await resolve(app._context(user, "health"), "health.sleep", {"days": 7})
    assert updated["rows"][0]["bed"] == "01:00"
    await _link(app, user, "replacement")
    # A single response must never combine two different accounts.
    assert (await resolve(ctx, "health.daily", {"metric": "hrv", "days": 7})) == {
        "status": "unavailable",
        "rows": [],
    }
    assert not ctx._archive


async def test_relink_during_worker_read_discards_snapshot(
    live_app: MiniAppService, user: MiniAppUser
) -> None:
    app = live_app
    await _link(app, user, "fitbit")
    await _ingest(app, user, "sleep", [_sleep(_today(), "night")])
    ctx = app._context(user, "health")
    started = asyncio.Event()
    loop = asyncio.get_running_loop()

    def trace(sql: str) -> None:
        if sql == "PRAGMA database_list":
            loop.call_soon_threadsafe(started.set)

    # Hold the worker until the same provider account has been reauthorized.
    # Its observations survive, but this request's generation is no longer valid.
    await app.container.conn.set_trace_callback(trace)
    with app._projections._sleep_lock:
        task = asyncio.create_task(resolve(ctx, "health.sleep", {"days": 7}))
        async with asyncio.timeout(5):
            await started.wait()
        await _link(app, user, "fitbit")
    assert await task == {"status": "unavailable", "rows": []}
    assert not ctx._archive


async def test_health_history_windows_preview_and_privacy(
    live_app: MiniAppService, user: MiniAppUser
) -> None:
    app = live_app
    await _link(app, user, "fitbit")
    today = _today()
    yesterday = today - timedelta(days=1)
    await seed_meal(app.container.conn, user.chat_user_id, yesterday.isoformat())
    await _ingest(
        app, user, "steps", [_steps(yesterday, 0), _steps(today, 99, "today")]
    )
    await _ingest(app, user, "sleep", [_sleep(yesterday, "private-record")])
    await _ingest(
        app,
        user,
        "daily-resting-heart-rate",
        [
            {
                "dailyRestingHeartRate": {
                    "date": {
                        "year": yesterday.year,
                        "month": yesterday.month,
                        "day": yesterday.day,
                    },
                    "beatsPerMinute": 59,
                }
            }
        ],
    )
    # A direct link to Health must not wait for the cold activity scan.
    with app._projections._lock:
        async with asyncio.timeout(5):
            preview = await app.load_initial(user, "health")
    assert preview["deferred"] is True
    assert set(preview["data"]) == {"days"}
    assert preview["data"]["days"]["rows"][-2]["asleep"] == 360
    assert preview["data"]["days"]["rows"][-2]["steps"] is None
    full = await app.load(user, "health")
    assert full["ir"]["queries"]["days"]["source"] == "health.history"
    rows = full["data"]["days"]["rows"]
    assert [row["date"] for row in rows] == [
        (today - timedelta(days=i)).isoformat() for i in range(59, -1, -1)
    ]
    assert rows[-3]["steps"] is None and rows[-1]["steps"] == 99
    assert rows[-2] == {
        "date": yesterday.isoformat(),
        "asleep": 360,
        "steps": 0,
        "resting_hr": 59,
        "hrv": None,
    }
    assert "private-record" not in repr(full)
    assert "kcal_in" not in repr(full)
    assert await app.load_initial(user, "health") == full
    assert (await app.load(MiniAppUser(777), "health"))["data"]["days"] == {
        "status": "not_connected",
        "rows": [],
    }
    await app.container.google_health_storage.mark_reauthorization_required(
        user.chat_user_id
    )
    assert (await app.load_initial(user, "health"))["data"]["days"] == {
        "status": "reauthorization_required",
        "rows": [],
    }


async def test_today_preview_refresh_and_disconnect(
    live_app: MiniAppService, user: MiniAppUser
) -> None:
    app = live_app
    today = _today()
    assert "deferred" not in await app.load_initial(user, "today")
    assert await app.load_initial(user, "foryou") == await app.load(user, "foryou")
    await _link(app, user, "fitbit")
    await seed_meal(app.container.conn, user.chat_user_id, today.isoformat())
    await _ingest(app, user, "steps", [_steps(today, 100)])
    await _ingest(
        app,
        user,
        "exercise",
        [_workout(today), _workout(today - timedelta(days=90))],
    )
    await _ingest(
        app,
        user,
        "daily-resting-heart-rate",
        [
            {
                "dailyRestingHeartRate": {
                    "date": {
                        "year": today.year,
                        "month": today.month,
                        "day": today.day,
                    },
                    "beatsPerMinute": 60,
                }
            }
        ],
    )
    initial = await app.load_initial(user, "today")
    assert initial["deferred"] is True
    assert set(initial["data"]) == {"days"} and "ir" not in initial
    current = initial["data"]["days"]["rows"][-1]
    assert current["date"] == today.isoformat()
    assert current["steps"] is None
    assert current["kcal_in"] is None
    assert current["resting_hr"] == 60
    assert not app._projections._cache

    first, other = await asyncio.gather(
        app.load(user, "today"), app.load(user, "today")
    )
    assert first == other
    assert first["data"]["days"]["rows"][-1]["steps"] == 100
    assert first["data"]["days"]["rows"][-1]["kcal_in"] == 200
    assert first["data"]["weeks"]["rows"][-1]["minutes"] == 20
    assert (await app.load_initial(user, "today")) == first
    assert len(app._projections._cache) == 2
    assert "tcx" not in repr(app._projections._cache)
    await _ingest(app, user, "steps", [_steps(today, 300)])
    assert (await app.load_initial(user, "today"))["deferred"] is True
    revised = await app.load(user, "today")
    assert revised["data"]["days"]["rows"][-1]["steps"] == 300
    assert await app.load_initial(user, "today") == revised
    await app.container.google_health_storage.mark_reauthorization_required(
        user.chat_user_id
    )
    denied = await app.load_initial(user, "today")
    assert denied["data"]["days"] == {"status": "reauthorization_required", "rows": []}
    await _link(app, user, "replacement")
    assert (await app.load(user, "today"))["data"]["days"]["rows"][-1]["steps"] is None


def test_bounded_projection_identity_day_and_busy_reader(tmp_path: Path) -> None:
    day = date(2026, 5, 10)
    owners = [f"user{i}" for i in range(17)]
    rows = [
        archive_row("steps", _steps(day, n), owner=owner)
        for n, owner in enumerate(owners)
    ]
    rows.append(archive_row("exercise", _workout(day, "Custom"), owner=owners[0]))
    db_path = setup_archive_db(tmp_path / "activity.db", rows)
    with closing(sqlite3.connect(db_path)) as db, db:
        db.executemany(
            "INSERT INTO google_health_imports VALUES (?, ?, 'gen', 'rev')",
            [(owner, "steps") for owner in owners] + [(owners[0], "exercise")],
        )
    cache = ArchiveProjections()
    path = str(db_path)
    args = (path, owners[0], "acc1", "gen", "steps", day)
    first = cache.read(*args)
    assert first == [{"date": day.isoformat(), "value": 0}]
    first[0]["value"] = 75
    assert cache.read(*args, cached_only=True) == [
        {"date": day.isoformat(), "value": 0}
    ]
    with cache._lock:
        assert cache.read(*args, cached_only=True) is None
    for key in [
        (path, owners[0], "acc1", "gen", "steps", day + timedelta(days=1)),
        (path, owners[0], "acc1", "new", "steps", day),
        (path, owners[0], "acc2", "gen", "steps", day),
        (path, owners[1], "acc1", "gen", "steps", day),
    ]:
        assert cache.read(*key, cached_only=True) is None
    custom = cache.read(path, owners[0], "acc1", "gen", "exercise", day)
    assert custom and custom[0]["name"] == "Custom"
    assert "Custom" not in repr(cache._cache)
    for n, owner in enumerate(owners[1:], 1):
        assert cache.read(path, owner, "acc1", "gen", "steps", day) == [
            {"date": day.isoformat(), "value": n}
        ]
    assert cache.read(*args, cached_only=True) is None
    assert len(cache._cache) == 16
    with pytest.raises(sqlite3.OperationalError):
        cache.read(str(tmp_path / "missing"), owners[0], "acc1", "gen", "steps", day)
    assert not cache._lock.locked()


async def test_pin_limit(service: MiniAppService, user: MiniAppUser) -> None:
    for n in range(7):
        script = f'card "Card {n}"\nroot = Page("Test", [Header("Test")])'
        card = (await service.tool_write(user, script, None))["results"][0]["card_id"]
        await service.run_action(user, {"action": "Pin", "card": card})
    assert len(await service._pinned_cards(user)) == 6
