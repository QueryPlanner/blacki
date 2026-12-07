"""Tests for one-time Google Health nutrition backfill coordination."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import aiosqlite
import pytest
from cryptography.fernet import Fernet

from blacki.container import AppContainer
from blacki.features.health.config import (
    GOOGLE_HEALTH_NUTRITION_SCOPES,
    GOOGLE_HEALTH_READ_SCOPES,
    GoogleHealthConfig,
)
from blacki.features.health.nutrition_backfill import NutritionBackfillCoordinator
from blacki.features.health.nutrition_storage import BACKFILL_VERSION
from blacki.features.meals.service import MealService
from blacki.features.meals.storage import CalorieEntry

USER_ID = "telegram-chat-42"
HEALTH_USER_ID = "google-account-42"


@pytest.fixture
async def container() -> AsyncGenerator[AppContainer, None]:
    conn = await aiosqlite.connect(":memory:", isolation_level=None)
    conn.row_factory = aiosqlite.Row
    app_container = AppContainer(conn=conn)
    await app_container.initialize_all_storages()
    yield app_container
    await app_container.close()


def _entry(user_id: str, number: int) -> CalorieEntry:
    return CalorieEntry(
        user_id=user_id,
        description=f"Meal {number}",
        calories=300 + number,
        logged_at="2026-08-27T08:00:00+00:00",
        logged_date="2026-08-27",
    )


async def _connect(
    container: AppContainer,
    *,
    user_id: str = USER_ID,
    health_user_id: str = HEALTH_USER_ID,
    scopes: tuple[str, ...] = GOOGLE_HEALTH_NUTRITION_SCOPES,
) -> None:
    cfg = GoogleHealthConfig(
        client_id="client-id",
        client_secret="client-secret",
        redirect_uri="https://example.test/callback",
        token_encryption_key=Fernet.generate_key().decode(),
    )
    await container.google_health_storage.upsert_connection(
        telegram_user_id=user_id,
        encrypted_refresh_token=cfg.cipher.encrypt("refresh-token"),
        health_user_id=health_user_id,
        legacy_fitbit_user_id=None,
        scopes=scopes,
    )


async def _add_meals(container: AppContainer, user_ids: list[str]) -> list[int]:
    return [
        await container.calorie_storage.add_entry(_entry(uid, i))
        for i, uid in enumerate(user_ids, start=1)
    ]


def _coord(container: AppContainer, wake: Any = None) -> NutritionBackfillCoordinator:
    return NutritionBackfillCoordinator(
        container.google_health_storage, container.calorie_storage, wake=wake
    )


async def _sync_first(container: AppContainer, entry_id: int) -> dict[str, Any]:
    nutrition = container.google_health_storage.nutrition
    rev = (await nutrition.revisions(entry_id))[0]
    await nutrition.revision_state(int(rev["sequence"]), "synced")
    await nutrition.record_remote_result(int(rev["sequence"]))
    return rev


async def test_backfill_queues_valid_private_and_topic_meals_once(
    container: AppContainer,
) -> None:
    ids = await _add_meals(
        container,
        [
            USER_ID,
            "telegram-chat-42-thread-7",
            "telegram-chat-420",
            "telegram-chat-42-thread-not-a-number",
            "telegram-chat-42-thread-8-extra",
            "telegram-chat--100",
        ],
    )
    await _connect(container)
    wake = MagicMock()
    coord = _coord(container, wake=wake)

    result = await coord.run_user(USER_ID)
    assert (result.status, result.queued_count, wake.call_count) == ("completed", 2, 1)
    nutrition = container.google_health_storage.nutrition
    for eid in ids[:2]:
        row = await nutrition.meal(eid)
        assert row is not None and (row["telegram_user_id"], row["status"]) == (
            USER_ID,
            "pending",
        )
        assert len(await nutrition.revisions(eid)) == 1
    for eid in ids[2:]:
        assert await nutrition.meal(eid) is None

    # Idempotent re-run + new meals added after completion are not scanned again
    late_id = (await _add_meals(container, [USER_ID]))[0]
    second = await coord.run_user(USER_ID)
    assert (second.status, second.queued_count) == ("completed", 2)
    assert await nutrition.meal(late_id) is None
    ledger = await nutrition.get_backfill(USER_ID, HEALTH_USER_ID, BACKFILL_VERSION)
    assert (
        ledger is not None and ledger["cursor_meal_id"] == ledger["high_water_meal_id"]
    )


async def test_backfill_scope_eligibility_sweep_and_guards(
    container: AppContainer,
) -> None:
    coord = _coord(container)
    assert (await coord.run_user("telegram-chat--100")).status == "skipped"
    assert (await coord.run_user("not-a-telegram-user")).status == "skipped"
    assert (await coord.run_user(USER_ID)).status == "not_connected"

    entry_id = (await _add_meals(container, [USER_ID]))[0]
    await _connect(container, scopes=GOOGLE_HEALTH_READ_SCOPES)
    assert (await coord.run_user(USER_ID)).status == "not_eligible"
    assert await container.google_health_storage.nutrition.meal(entry_id) is None

    await _connect(container)
    await _connect(
        container,
        user_id="telegram-chat-43",
        health_user_id="google-account-43",
        scopes=GOOGLE_HEALTH_READ_SCOPES,
    )
    results = await coord.run_all_eligible()
    assert [r.telegram_user_id for r in results] == [USER_ID]
    assert results[0].status == "completed"
    assert await container.google_health_storage.nutrition.meal(entry_id) is not None

    # One failing account does not abort run_all_eligible
    coord.run_user = AsyncMock(side_effect=RuntimeError("queue failed"))  # type: ignore[method-assign]
    failed = await coord.run_all_eligible()
    assert len(failed) == 1 and (failed[0].status, failed[0].telegram_user_id) == (
        "failed",
        USER_ID,
    )


async def test_backfill_empty_cursor_lost_lease_cancel_and_concurrency(
    container: AppContainer,
) -> None:
    await _connect(container)
    coord = _coord(container)
    assert (await coord.run_user(USER_ID)).status == "completed"
    nutrition = container.google_health_storage.nutrition
    assert (await nutrition.get_backfill(USER_ID, HEALTH_USER_ID) or {})[
        "high_water_meal_id"
    ] == 0

    # Existing cursor already at high-water
    await nutrition.cancel(USER_ID)
    await _add_meals(container, [USER_ID])
    await nutrition._conn.execute(
        "UPDATE google_health_nutrition_backfills "
        "SET high_water_meal_id = 1, cursor_meal_id = 1, status = 'pending' "
        "WHERE telegram_user_id = ?",
        (USER_ID,),
    )
    assert (await coord.run_user(USER_ID)).status == "completed"
    assert await nutrition.meal(1) is None

    # Lost lease -> failed + lease released
    await nutrition.cancel(USER_ID)
    with patch.object(
        nutrition, "_advance_backfill_unlocked", new=AsyncMock(return_value=False)
    ):
        assert (await coord.run_user(USER_ID)).status == "failed"
    ledger = await nutrition.get_backfill(USER_ID, HEALTH_USER_ID)
    assert ledger is not None and (ledger["status"], ledger["last_error"]) == (
        "pending",
        "backfill_queue_error",
    )

    # CancelledError propagates leaving lease running
    with (
        patch.object(
            container.calorie_storage,
            "health_backfill_batch",
            new=AsyncMock(side_effect=asyncio.CancelledError),
        ),
        pytest.raises(asyncio.CancelledError),
    ):
        await coord.run_user(USER_ID)
    assert (await nutrition.get_backfill(USER_ID, HEALTH_USER_ID) or {})[
        "status"
    ] == "running"

    # Concurrent runs share one ledger without duplicate revisions
    await nutrition.cancel(USER_ID)
    ids = await _add_meals(container, [USER_ID, USER_ID])
    first, second = await asyncio.gather(
        coord.run_user(USER_ID), coord.run_user(USER_ID)
    )
    assert {first.status, second.status} <= {"completed", "running"}
    assert sum([len(await nutrition.revisions(i)) for i in ids]) == 2


async def test_backfill_resumes_after_batch_failure_without_duplicates(
    container: AppContainer,
) -> None:
    ids = await _add_meals(container, [USER_ID] * 55)
    await _connect(container)
    nutrition = container.google_health_storage.nutrition
    coord = _coord(container)
    orig = nutrition.ensure_backfill_export
    calls = 0

    async def _fail_batch2(**kwargs: Any) -> str:
        nonlocal calls
        calls += 1
        if calls == 51:
            raise RuntimeError("simulated queue failure")
        return await orig(**kwargs)

    nutrition.ensure_backfill_export = _fail_batch2  # type: ignore[method-assign]
    assert (await coord.run_user(USER_ID)).status == "failed"
    nutrition.ensure_backfill_export = orig  # type: ignore[method-assign]

    ledger = await nutrition.get_backfill(USER_ID, HEALTH_USER_ID)
    assert ledger is not None and (ledger["status"], ledger["cursor_meal_id"]) == (
        "pending",
        50,
    )
    assert sum([len(await nutrition.revisions(i)) for i in ids[:50]]) == 50
    assert sum([len(await nutrition.revisions(i)) for i in ids[50:]]) == 0

    assert (await coord.run_user(USER_ID)).status == "completed"
    assert sum([len(await nutrition.revisions(i)) for i in ids]) == 55


async def test_backfill_reconnect_history_edits_deletes_and_account_switch(
    container: AppContainer,
) -> None:
    ids = await _add_meals(container, [USER_ID] * 5)
    await _connect(container)
    coord = _coord(container)
    await coord.run_user(USER_ID)
    nutrition = container.google_health_storage.nutrition

    # ids[0]: synced & unchanged -> history preserved + future edit deletes old resource
    rev0 = await _sync_first(container, ids[0])
    # ids[1]: synced & deleted before backfill -> delete uses history resource
    rev1 = await _sync_first(container, ids[1])
    # ids[2]: synced & edited while disconnected -> backfill queues delete + upsert
    rev2 = await _sync_first(container, ids[2])
    # ids[3]: stays queued (unsent) -> restored as pending with same resource
    rev3 = (await nutrition.revisions(ids[3]))[0]
    # ids[4]: stays in_flight -> preserved for worker reconciliation
    rev4 = (await nutrition.revisions(ids[4]))[0]
    await nutrition.revision_state(int(rev4["sequence"]), "in_flight")

    await container.google_health_storage.delete_connection(USER_ID)
    late_id = (await _add_meals(container, [USER_ID]))[0]
    await container.calorie_storage.update_entry(ids[2], USER_ID, calories=999)
    await _connect(container)

    # Delete ids[1] before backfill runs
    service = MealService(container)
    _, del_status = await service.mutate(USER_ID, private=True, entry_id=ids[1])
    assert del_status == "pending"
    assert (await nutrition.revisions(ids[1]))[-1]["resource_name"] == rev1[
        "resource_name"
    ]

    res = await coord.run_user(USER_ID)
    assert (res.status, res.queued_count, res.skipped_count) == ("completed", 2, 3)

    # ids[0] preserved history and supports subsequent edit
    assert (await nutrition.revisions(ids[0]))[0]["state"] == "synced"
    _, edit_status = await service.mutate(
        USER_ID, private=True, entry_id=ids[0], updates={"calories": 999}
    )
    assert edit_status == "pending"
    revs0 = await nutrition.revisions(ids[0])
    assert [r["operation"] for r in revs0[-2:]] == ["delete", "upsert"]
    assert revs0[-2]["resource_name"] == rev0["resource_name"]

    # ids[2] reconciled edit during disconnect
    revs2 = await nutrition.revisions(ids[2])
    assert [r["operation"] for r in revs2] == ["upsert", "delete", "upsert"]
    assert revs2[1]["resource_name"] == rev2["resource_name"]

    # ids[3], ids[4] restored original resources; late_id queued
    assert (await nutrition.revisions(ids[3]))[0]["resource_name"] == rev3[
        "resource_name"
    ]
    assert (await nutrition.revisions(ids[4]))[0]["state"] == "in_flight"
    assert len(await nutrition.revisions(late_id)) == 1

    # Replacement Google account gets a new backfill generation
    await _connect(container, health_user_id="google-account-new")
    res_new = await coord.run_user(USER_ID)
    assert res_new.status == "completed" and res_new.queued_count >= 1
    revs_late = await nutrition.revisions(late_id)
    assert revs_late[0]["state"] == "cancelled"
    assert str(revs_late[1]["resource_name"]).startswith("users/google-account-new/")

    # New meals after completed backfill use normal mutation path and wake worker
    worker = MagicMock()
    container.nutrition_export_worker = worker
    eid, status = await service.mutate(USER_ID, private=True, entry=_entry(USER_ID, 99))
    assert status == "pending" and await nutrition.meal(eid) is not None
    worker.wake.assert_called_once()
