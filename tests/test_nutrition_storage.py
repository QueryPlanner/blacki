"""Tests for NutritionStorage: the durable meal export queue."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncGenerator
from typing import Any
from unittest.mock import AsyncMock, patch

import aiosqlite
import pytest

from blacki.features.health.storage import SqliteGoogleHealthStorage

USER_ID = "telegram-chat-1"
OWNER_ID = "telegram-chat-1"
HEALTH_USER_ID = "health-user-1"
PAYLOAD: dict[str, Any] = {
    "nutritionLog": {
        "interval": {
            "startTime": "2026-01-01T12:00:00Z",
            "endTime": "2026-01-01T12:00:01Z",
            "startUtcOffset": "0s",
            "endUtcOffset": "0s",
        },
        "foodDisplayName": "Oatmeal",
        "energy": {"kcal": 300},
    }
}


def _resource(suffix: str, account: str = HEALTH_USER_ID) -> str:
    return f"users/{account}/dataTypes/nutrition-log/dataPoints/{suffix}"


@pytest.fixture
async def storage() -> AsyncGenerator[SqliteGoogleHealthStorage, None]:
    conn = await aiosqlite.connect(":memory:", isolation_level=None)
    conn.row_factory = aiosqlite.Row
    store = SqliteGoogleHealthStorage(conn, asyncio.Lock())
    await store.initialize()
    yield store
    await store.close()
    await conn.close()


async def _enqueue(
    storage: SqliteGoogleHealthStorage,
    meal_id: int,
    *,
    owner_id: str = OWNER_ID,
    telegram_user_id: str = USER_ID,
    health_user_id: str = HEALTH_USER_ID,
    payload: dict[str, Any] | None = PAYLOAD,
    operation: str = "upsert",
    target_resource_name: str | None = None,
) -> None:
    await storage.nutrition.enqueue(
        meal_id=meal_id,
        owner_id=owner_id,
        telegram_user_id=telegram_user_id,
        health_user_id=health_user_id,
        payload=payload,
        operation=operation,
        target_resource_name=target_resource_name,
    )


async def _insert_revision(
    storage: SqliteGoogleHealthStorage,
    meal_id: int,
    resource_name: str | None,
    operation: str,
    payload_json: str | None,
    state: str = "queued",
) -> None:
    await storage.nutrition._conn.execute(
        """
        INSERT INTO nutrition_revisions
            (meal_id, resource_name, operation, payload_json, state)
        VALUES (?, ?, ?, ?, ?)
        """,
        (meal_id, resource_name, operation, payload_json, state),
    )


async def _insert_history(
    storage: SqliteGoogleHealthStorage,
    meal_id: int,
    resource_name: str,
    payload_json: str,
) -> None:
    await storage.nutrition._conn.execute(
        """
        INSERT INTO nutrition_export_history
            (meal_id, telegram_user_id, health_user_id, resource_name,
             operation, payload_json, state, backfill_version, updated_at)
        VALUES (?, ?, ?, ?, 'upsert', ?, 'synced', 1, 1)
        """,
        (meal_id, USER_ID, HEALTH_USER_ID, resource_name, payload_json),
    )


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"operation": "sync"}, "unsupported nutrition export operation"),
        ({"payload": None, "operation": "upsert"}, "upsert requires a payload"),
    ],
)
async def test_enqueue_rejects_invalid_args(
    storage: SqliteGoogleHealthStorage, kwargs: dict[str, Any], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        await _enqueue(storage, 1, **kwargs)


@pytest.mark.parametrize(
    ("override", "match"),
    [
        ({"owner_id": "a-different-owner"}, "owner cannot change"),
        ({"telegram_user_id": "a-different-chat"}, "identity cannot change"),
        ({"health_user_id": "a-different-health-account"}, "account cannot change"),
    ],
)
async def test_enqueue_rejects_identity_rebind(
    storage: SqliteGoogleHealthStorage, override: dict[str, Any], match: str
) -> None:
    await _enqueue(storage, 2)
    with pytest.raises(ValueError, match=match):
        await _enqueue(storage, 2, **override)


async def test_latest_payload_behavior(storage: SqliteGoogleHealthStorage) -> None:
    assert await storage.nutrition.latest_payload(999) is None

    await _enqueue(storage, 20)
    await _enqueue(
        storage,
        20,
        payload=None,
        operation="delete",
        target_resource_name=_resource("x"),
    )
    assert await storage.nutrition.latest_payload(20) == PAYLOAD

    await _enqueue(storage, 21)
    await _insert_revision(storage, 21, "resource-x", "upsert", "{not valid json")
    assert await storage.nutrition.latest_payload(21) == PAYLOAD

    for name, op, body in (
        ("resource-a", "delete", None),
        ("resource-b", "upsert", "[1, 2, 3]"),
        ("resource-c", "upsert", "not json at all"),
    ):
        await _insert_revision(storage, 22, name, op, body)
    assert await storage.nutrition.latest_payload(22) is None


async def test_result_guards(storage: SqliteGoogleHealthStorage) -> None:
    await _enqueue(storage, 30)
    assert await storage.nutrition.result(30, "synced") is True
    assert (await storage.nutrition.meal(30) or {})["status"] == "synced"

    await _enqueue(storage, 31, payload=None, operation="delete")
    assert (await storage.nutrition.meal(31) or {})["desired_revision"] is None
    assert await storage.nutrition.result(31, "synced", expected_revision=None) is True
    assert (await storage.nutrition.meal(31) or {})["status"] == "synced"

    await _enqueue(storage, 32)
    original_rev = (await storage.nutrition.meal(32) or {})["desired_revision"]
    await _enqueue(storage, 32)
    assert (await storage.nutrition.meal(32) or {})["desired_revision"] != original_rev
    assert (
        await storage.nutrition.result(32, "synced", expected_revision=original_rev)
        is False
    )
    assert (await storage.nutrition.meal(32) or {})["status"] == "pending"


async def test_standalone_state_transaction_rolls_back_on_failure(
    storage: SqliteGoogleHealthStorage,
) -> None:
    orig_execute = storage.nutrition._conn.execute

    def _fail_update(sql: str, *args: Any, **kwargs: Any) -> Any:
        if "UPDATE nutrition_revisions" in sql:
            raise RuntimeError("state write failed")
        return orig_execute(sql, *args, **kwargs)

    with (
        patch.object(storage.nutrition._conn, "execute", side_effect=_fail_update),
        pytest.raises(RuntimeError, match="state write failed"),
    ):
        await storage.nutrition.revision_state(1, "in_flight")

    assert await storage.nutrition.meal(1) is None


async def test_retry_failed_requeues_matching_and_skips_other_rows(
    storage: SqliteGoogleHealthStorage,
) -> None:
    await _enqueue(storage, 33)
    desired = str((await storage.nutrition.meal(33) or {})["desired_revision"])
    rev = (await storage.nutrition.revisions(33))[0]
    await storage.nutrition.revision_state(int(rev["sequence"]), "failed")
    await storage.nutrition.result(
        33,
        "failed",
        error="invalid_argument",
        next_attempt=999,
        expected_revision=desired,
    )

    assert await storage.nutrition.retry_failed(USER_ID, HEALTH_USER_ID) == 1
    row = await storage.nutrition.meal(33)
    assert row is not None
    assert (row["status"], row["attempts"], row["next_attempt"], row["error_code"]) == (
        "pending",
        0,
        0,
        None,
    )
    assert (await storage.nutrition.revisions(33))[0]["state"] == "queued"

    for meal_id, state in ((34, "queued"), (35, "in_flight"), (36, "failed")):
        await _enqueue(storage, meal_id)
        r = (await storage.nutrition.revisions(meal_id))[0]
        await storage.nutrition.revision_state(int(r["sequence"]), state)
        await storage.nutrition.result(
            meal_id, "pending" if meal_id != 36 else "failed"
        )
    await storage.nutrition._conn.execute(
        "UPDATE nutrition_exports "
        "SET status = 'authorization_required' WHERE meal_id = 36"
    )
    assert await storage.nutrition.retry_failed(USER_ID, HEALTH_USER_ID) == 0
    assert (await storage.nutrition.revisions(36))[0]["state"] == "failed"


async def test_counts_and_other_account_detection(
    storage: SqliteGoogleHealthStorage,
) -> None:
    assert await storage.nutrition.counts("no-such-user") == {}
    counts_user = "counts-user"
    for meal_id in (40, 41, 42):
        await _enqueue(
            storage, meal_id, owner_id=counts_user, telegram_user_id=counts_user
        )
    await storage.nutrition._conn.execute(
        "UPDATE nutrition_exports SET status = 'synced' WHERE meal_id = 41"
    )
    await storage.nutrition._conn.execute(
        "UPDATE nutrition_exports SET status = 'cancelled' WHERE meal_id = 42"
    )
    assert await storage.nutrition.counts(counts_user) == {"pending": 1, "synced": 1}

    assert not await storage.nutrition.has_other_account(USER_ID, HEALTH_USER_ID)
    await _enqueue(storage, 43)
    assert not await storage.nutrition.has_other_account(USER_ID, HEALTH_USER_ID)
    assert await storage.nutrition.has_other_account(USER_ID, "other-health")


async def test_latest_remote_resource_and_record_remote_result(
    storage: SqliteGoogleHealthStorage,
) -> None:
    await _enqueue(storage, 50)
    resource_name = (await storage.nutrition.revisions(50))[0]["resource_name"]
    await storage.nutrition.revision_state(1, "synced")
    await _enqueue(
        storage,
        50,
        payload=None,
        operation="delete",
        target_resource_name=resource_name,
    )
    await _insert_revision(storage, 50, None, "upsert", "{}", "synced")

    assert await storage.nutrition.latest_remote_resource(50, "other-account") is None
    assert (
        await storage.nutrition.latest_remote_resource(50, HEALTH_USER_ID)
        == resource_name
    )

    point_51 = _resource("point-51")
    await _insert_history(storage, 51, point_51, "{}")
    assert await storage.nutrition.latest_remote_resource(51) == point_51

    await _enqueue(storage, 52)
    await _insert_revision(storage, 52, None, "upsert", "{}", "synced")
    await _insert_revision(storage, 52, "not-a-resource", "upsert", "{}", "synced")
    for rev in await storage.nutrition.revisions(52):
        await storage.nutrition.record_remote_result(int(rev["sequence"]))
    assert (
        await storage.nutrition._fetch_all(
            "SELECT * FROM nutrition_export_history WHERE meal_id = 52"
        )
        == []
    )


async def test_ensure_backfill_identity_and_restore_paths(
    storage: SqliteGoogleHealthStorage,
) -> None:
    await _enqueue(storage, 60)
    for override, match in (
        ({"owner_id": "other-owner"}, "owner cannot change"),
        ({"telegram_user_id": "other-user"}, "identity cannot change"),
        ({"health_user_id": "other-account"}, "account cannot change"),
    ):
        kwargs: dict[str, Any] = {
            "meal_id": 60,
            "owner_id": OWNER_ID,
            "telegram_user_id": USER_ID,
            "health_user_id": HEALTH_USER_ID,
            "payload": PAYLOAD,
            **override,
        }
        with pytest.raises(ValueError, match=match):
            await storage.nutrition.ensure_backfill_export(**kwargs)
    assert (
        await storage.nutrition.ensure_backfill_export(
            meal_id=60,
            owner_id=OWNER_ID,
            telegram_user_id=USER_ID,
            health_user_id=HEALTH_USER_ID,
            payload=PAYLOAD,
        )
        == "existing"
    )

    # Restore history without existing export row
    point_61 = _resource("point-61")
    await _insert_history(storage, 61, point_61, json.dumps(PAYLOAD))
    assert (
        await storage.nutrition.ensure_backfill_export(
            meal_id=61,
            owner_id=OWNER_ID,
            telegram_user_id=USER_ID,
            health_user_id=HEALTH_USER_ID,
            payload=PAYLOAD,
        )
        == "history"
    )
    row_61 = await storage.nutrition.meal(61)
    assert row_61 is not None
    assert (row_61["status"], row_61["desired_revision"]) == ("synced", point_61)

    # Restore synced revision when history was not recorded yet
    await _enqueue(storage, 62)
    rev_62 = (await storage.nutrition.revisions(62))[0]
    await storage.nutrition.revision_state(int(rev_62["sequence"]), "synced")
    await storage.nutrition.cancel(USER_ID)
    assert (
        await storage.nutrition.ensure_backfill_export(
            meal_id=62,
            owner_id=OWNER_ID,
            telegram_user_id=USER_ID,
            health_user_id=HEALTH_USER_ID,
            payload=PAYLOAD,
        )
        == "history"
    )
    hist_62 = await storage.nutrition._fetch_one(
        "SELECT state FROM nutrition_export_history WHERE meal_id = 62"
    )
    assert hist_62 is not None and hist_62["state"] == "synced"

    # Malformed history payload triggers delete + new upsert
    await _insert_history(storage, 63, _resource("point-63"), "{bad")
    assert (
        await storage.nutrition.ensure_backfill_export(
            meal_id=63,
            owner_id=OWNER_ID,
            telegram_user_id=USER_ID,
            health_user_id=HEALTH_USER_ID,
            payload=PAYLOAD,
        )
        == "queued"
    )
    assert [r["operation"] for r in await storage.nutrition.revisions(63)] == [
        "delete",
        "upsert",
    ]


async def test_retry_failed_skips_missing_revision_and_rolls_back_failures(
    storage: SqliteGoogleHealthStorage,
) -> None:
    await storage.nutrition._conn.execute(
        """
        INSERT INTO nutrition_exports
            (meal_id, owner_id, telegram_user_id, health_user_id,
             desired_revision, desired_operation, status)
        VALUES (70, ?, ?, ?, 'missing-resource', 'upsert', 'failed')
        """,
        (OWNER_ID, USER_ID, HEALTH_USER_ID),
    )
    assert await storage.nutrition.retry_failed(USER_ID, HEALTH_USER_ID) == 0

    with (
        patch.object(
            storage.nutrition,
            "_fetch_all",
            new=AsyncMock(side_effect=RuntimeError("database failure")),
        ),
        pytest.raises(RuntimeError, match="database failure"),
    ):
        await storage.nutrition.retry_failed(USER_ID, HEALTH_USER_ID)


async def test_backfill_ledger_lifecycle_and_errors(
    storage: SqliteGoogleHealthStorage,
) -> None:
    uid, hid = "telegram-chat-7", "health-account-7"
    claimed = await storage.nutrition.claim_backfill(
        uid, hid, 10, now=100, lease_seconds=10
    )
    assert claimed is not None and (
        claimed["status"],
        claimed["high_water_meal_id"],
    ) == (
        "running",
        10,
    )
    assert (
        await storage.nutrition.claim_backfill(uid, hid, 99, now=105, lease_seconds=10)
        is None
    )
    resumed = await storage.nutrition.claim_backfill(
        uid, hid, 99, now=110, lease_seconds=10
    )
    assert resumed is not None and resumed["high_water_meal_id"] == 10

    assert await storage.nutrition.advance_backfill(
        uid, hid, 5, queued_count=2, skipped_count=1, now=200, lease_seconds=10
    )
    assert await storage.nutrition.advance_backfill(
        uid, hid, 10, queued_count=1, skipped_count=0, now=300, lease_seconds=10
    )
    done = await storage.nutrition.get_backfill(uid, hid)
    assert done is not None and (
        done["status"],
        done["queued_count"],
        done["skipped_count"],
    ) == ("completed", 3, 1)
    assert await storage.nutrition.claim_backfill(uid, hid, 10, now=400) is None

    # Cancel recaptures new high-water mark
    await storage.nutrition.cancel(uid)
    reclaimed = await storage.nutrition.claim_backfill(uid, hid, 20)
    assert reclaimed is not None and (
        reclaimed["high_water_meal_id"],
        reclaimed["cursor_meal_id"],
    ) == (20, 0)

    # Unknown row & transaction failures
    assert not await storage.nutrition.advance_backfill(
        "telegram-chat-8", "health-account-8", 1, queued_count=0, skipped_count=0
    )
    with (
        patch.object(
            storage.nutrition,
            "_fetch_one",
            new=AsyncMock(side_effect=RuntimeError("claim failure")),
        ),
        pytest.raises(RuntimeError, match="claim failure"),
    ):
        await storage.nutrition.claim_backfill("telegram-chat-9", "health-account-9", 1)

    u10, h10 = "telegram-chat-10", "health-account-10"
    await storage.nutrition.claim_backfill(u10, h10, 1)
    with (
        patch.object(
            storage.nutrition,
            "_advance_backfill_unlocked",
            new=AsyncMock(side_effect=RuntimeError("advance failure")),
        ),
        pytest.raises(RuntimeError, match="advance failure"),
    ):
        await storage.nutrition.advance_backfill(
            u10, h10, 1, queued_count=0, skipped_count=0
        )
    await storage.nutrition.fail_backfill(u10, h10, "bad\nprovider error", now=500)
    failed = await storage.nutrition.get_backfill(u10, h10)
    assert failed is not None and (failed["status"], failed["last_error"]) == (
        "pending",
        "backfill_error",
    )
