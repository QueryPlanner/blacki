"""Tests for the Google Health nutrition export background worker."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator
from datetime import UTC, datetime
from typing import Any
from unittest.mock import AsyncMock

import aiosqlite
import pytest
from cryptography.fernet import Fernet

from blacki.features.health.client import (
    GoogleHealthApiError,
    GoogleHealthAuthError,
    GoogleHealthOperation,
    GoogleTokenResponse,
)
from blacki.features.health.config import (
    GOOGLE_HEALTH_READ_SCOPES,
    GOOGLE_HEALTH_SCOPES,
    GoogleHealthConfig,
)
from blacki.features.health.nutrition_worker import (
    NutritionExportWorker,
    _desired_revision_state,
    _nutrition_log_matches,
    _safe_error_code,
)
from blacki.features.health.storage import SqliteGoogleHealthStorage

USER_ID = "telegram-chat-1"
HEALTH_USER_ID = "health-user-1"
RESOURCE = f"users/{HEALTH_USER_ID}/dataTypes/nutrition-log/dataPoints/blacki-x"
PAYLOAD = {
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


def _config() -> GoogleHealthConfig:
    return GoogleHealthConfig(
        client_id="client-id",
        client_secret="client-secret",
        redirect_uri="https://example.test/integrations/google-health/callback",
        token_encryption_key=Fernet.generate_key().decode(),
    )


def _token() -> GoogleTokenResponse:
    return GoogleTokenResponse(
        access_token="access-token",
        expires_in=3600,
        refresh_token=None,
        scopes=GOOGLE_HEALTH_SCOPES,
    )


@pytest.fixture
async def storage() -> AsyncGenerator[SqliteGoogleHealthStorage, None]:
    conn = await aiosqlite.connect(":memory:", isolation_level=None)
    conn.row_factory = aiosqlite.Row
    store = SqliteGoogleHealthStorage(conn, asyncio.Lock())
    await store.initialize()
    yield store
    await store.close()
    await conn.close()


@pytest.fixture
async def connected_worker(
    storage: SqliteGoogleHealthStorage,
) -> tuple[NutritionExportWorker, AsyncMock, SqliteGoogleHealthStorage]:
    config = _config()
    await storage.upsert_connection(
        telegram_user_id=USER_ID,
        encrypted_refresh_token=config.cipher.encrypt("refresh-token"),
        health_user_id=HEALTH_USER_ID,
        legacy_fitbit_user_id=None,
        scopes=GOOGLE_HEALTH_SCOPES,
    )
    client = AsyncMock()
    client.refresh_access_token.return_value = _token()
    return NutritionExportWorker(config, storage, client=client), client, storage


async def _enqueue(
    storage: SqliteGoogleHealthStorage,
    meal_id: int,
    *,
    operation: str = "upsert",
    payload: dict[str, Any] | None = PAYLOAD,
    target_resource_name: str | None = None,
) -> None:
    await storage.nutrition.enqueue(
        meal_id=meal_id,
        owner_id=USER_ID,
        telegram_user_id=USER_ID,
        health_user_id=HEALTH_USER_ID,
        payload=payload if operation == "upsert" else None,
        operation=operation,
        target_resource_name=target_resource_name,
    )


async def test_worker_dispatches_create_and_delete_success(
    connected_worker: tuple[
        NutritionExportWorker, AsyncMock, SqliteGoogleHealthStorage
    ],
) -> None:
    worker, client, storage = connected_worker
    await _enqueue(storage, 1)
    await _enqueue(storage, 5, operation="delete", target_resource_name=RESOURCE)
    client.create_nutrition_log.return_value = GoogleHealthOperation(
        done=True, name="op/1", response={}
    )
    client.delete_nutrition_log.return_value = GoogleHealthOperation(
        done=True, name="op/2", response={}
    )

    await worker._dispatch_due()

    assert (await storage.nutrition.meal(1) or {})["status"] == "synced"
    assert (await storage.nutrition.revisions(1))[0]["state"] == "synced"
    assert (await storage.nutrition.meal(5) or {})["status"] == "deleted"
    assert (await storage.nutrition.revisions(5))[0]["state"] == "deleted"
    client.create_nutrition_log.assert_awaited_once()
    client.delete_nutrition_log.assert_awaited_once()


async def test_worker_retries_transient_then_verifies_upsert_and_delete(
    connected_worker: tuple[
        NutritionExportWorker, AsyncMock, SqliteGoogleHealthStorage
    ],
) -> None:
    worker, client, storage = connected_worker
    await _enqueue(storage, 2)
    await _enqueue(storage, 12, operation="delete", target_resource_name=RESOURCE)
    client.create_nutrition_log.side_effect = GoogleHealthApiError(
        "blip", transport=True
    )
    client.delete_nutrition_log.side_effect = GoogleHealthApiError(
        "blip", transport=True
    )

    await worker._dispatch_due()

    assert (await storage.nutrition.revisions(2))[0]["state"] == "uncertain"
    assert (await storage.nutrition.revisions(12))[0]["state"] == "uncertain"

    client.get_data_point.side_effect = [
        PAYLOAD,
        GoogleHealthApiError("not found", status_code=404),
    ]
    await storage.nutrition._conn.execute(
        "UPDATE nutrition_exports SET next_attempt = 0"
    )
    await worker._dispatch_due()

    assert (await storage.nutrition.meal(2) or {})["status"] == "synced"
    assert (await storage.nutrition.meal(12) or {})["status"] == "deleted"


@pytest.mark.parametrize(
    (
        "operation",
        "method",
        "outcome",
        "expected_status",
        "expected_rev_state",
        "error_code",
    ),
    [
        (
            "upsert",
            "create_nutrition_log",
            GoogleHealthApiError("bad", status_code=400, error_code="invalid_argument"),
            "failed",
            "failed",
            "invalid_argument",
        ),
        (
            "upsert",
            "create_nutrition_log",
            GoogleHealthAuthError(
                "revoked", status_code=401, error_code="invalid_grant"
            ),
            "authorization_required",
            "in_flight",
            "invalid_grant",
        ),
        (
            "upsert",
            "create_nutrition_log",
            GoogleHealthOperation(done=False, name="op/p", response=None),
            "pending",
            "uncertain",
            None,
        ),
        (
            "upsert",
            "create_nutrition_log",
            GoogleHealthOperation(
                done=True, name="op/e", error_code="internal", response=None
            ),
            "failed",
            "failed",
            "internal",
        ),
        (
            "delete",
            "delete_nutrition_log",
            GoogleHealthAuthError(
                "revoked", status_code=401, error_code="invalid_grant"
            ),
            "authorization_required",
            "in_flight",
            "invalid_grant",
        ),
        (
            "delete",
            "delete_nutrition_log",
            GoogleHealthApiError("not found", status_code=404),
            "deleted",
            "deleted",
            None,
        ),
        (
            "delete",
            "delete_nutrition_log",
            GoogleHealthApiError("bad", status_code=400, error_code="invalid_argument"),
            "failed",
            "failed",
            "invalid_argument",
        ),
        (
            "delete",
            "delete_nutrition_log",
            GoogleHealthOperation(done=False, name="op/p", response=None),
            "pending",
            "uncertain",
            None,
        ),
        (
            "delete",
            "delete_nutrition_log",
            GoogleHealthOperation(
                done=True, name="op/e", error_code="internal", response=None
            ),
            "failed",
            "failed",
            "internal",
        ),
    ],
)
async def test_worker_dispatch_outcomes(
    connected_worker: tuple[
        NutritionExportWorker, AsyncMock, SqliteGoogleHealthStorage
    ],
    operation: str,
    method: str,
    outcome: Any,
    expected_status: str,
    expected_rev_state: str,
    error_code: str | None,
) -> None:
    worker, client, storage = connected_worker
    await _enqueue(
        storage,
        30,
        operation=operation,
        target_resource_name=RESOURCE if operation == "delete" else None,
    )
    mock_fn = getattr(client, method)
    if isinstance(outcome, Exception):
        mock_fn.side_effect = outcome
    else:
        mock_fn.return_value = outcome

    await worker._dispatch_due()

    row = await storage.nutrition.meal(30)
    assert row is not None
    assert row["status"] == expected_status
    if error_code is not None:
        assert row["error_code"] == error_code
    assert (await storage.nutrition.revisions(30))[0]["state"] == expected_rev_state


@pytest.mark.parametrize(
    (
        "operation",
        "initial_state",
        "get_outcome",
        "expected_status",
        "expected_rev_state",
    ),
    [
        ("upsert", "in_flight", PAYLOAD, "synced", "synced"),
        (
            "upsert",
            "uncertain",
            {"nutritionLog": {"foodDisplayName": "Other", "energy": {"kcal": 1}}},
            "failed",
            "failed",
        ),
        (
            "upsert",
            "uncertain",
            GoogleHealthApiError("not found", status_code=404),
            "pending",
            "queued",
        ),
        (
            "upsert",
            "uncertain",
            GoogleHealthAuthError(
                "revoked", status_code=401, error_code="invalid_grant"
            ),
            "authorization_required",
            "uncertain",
        ),
        (
            "upsert",
            "uncertain",
            GoogleHealthApiError("blip", transport=True),
            "pending",
            "uncertain",
        ),
        (
            "upsert",
            "uncertain",
            GoogleHealthApiError("bad", status_code=400, error_code="invalid_argument"),
            "failed",
            "failed",
        ),
        (
            "delete",
            "uncertain",
            GoogleHealthApiError("not found", status_code=404),
            "deleted",
            "deleted",
        ),
        (
            "delete",
            "in_flight",
            GoogleHealthApiError("not found", status_code=404),
            "deleted",
            "deleted",
        ),
        (
            "delete",
            "uncertain",
            GoogleHealthAuthError(
                "revoked", status_code=401, error_code="invalid_grant"
            ),
            "authorization_required",
            "uncertain",
        ),
        (
            "delete",
            "uncertain",
            GoogleHealthApiError("blip", transport=True),
            "pending",
            "uncertain",
        ),
        (
            "delete",
            "uncertain",
            GoogleHealthApiError("bad", status_code=400, error_code="invalid_argument"),
            "failed",
            "failed",
        ),
        ("delete", "uncertain", {"nutritionLog": {}}, "pending", "queued"),
    ],
)
async def test_worker_reconcile_outcomes(
    connected_worker: tuple[
        NutritionExportWorker, AsyncMock, SqliteGoogleHealthStorage
    ],
    operation: str,
    initial_state: str,
    get_outcome: Any,
    expected_status: str,
    expected_rev_state: str,
) -> None:
    worker, client, storage = connected_worker
    await _enqueue(
        storage,
        40,
        operation=operation,
        target_resource_name=RESOURCE if operation == "delete" else None,
    )
    await storage.nutrition.revision_state(1, initial_state)
    if isinstance(get_outcome, Exception):
        client.get_data_point.side_effect = get_outcome
    else:
        client.get_data_point.return_value = get_outcome

    await worker._dispatch_due()

    assert (await storage.nutrition.meal(40) or {})["status"] == expected_status
    assert (await storage.nutrition.revisions(40))[0]["state"] == expected_rev_state
    client.create_nutrition_log.assert_not_awaited()
    client.delete_nutrition_log.assert_not_awaited()


async def test_worker_requeue_and_failed_revision_guards(
    connected_worker: tuple[
        NutritionExportWorker, AsyncMock, SqliteGoogleHealthStorage
    ],
) -> None:
    worker, client, storage = connected_worker
    # Already-failed desired revision stays untouched if parent is somehow pending
    await _enqueue(storage, 12)
    rev = (await storage.nutrition.revisions(12))[0]
    await storage.nutrition.revision_state(int(rev["sequence"]), "failed")
    await worker._dispatch_due()
    assert (await storage.nutrition.meal(12) or {})["status"] == "pending"
    client.refresh_access_token.assert_not_awaited()

    # Explicitly requeued failure retries with the same resource name
    await _enqueue(storage, 13)
    client.create_nutrition_log.side_effect = [
        GoogleHealthApiError("bad", status_code=400, error_code="bad_request"),
        GoogleHealthOperation(done=True, name="op/13", response={}),
    ]
    await worker._dispatch_due()
    failed_resource = (await storage.nutrition.revisions(13))[0]["resource_name"]
    assert await storage.nutrition.retry_failed(USER_ID, HEALTH_USER_ID) == 1
    await worker._dispatch_due()
    assert (await storage.nutrition.meal(13) or {})["status"] == "synced"
    revs = await storage.nutrition.revisions(13)
    assert len(revs) == 1 and revs[0]["resource_name"] == failed_resource


async def test_worker_connection_and_token_guards(
    storage: SqliteGoogleHealthStorage,
) -> None:
    config = _config()
    client = AsyncMock()
    worker = NutritionExportWorker(config, storage, client=client)

    # Disconnected
    await _enqueue(storage, 10)
    await worker._dispatch_due()
    assert (await storage.nutrition.meal(10) or {})[
        "status"
    ] == "authorization_required"

    # Read-only scopes preserve connection
    await storage.upsert_connection(
        telegram_user_id=USER_ID,
        encrypted_refresh_token=config.cipher.encrypt("refresh-token"),
        health_user_id=HEALTH_USER_ID,
        legacy_fitbit_user_id=None,
        scopes=GOOGLE_HEALTH_READ_SCOPES,
    )
    await _enqueue(storage, 100)
    await worker._dispatch_due()
    row = await storage.nutrition.meal(100)
    assert row is not None and (row["status"], row["error_code"]) == (
        "authorization_required",
        "nutrition_scope_missing",
    )
    conn = await storage.get_connection(USER_ID)
    assert conn is not None and conn.status == "connected"

    # Corrupted refresh token pauses without calling provider
    await storage.upsert_connection(
        telegram_user_id=USER_ID,
        encrypted_refresh_token="not-a-valid-fernet-token",
        health_user_id=HEALTH_USER_ID,
        legacy_fitbit_user_id=None,
        scopes=GOOGLE_HEALTH_SCOPES,
    )
    await _enqueue(storage, 32)
    await worker._dispatch_due()
    assert (await storage.nutrition.meal(32) or {})[
        "status"
    ] == "authorization_required"
    assert (await storage.get_connection(USER_ID) or conn).status == (
        "reauthorization_required"
    )
    client.refresh_access_token.assert_not_awaited()


async def test_worker_token_refresh_errors_and_account_switch(
    connected_worker: tuple[
        NutritionExportWorker, AsyncMock, SqliteGoogleHealthStorage
    ],
) -> None:
    worker, client, storage = connected_worker
    await _enqueue(storage, 11)
    client.refresh_access_token.side_effect = GoogleHealthApiError(
        "unavailable", status_code=503
    )
    await worker._dispatch_due()
    row = await storage.nutrition.meal(11)
    assert row is not None and row["status"] == "pending" and row["next_attempt"] > 0

    await storage.nutrition._conn.execute(
        "UPDATE nutrition_exports SET next_attempt = 0"
    )
    client.refresh_access_token.side_effect = GoogleHealthAuthError(
        "revoked", status_code=401, error_code="invalid_grant"
    )
    await worker._dispatch_due()
    assert (await storage.nutrition.meal(11) or {})[
        "status"
    ] == "authorization_required"

    # Stale due row after account switch retires without harming replacement account
    await storage.upsert_connection(
        telegram_user_id=USER_ID,
        encrypted_refresh_token=worker.config.cipher.encrypt("rt"),
        health_user_id=HEALTH_USER_ID,
        legacy_fitbit_user_id=None,
        scopes=GOOGLE_HEALTH_SCOPES,
    )
    await _enqueue(storage, 14)
    await storage.conn.execute(
        "UPDATE google_health_connections SET health_user_id = 'replacement' "
        "WHERE telegram_user_id = ?",
        (USER_ID,),
    )
    await worker._dispatch_due()
    assert (await storage.nutrition.meal(14) or {})["status"] == "cancelled"
    conn = await storage.get_connection(USER_ID)
    assert conn is not None and conn.status == "connected"


async def test_worker_stale_cancel_partial_edit_and_retry_after(
    connected_worker: tuple[
        NutritionExportWorker, AsyncMock, SqliteGoogleHealthStorage
    ],
) -> None:
    worker, client, storage = connected_worker
    # Never-dispatched create superseded by delete is cancelled
    await _enqueue(storage, 7)
    await _enqueue(storage, 7, operation="delete", target_resource_name=None)
    await worker._dispatch_due()
    assert (await storage.nutrition.meal(7) or {})["status"] == "deleted"
    assert (await storage.nutrition.revisions(7))[0]["state"] == "cancelled"

    # Partial edit: resolving old delete keeps replacement create pending
    await _enqueue(storage, 34)
    old_res = (await storage.nutrition.revisions(34))[0]["resource_name"]
    await storage.nutrition.revision_state(
        int((await storage.nutrition.revisions(34))[0]["sequence"]), "synced"
    )
    await _enqueue(storage, 34, operation="delete", target_resource_name=old_res)
    await _enqueue(storage, 34)
    client.delete_nutrition_log.return_value = GoogleHealthOperation(
        done=True, name="op/del", response={}
    )
    await worker._dispatch_due()
    row_34 = await storage.nutrition.meal(34)
    assert row_34 is not None and (row_34["status"], row_34["next_attempt"]) == (
        "pending",
        0,
    )
    assert [r["state"] for r in await storage.nutrition.revisions(34)] == [
        "synced",
        "deleted",
        "queued",
    ]

    # Retry-After extends backoff
    await _enqueue(storage, 49)
    client.create_nutrition_log.side_effect = GoogleHealthApiError(
        "rate limited", status_code=429, retry_after_seconds=900
    )
    before = datetime.now(UTC).timestamp()
    await worker._dispatch_due()
    assert (await storage.nutrition.meal(49) or {})["next_attempt"] >= before + 900


async def test_worker_lifecycle_wake_and_failure_isolation(
    connected_worker: tuple[
        NutritionExportWorker, AsyncMock, SqliteGoogleHealthStorage
    ],
) -> None:
    worker, client, storage = connected_worker
    # Idempotent start/stop + stop without tracked task
    await worker.start()
    await worker.start()
    assert bool(worker._running)
    await worker.stop()
    await worker.stop()
    assert not bool(worker._running)
    worker._running = True
    worker._task = None
    await worker.stop()
    assert not bool(worker._running)

    # Wake triggers immediate dispatch
    await _enqueue(storage, 20)
    client.create_nutrition_log.return_value = GoogleHealthOperation(
        done=True, name="op/1", response={}
    )
    await worker.start()
    worker.wake()
    for _ in range(50):
        if (await storage.nutrition.meal(20) or {}).get("status") == "synced":
            break
        await asyncio.sleep(0.05)
    await worker.stop()
    await worker.close()
    assert (await storage.nutrition.meal(20) or {})["status"] == "synced"

    # Per-row failure isolation and due-query failure resilience
    await _enqueue(storage, 30)
    await _enqueue(storage, 31)
    orig_revisions = storage.nutrition.revisions

    async def _boom(meal_id: int) -> list[dict[str, Any]]:
        if meal_id == 30:
            raise RuntimeError("unexpected bug")
        return await orig_revisions(meal_id)

    storage.nutrition.revisions = _boom  # type: ignore[method-assign]
    await worker._dispatch_due()
    storage.nutrition.revisions = orig_revisions  # type: ignore[method-assign]
    assert (await storage.nutrition.meal(31) or {})["status"] == "synced"

    worker.storage.nutrition.due = AsyncMock(side_effect=RuntimeError("db locked"))  # type: ignore[method-assign]
    await worker._dispatch_due()


def test_worker_helper_edges() -> None:
    assert _desired_revision_state([], "missing") is None
    assert _nutrition_log_matches({}, {}) is False
    assert _nutrition_log_matches({"nutritionLog": PAYLOAD["nutritionLog"]}, PAYLOAD)
    assert _safe_error_code(None) is None
    assert _safe_error_code(ValueError("x")) == "ValueError"
