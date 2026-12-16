"""Tests for the Google Health nutrition export background worker."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncGenerator
from datetime import UTC, datetime
from typing import Any
from unittest.mock import AsyncMock, create_autospec

import aiosqlite
import httpx
import pytest
from cryptography.fernet import Fernet

from blacki.features.health.client import (
    GoogleHealthApiError,
    GoogleHealthAuthError,
    GoogleHealthClient,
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
    _safe_error_code,
)
from blacki.features.health.storage import SqliteGoogleHealthStorage

USER_ID = "telegram-chat-1"
HEALTH_USER_ID = "health-user-1"
PREFIX = f"users/{HEALTH_USER_ID}/dataTypes/nutrition-log/dataPoints/"
RESOURCE = PREFIX + "98765"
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
    client = create_autospec(GoogleHealthClient, instance=True, spec_set=True)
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


async def _verified_delete(storage: SqliteGoogleHealthStorage, meal_id: int) -> str:
    """Seed a completed create, then queue its withdrawal by immutable local key."""
    await _enqueue(storage, meal_id)
    revision = (await storage.nutrition.revisions(meal_id))[-1]
    await storage.nutrition.revision_state(revision["sequence"], "in_flight")
    name = PREFIX + str(meal_id)
    assert await storage.nutrition.confirm_create(revision["sequence"], name)
    await _enqueue(
        storage,
        meal_id,
        operation="delete",
        target_resource_name=revision["resource_name"],
    )
    return name


async def test_worker_dispatches_create_and_delete_success(
    connected_worker: tuple[
        NutritionExportWorker, AsyncMock, SqliteGoogleHealthStorage
    ],
) -> None:
    worker, client, storage = connected_worker
    await _enqueue(storage, 1)
    await _verified_delete(storage, 5)
    client.create_nutrition_log.return_value = GoogleHealthOperation(
        done=True, name="op/1", response={"name": RESOURCE}
    )
    client.delete_nutrition_log.return_value = GoogleHealthOperation(
        done=True, name="op/2", response={}
    )

    await worker._dispatch_due()

    assert (await storage.nutrition.meal(1) or {})["status"] == "synced"
    assert (await storage.nutrition.revisions(1))[0]["state"] == "synced"
    assert (await storage.nutrition.meal(5) or {})["status"] == "deleted"
    assert (await storage.nutrition.revisions(5))[-1]["state"] == "deleted"
    client.create_nutrition_log.assert_awaited_once()
    client.delete_nutrition_log.assert_awaited_once()


async def test_transport_failure_blocks_create_and_reconciles_only_delete(
    connected_worker: tuple[
        NutritionExportWorker, AsyncMock, SqliteGoogleHealthStorage
    ],
) -> None:
    worker, client, storage = connected_worker
    await _enqueue(storage, 2)
    await _verified_delete(storage, 12)
    client.create_nutrition_log.side_effect = GoogleHealthApiError(
        "blip", transport=True
    )
    client.delete_nutrition_log.side_effect = GoogleHealthApiError(
        "blip", transport=True
    )

    await worker._dispatch_due()

    assert (await storage.nutrition.revisions(2))[0]["state"] == "uncertain"
    assert (await storage.nutrition.revisions(12))[-1]["state"] == "uncertain"

    client.get_data_point.side_effect = GoogleHealthApiError(
        "not found", status_code=404
    )
    await storage.nutrition._conn.execute(
        "UPDATE nutrition_exports SET next_attempt = 0"
    )
    await worker._dispatch_due()

    assert (await storage.nutrition.meal(2) or {})["status"] == "failed"
    client.get_data_point.assert_awaited_once_with("access-token", PREFIX + "12")
    client.create_nutrition_log.assert_awaited_once()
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
            "queued",
            "invalid_grant",
        ),
        (
            "upsert",
            "create_nutrition_log",
            GoogleHealthOperation(done=False, name="op/p", response=None),
            "failed",
            "uncertain",
            "unverified_meal_id",
        ),
        (
            "upsert",
            "create_nutrition_log",
            GoogleHealthOperation(
                done=True, name="op/e", error_code="internal", response=None
            ),
            "failed",
            "uncertain",
            "unverified_meal_id",
        ),
        (
            "delete",
            "delete_nutrition_log",
            GoogleHealthAuthError(
                "revoked", status_code=401, error_code="invalid_grant"
            ),
            "authorization_required",
            "queued",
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
    if operation == "delete":
        await _verified_delete(storage, 30)
    else:
        await _enqueue(storage, 30)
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
    assert (await storage.nutrition.revisions(30))[-1]["state"] == expected_rev_state


@pytest.mark.parametrize(
    (
        "operation",
        "initial_state",
        "get_outcome",
        "expected_status",
        "expected_rev_state",
    ),
    [
        ("upsert", "in_flight", PAYLOAD, "failed", "uncertain"),
        (
            "upsert",
            "uncertain",
            GoogleHealthApiError("not found", status_code=404),
            "failed",
            "uncertain",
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
    if operation == "delete":
        await _verified_delete(storage, 40)
    else:
        await _enqueue(storage, 40)
    await storage.nutrition.revision_state(
        (await storage.nutrition.revisions(40))[-1]["sequence"], initial_state
    )
    if isinstance(get_outcome, Exception):
        client.get_data_point.side_effect = get_outcome
    else:
        client.get_data_point.return_value = get_outcome

    await worker._dispatch_due()

    assert (await storage.nutrition.meal(40) or {})["status"] == expected_status
    assert (await storage.nutrition.revisions(40))[-1]["state"] == expected_rev_state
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
        GoogleHealthOperation(done=True, name="op/13", response={"name": RESOURCE}),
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
    client = create_autospec(GoogleHealthClient, instance=True, spec_set=True)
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
    await _verified_delete(storage, 34)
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
        done=True, name="op/1", response={"name": RESOURCE}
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
    client.create_nutrition_log.return_value = GoogleHealthOperation(
        done=True, response={"name": PREFIX + "31"}
    )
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
    assert _safe_error_code(None) is None
    assert _safe_error_code(ValueError("x")) == "ValueError"


WorkerFixture = tuple[NutritionExportWorker, AsyncMock, SqliteGoogleHealthStorage]


async def test_provider_names_survive_edits_reconnect_and_withdrawal(
    connected_worker: WorkerFixture,
) -> None:
    worker, _, storage = connected_worker
    nutrition = storage.nutrition
    requests: list[tuple[str, dict[str, Any]]] = []
    returned = iter([RESOURCE, PREFIX + "555"])

    def respond(request: httpx.Request) -> httpx.Response:
        if request.url.host == "oauth2.googleapis.com":
            return httpx.Response(
                200, json={"access_token": "token", "expires_in": 3600}
            )
        assert request.method == "POST"
        requests.append((request.url.path, json.loads(request.content)))
        response: dict[str, Any] = {}
        if not request.url.path.endswith(":batchDelete"):
            response = {
                "@type": (
                    "type.googleapis.com/google.devicesandservices.health.v4.DataPoint"
                ),
                "name": next(returned),
                **PAYLOAD,
            }
        return httpx.Response(200, json={"done": True, "response": response})

    http = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    worker.client = GoogleHealthClient(worker.config, http_client=http)
    await _enqueue(storage, 88)
    original = (await nutrition.revisions(88))[0]
    await worker._dispatch_due()
    confirmed = (await nutrition.revisions(88))[0]
    assert confirmed["resource_name"] == original["resource_name"] != RESOURCE
    assert confirmed["provider_name"] == RESOURCE
    await storage.delete_connection(USER_ID)
    await storage.upsert_connection(
        telegram_user_id=USER_ID,
        encrypted_refresh_token=worker.config.cipher.encrypt("refresh"),
        health_user_id=HEALTH_USER_ID,
        legacy_fitbit_user_id=None,
        scopes=GOOGLE_HEALTH_SCOPES,
    )
    changed = {"nutritionLog": {**PAYLOAD["nutritionLog"], "foodDisplayName": "Soup"}}
    assert (
        await nutrition.ensure_backfill_export(
            meal_id=88,
            owner_id=USER_ID,
            telegram_user_id=USER_ID,
            health_user_id=HEALTH_USER_ID,
            payload=changed,
        )
        == "queued"
    )
    await worker._dispatch_due()
    assert (await nutrition.meal(88) or {})["status"] == "pending"
    assert len(requests) == 2
    await worker._dispatch_due()
    target = await nutrition.latest_remote_resource(88, HEALTH_USER_ID)
    assert target != original["resource_name"]
    await _enqueue(storage, 88, operation="delete", target_resource_name=target)
    await worker._dispatch_due()
    await worker.close()
    path = f"/v4/users/{HEALTH_USER_ID}/dataTypes/nutrition-log/dataPoints"
    assert requests == [
        (path, PAYLOAD),
        (path + ":batchDelete", {"names": [RESOURCE]}),
        (path, changed),
        (path + ":batchDelete", {"names": [PREFIX + "555"]}),
    ]
    assert (await nutrition.meal(88) or {})["status"] == "deleted"


@pytest.mark.parametrize(
    "bad_name",
    [
        None,
        42,
        PREFIX,
        PREFIX + "blacki-x",
        PREFIX + "../x",
        PREFIX + "%2fallowed",
        PREFIX + "x?alt=json",
        PREFIX + "x#part",
        PREFIX + "x\\y",
        RESOURCE.replace(HEALTH_USER_ID, "other"),
        RESOURCE.replace("nutrition-log", "steps"),
    ],
)
async def test_uncertain_create_cannot_replay_on_edit_or_manual_retry(
    connected_worker: WorkerFixture,
    bad_name: object,
) -> None:
    worker, client, storage = connected_worker
    await _enqueue(storage, 70)
    client.create_nutrition_log.return_value = GoogleHealthOperation(
        done=True, name="operations/1234", response={"name": bad_name}
    )
    await worker._dispatch_due()
    nutrition = storage.nutrition
    assert await nutrition.counts(USER_ID) == {"unverified_meal_id": 1}
    assert await nutrition.retry_failed(USER_ID, HEALTH_USER_ID) == 0
    target = await nutrition.latest_remote_resource(70, HEALTH_USER_ID)
    await _enqueue(storage, 70, operation="delete", target_resource_name=target)
    await _enqueue(storage, 70)
    await worker._dispatch_due()
    assert await nutrition.counts(USER_ID) == {"unverified_meal_id": 1}
    assert [r["state"] for r in await nutrition.revisions(70)] == [
        "uncertain",
        "queued",
        "queued",
    ]
    client.create_nutrition_log.assert_awaited_once()
    client.get_data_point.assert_not_awaited()
    client.delete_nutrition_log.assert_not_awaited()


async def test_legacy_failed_delete_barrier_and_unsafe_account(
    connected_worker: WorkerFixture,
) -> None:
    worker, client, storage = connected_worker
    nutrition = storage.nutrition
    await _enqueue(storage, 71)
    rev = (await nutrition.revisions(71))[0]
    await nutrition.revision_state(rev["sequence"], "synced")
    await _enqueue(
        storage, 71, operation="delete", target_resource_name=rev["resource_name"]
    )
    await nutrition.revision_state(
        (await nutrition.revisions(71))[-1]["sequence"], "failed"
    )
    await _enqueue(storage, 71)
    await nutrition.result(71, "failed", error="INVALID_ARGUMENT")
    assert await nutrition.counts(USER_ID) == {"unverified_meal_id": 1}
    assert await nutrition.retry_failed(USER_ID, HEALTH_USER_ID) == 0
    await _enqueue(
        storage, 71, operation="delete", target_resource_name=rev["resource_name"]
    )
    await _enqueue(storage, 71)
    await _enqueue(
        storage, 72, operation="delete", target_resource_name=PREFIX + "blacki-legacy"
    )
    await _enqueue(
        storage,
        73,
        operation="delete",
        target_resource_name=RESOURCE.replace(HEALTH_USER_ID, "other"),
    )
    await worker._dispatch_due()
    assert await nutrition.counts(USER_ID) == {"unverified_meal_id": 3}
    assert await nutrition.retry_failed(USER_ID, HEALTH_USER_ID) == 0
    client.create_nutrition_log.assert_not_awaited()
    client.delete_nutrition_log.assert_not_awaited()
    client.get_data_point.assert_not_awaited()


async def test_known_delete_retry_must_finish_before_replacement(
    connected_worker: WorkerFixture,
) -> None:
    worker, client, storage = connected_worker
    target = await _verified_delete(storage, 74)
    await _enqueue(storage, 74)
    client.delete_nutrition_log.side_effect = [
        GoogleHealthApiError(
            "rejected", status_code=400, error_code="INVALID_ARGUMENT"
        ),
        GoogleHealthOperation(done=True, response={}),
    ]
    client.create_nutrition_log.return_value = GoogleHealthOperation(
        done=True, response={"name": RESOURCE}
    )
    await worker._dispatch_due()
    await _enqueue(storage, 74)
    await worker._dispatch_due()
    client.delete_nutrition_log.assert_awaited_once_with("access-token", target)
    assert await storage.nutrition.retry_failed(USER_ID, HEALTH_USER_ID) == 1
    await worker._dispatch_due()
    client.create_nutrition_log.assert_not_awaited()
    await worker._dispatch_due()
    client.create_nutrition_log.assert_awaited_once()
    assert [r["state"] for r in await storage.nutrition.revisions(74)] == [
        "synced",
        "deleted",
        "cancelled",
        "synced",
    ]


@pytest.mark.parametrize("fail_refresh", [False, True])
async def test_account_switch_during_refresh_cannot_dispatch_or_revoke(
    connected_worker: WorkerFixture, fail_refresh: bool
) -> None:
    worker, client, storage = connected_worker
    await _enqueue(storage, 75)
    stale = (await storage.nutrition.due(1))[0]
    await _enqueue(storage, 75)
    await worker._process_meal(stale)
    client.refresh_access_token.assert_not_awaited()

    async def refresh(_: str) -> GoogleTokenResponse:
        await storage.upsert_connection(
            telegram_user_id=USER_ID,
            encrypted_refresh_token=worker.config.cipher.encrypt("new-token"),
            health_user_id="replacement",
            legacy_fitbit_user_id=None,
            scopes=GOOGLE_HEALTH_SCOPES,
        )
        if fail_refresh:
            raise GoogleHealthAuthError("expired", status_code=401)
        return _token()

    client.refresh_access_token.side_effect = refresh
    await worker._dispatch_due()
    client.create_nutrition_log.assert_not_awaited()
    connection = await storage.get_connection(USER_ID)
    assert (
        connection
        and connection.status == "connected"
        and connection.health_user_id == "replacement"
    )
    assert (await storage.nutrition.meal(75) or {})["status"] == "cancelled"


async def test_create_cannot_delete_or_rebind_an_existing_google_id(
    connected_worker: WorkerFixture,
) -> None:
    worker, client, storage = connected_worker
    client.create_nutrition_log.return_value = GoogleHealthOperation(
        done=True, response={"name": RESOURCE}
    )
    await _enqueue(storage, 76)
    await worker._dispatch_due()
    await _enqueue(storage, 77)
    revision = (await storage.nutrition.revisions(77))[0]
    await storage.nutrition.revision_state(revision["sequence"], "in_flight")
    outcome, _ = await worker._execute_revision_op(
        storage.nutrition,
        "token",
        {**revision, "delete_target": RESOURCE},
        HEALTH_USER_ID,
    )
    assert outcome == "failed"
    client.delete_nutrition_log.assert_not_awaited()
    assert client.create_nutrition_log.await_count == 2
    assert (await storage.nutrition.revisions(77))[0]["state"] == "uncertain"
    assert (await storage.nutrition.revisions(76))[0]["provider_name"] == RESOURCE


@pytest.mark.parametrize("withdraw_only", [False, True])
@pytest.mark.parametrize("status", [200, 400, 401, 403, 429, 503])
async def test_edit_during_rejected_create(
    connected_worker: WorkerFixture, status: int, withdraw_only: bool
) -> None:
    worker, _, storage = connected_worker
    nutrition = storage.nutrition
    await _enqueue(storage, 78)
    replacement = {
        "nutritionLog": {**PAYLOAD["nutritionLog"], "foodDisplayName": "Soup"}
    }
    posts: list[dict[str, Any]] = []

    async def respond(request: httpx.Request) -> httpx.Response:
        if request.url.host == "oauth2.googleapis.com":
            return httpx.Response(
                200, json={"access_token": "token", "expires_in": 3600}
            )
        assert request.method == "POST" and request.url.path.endswith("/dataPoints")
        posts.append(json.loads(request.content))
        if len(posts) == 1:
            # The edit runs while the original POST is still in flight.
            key = await nutrition.latest_remote_resource(78, HEALTH_USER_ID)
            assert key
            await _enqueue(storage, 78, operation="delete", target_resource_name=key)
            if not withdraw_only:
                await _enqueue(storage, 78, payload=replacement)
            if status == 200:
                return httpx.Response(200, json={"done": True, "error": {"code": 3}})
            return httpx.Response(status, json={"error": {"code": status}})
        return httpx.Response(200, json={"done": True, "response": {"name": RESOURCE}})

    http = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    worker.client = GoogleHealthClient(worker.config, http_client=http)
    await worker._dispatch_due()
    if status in (401, 403):
        assert (await nutrition.meal(78) or {})["status"] == "authorization_required"
        await storage.upsert_connection(
            telegram_user_id=USER_ID,
            encrypted_refresh_token=worker.config.cipher.encrypt("new"),
            health_user_id=HEALTH_USER_ID,
            legacy_fitbit_user_id=None,
            scopes=GOOGLE_HEALTH_SCOPES,
        )
    await worker._dispatch_due()
    await worker._dispatch_due()
    await worker.close()
    states = [r["state"] for r in await nutrition.revisions(78)]
    if status == 503:
        assert states[:2] == ["uncertain", "queued"]
        assert await nutrition.counts(USER_ID) == {"unverified_meal_id": 1}
        assert posts == [PAYLOAD]
    else:
        assert states[:2] == ["cancelled", "cancelled"]
        assert await nutrition.counts(USER_ID) == {
            "deleted" if withdraw_only else "synced": 1
        }
        assert posts == ([PAYLOAD] if withdraw_only else [PAYLOAD, replacement])


async def test_interrupted_rejection_cannot_leave_a_half_cancelled_pair(
    connected_worker: WorkerFixture,
) -> None:
    worker, client, storage = connected_worker
    nutrition = storage.nutrition
    await _enqueue(storage, 79)
    original = (await nutrition.revisions(79))[0]
    await nutrition.revision_state(original["sequence"], "in_flight")
    await _enqueue(
        storage, 79, operation="delete", target_resource_name=original["resource_name"]
    )
    await _enqueue(storage, 79)
    await storage.conn.execute("""
        CREATE TEMP TRIGGER interrupt_rejection BEFORE UPDATE ON nutrition_revisions
        WHEN OLD.operation = 'upsert' AND NEW.state = 'cancelled'
        BEGIN SELECT RAISE(ABORT, 'interrupted'); END
    """)
    with pytest.raises(aiosqlite.IntegrityError, match="interrupted"):
        await nutrition.reject_revision(original["sequence"], "queued")
    assert [r["state"] for r in await nutrition.revisions(79)] == [
        "in_flight",
        "queued",
        "queued",
    ]
    # After a crash, the live rejection is no longer known. Block replay.
    await worker._dispatch_due()
    assert await nutrition.counts(USER_ID) == {"unverified_meal_id": 1}
    client.create_nutrition_log.assert_not_awaited()
    client.delete_nutrition_log.assert_not_awaited()
