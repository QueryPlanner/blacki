"""Tests for atomic meal mutations and Google Health export enrollment."""

from __future__ import annotations

import json
from collections.abc import AsyncGenerator
from unittest.mock import MagicMock

import aiosqlite
import pytest
from cryptography.fernet import Fernet

from blacki.container import AppContainer, reset_container_for_tests, set_container
from blacki.features.health.config import (
    GOOGLE_HEALTH_NUTRITION_SCOPES,
    GoogleHealthConfig,
)
from blacki.features.meals.service import (
    MealService,
    get_meal_service,
    nutrition_payload,
    validate_meal,
)
from blacki.features.meals.storage import CalorieEntry

USER_ID = "telegram-chat-500"
OTHER_HEALTH_USER_ID = "telegram-chat-999"


def _entry(**overrides: object) -> CalorieEntry:
    return CalorieEntry.model_validate(
        {
            "user_id": USER_ID,
            "description": "Oatmeal",
            "calories": 300,
            "logged_at": "2026-01-05T08:00:00+00:00",
            "logged_date": "2026-01-05",
            **overrides,
        }
    )


@pytest.fixture
async def container() -> AsyncGenerator[AppContainer, None]:
    conn = await aiosqlite.connect(":memory:", isolation_level=None)
    conn.row_factory = aiosqlite.Row
    app_container = AppContainer(conn=conn)
    await app_container.initialize_all_storages()
    yield app_container
    await app_container.close()


async def _connect(
    container: AppContainer,
    *,
    telegram_user_id: str = USER_ID,
    health_user_id: str = USER_ID,
    scopes: tuple[str, ...] = GOOGLE_HEALTH_NUTRITION_SCOPES,
) -> None:
    cfg = GoogleHealthConfig(
        client_id="client-id",
        client_secret="client-secret",
        redirect_uri="https://example.test/integrations/google-health/callback",
        token_encryption_key=Fernet.generate_key().decode(),
    )
    await container.google_health_storage.upsert_connection(
        telegram_user_id=telegram_user_id,
        encrypted_refresh_token=cfg.cipher.encrypt("refresh-token"),
        health_user_id=health_user_id,
        legacy_fitbit_user_id=None,
        scopes=scopes,
    )


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"description": "   "}, "description cannot be empty"),
        ({"calories": 0}, "estimated_calories must be > 0"),
        ({"meal_type": "brunch"}, "meal_type must be"),
        ({"protein_g": -1.0}, "macros must be finite"),
        ({"carbs_g": -1.0}, "macros must be finite"),
        ({"fat_g": -1.0}, "macros must be finite"),
        ({"protein_g": float("nan")}, "macros must be finite"),
        ({"carbs_g": float("nan")}, "macros must be finite"),
        ({"fat_g": float("nan")}, "macros must be finite"),
    ],
)
def test_validate_meal_rejects_invalid(
    overrides: dict[str, object], match: str
) -> None:
    validate_meal(_entry(meal_type=None))
    with pytest.raises(ValueError, match=match):
        validate_meal(_entry(**overrides))


def test_nutrition_payload_mapping(monkeypatch: pytest.MonkeyPatch) -> None:
    full = nutrition_payload(
        _entry(meal_type="breakfast", protein_g=10.0, carbs_g=20.0, fat_g=5.0)
    )["nutritionLog"]
    assert (full["foodDisplayName"], full["energy"], full["mealType"]) == (
        "Oatmeal",
        {"kcal": 300},
        "BREAKFAST",
    )
    assert full["nutrients"] == [{"nutrient": "PROTEIN", "quantity": {"grams": 10.0}}]
    assert full["totalCarbohydrate"] == {"grams": 20.0}
    assert full["totalFat"] == {"grams": 5.0}
    assert full["interval"]["startTime"] == "2026-01-05T08:00:00Z"

    minimal = nutrition_payload(_entry())["nutritionLog"]
    assert not (
        {"mealType", "nutrients", "totalCarbohydrate", "totalFat"} & set(minimal)
    )

    naive = nutrition_payload(_entry(logged_at="2026-01-05T08:00:00"))
    assert naive["nutritionLog"]["interval"]["startTime"].endswith("Z")

    monkeypatch.setenv("AGENT_TIMEZONE", "UTC")
    edited = nutrition_payload(
        _entry(logged_at="2026-01-05T23:50:00+00:00", logged_date="2026-01-08")
    )["nutritionLog"]
    assert edited["interval"]["startTime"] == "2026-01-08T12:00:00Z"
    assert edited["interval"]["endTime"] == "2026-01-08T12:00:01Z"


async def test_mutate_argument_and_scope_guards(container: AppContainer) -> None:
    service = MealService(container)
    for kwargs, match in (
        ({}, "A new meal is required"),
        ({"entry": _entry(), "entry_id": 1}, "cannot both select"),
        ({"entry_id": 999, "updates": {"calories": 100}}, "Meal not found"),
        ({"entry": _entry(user_id="someone-else")}, "owner does not match"),
        ({"entry": _entry(description="")}, "description cannot be empty"),
    ):
        with pytest.raises(ValueError, match=match):
            await service.mutate(USER_ID, **kwargs)

    worker = MagicMock()
    container.nutrition_export_worker = worker
    eid1, st1 = await service.mutate(USER_ID, entry=_entry())
    eid2, st2 = await service.mutate(USER_ID, private=True, entry=_entry())
    assert (st1, st2) == ("not_enabled", "not_enabled")
    assert await container.google_health_storage.nutrition.meal(eid1) is None
    assert await container.google_health_storage.nutrition.meal(eid2) is None
    worker.wake.assert_not_called()

    # Connected without scopes -> authorization_required, not enrolled
    await _connect(container, scopes=())
    eid3, st3 = await service.mutate(USER_ID, private=True, entry=_entry())
    assert st3 == "authorization_required"
    assert await container.google_health_storage.nutrition.meal(eid3) is None

    # Edit of unenrolled meal stays not_enabled even after connecting
    await _connect(container)
    _, st_edit = await service.mutate(
        USER_ID, private=True, entry_id=eid1, updates={"calories": 450}
    )
    assert st_edit == "not_enabled"


async def test_mutate_create_edit_delete_and_interval_preservation(
    container: AppContainer,
) -> None:
    await _connect(container)
    worker = MagicMock()
    container.nutrition_export_worker = worker
    service = MealService(container)
    nutrition = container.google_health_storage.nutrition

    eid, status = await service.mutate(USER_ID, private=True, entry=_entry())
    assert status == "pending"
    worker.wake.assert_called_once()
    rev1 = (await nutrition.revisions(eid))[0]
    orig_interval = json.loads(rev1["payload_json"])["nutritionLog"]["interval"]

    # Edit preserves interval; synced point gets delete + upsert
    await nutrition.revision_state(int(rev1["sequence"]), "synced")
    _, st_edit = await service.mutate(
        USER_ID, private=True, entry_id=eid, updates={"calories": 450}
    )
    assert st_edit == "pending"
    revs = await nutrition.revisions(eid)
    assert [r["operation"] for r in revs] == ["upsert", "delete", "upsert"]
    assert revs[1]["resource_name"] == rev1["resource_name"]
    assert (
        json.loads(revs[2]["payload_json"])["nutritionLog"]["interval"] == orig_interval
    )

    # Edit changing logged_date updates interval
    await service.mutate(
        USER_ID, private=True, entry_id=eid, updates={"logged_date": "2026-01-06"}
    )
    latest_payload = json.loads((await nutrition.revisions(eid))[-1]["payload_json"])
    assert latest_payload["nutritionLog"]["interval"]["startTime"].startswith(
        "2026-01-06"
    )

    # Missing / non-nutritionLog prior payloads still succeed
    for bad_json in (None, json.dumps({"other": True})):
        await container.conn.execute(
            "UPDATE nutrition_revisions SET payload_json = ? WHERE meal_id = ?",
            (bad_json, eid),
        )
        _, st = await service.mutate(
            USER_ID, private=True, entry_id=eid, updates={"calories": 460}
        )
        assert st == "pending"

    # Delete of synced meal targets remote resource; never-dispatched has no target
    eid_del, _ = await service.mutate(USER_ID, private=True, entry=_entry())
    r_del = (await nutrition.revisions(eid_del))[0]
    await nutrition.revision_state(int(r_del["sequence"]), "synced")
    await nutrition.cancel(USER_ID)
    _, st_del = await service.mutate(USER_ID, private=True, entry_id=eid_del)
    assert st_del == "pending"
    assert (await nutrition.revisions(eid_del))[-1]["resource_name"] == r_del[
        "resource_name"
    ]

    eid_nodisp, _ = await service.mutate(USER_ID, private=True, entry=_entry())
    _, st_nodisp = await service.mutate(USER_ID, private=True, entry_id=eid_nodisp)
    assert st_nodisp == "pending"
    assert (await nutrition.meal(eid_nodisp) or {})["desired_revision"] is None

    # Scope lost mid-flight pauses edit
    await _connect(container, scopes=())
    _, st_revoked = await service.mutate(
        USER_ID, private=True, entry_id=eid, updates={"calories": 500}
    )
    assert st_revoked == "authorization_required"
    assert (await nutrition.meal(eid) or {})["status"] == "authorization_required"


async def test_mutate_account_edges_rollback_and_standalone_fallback(
    container: AppContainer,
) -> None:
    await _connect(container, health_user_id="old-health-account")
    service = MealService(container)
    nutrition = container.google_health_storage.nutrition

    # Account replacement uses new account on edit
    eid, _ = await service.mutate(USER_ID, private=True, entry=_entry())
    await _connect(container, health_user_id="new-health-account")
    _, st = await service.mutate(
        USER_ID, private=True, entry_id=eid, updates={"calories": 450}
    )
    assert st == "pending"
    assert str((await nutrition.revisions(eid))[-1]["resource_name"]).startswith(
        "users/new-health-account/"
    )

    # Mismatched active account blocks enqueue
    await container.conn.execute(
        "UPDATE nutrition_exports SET health_user_id = ? WHERE meal_id = ?",
        (OTHER_HEALTH_USER_ID, eid),
    )
    _, st_mis = await service.mutate(
        USER_ID, private=True, entry_id=eid, updates={"calories": 460}
    )
    assert st_mis == "not_enabled"

    # Blank stored health_user_id pauses delete
    eid_blank, _ = await service.mutate(USER_ID, entry=_entry())
    await nutrition.enqueue(
        meal_id=eid_blank,
        owner_id=USER_ID,
        telegram_user_id=USER_ID,
        health_user_id="",
        payload=None,
        operation="delete",
    )
    await container.google_health_storage.delete_connection(USER_ID)
    await container.conn.execute(
        "UPDATE nutrition_exports SET status = 'pending' WHERE meal_id = ?",
        (eid_blank,),
    )
    _, st_blank = await service.mutate(USER_ID, private=True, entry_id=eid_blank)
    assert st_blank == "authorization_required"

    # Transaction rollback on export failure
    await _connect(container)
    orig_enqueue = nutrition.enqueue

    async def _boom(**_: object) -> None:
        raise RuntimeError("simulated export failure")

    nutrition.enqueue = _boom  # type: ignore[method-assign]
    try:
        with pytest.raises(RuntimeError, match="simulated export failure"):
            await service.mutate(
                USER_ID, private=True, entry=_entry(logged_date="2026-01-09")
            )
    finally:
        nutrition.enqueue = orig_enqueue  # type: ignore[method-assign]
    assert (
        await container.calorie_storage.get_daily_summary(USER_ID, "2026-01-09")
    ).entry_count == 0

    # Trailing delete does not hide earlier synced upsert in latest_remote_resource
    eid_lr, _ = await service.mutate(USER_ID, private=True, entry=_entry())
    rev_lr = (await nutrition.revisions(eid_lr))[0]
    await nutrition.revision_state(int(rev_lr["sequence"]), "synced")
    await nutrition.enqueue(
        meal_id=eid_lr,
        owner_id=USER_ID,
        telegram_user_id=USER_ID,
        health_user_id=USER_ID,
        payload=None,
        operation="delete",
        target_resource_name=str(rev_lr["resource_name"]),
    )
    assert await nutrition.latest_remote_resource(eid_lr) == rev_lr["resource_name"]

    # Standalone NutritionStorage fallback + get_meal_service binding
    from blacki.features.health.nutrition_storage import NutritionStorage

    class _NoNutrition:
        async def initialize(self) -> None:
            return None

        async def close(self) -> None:
            return None

    container._google_health_storage = _NoNutrition()  # type: ignore[assignment]
    svc2 = MealService(container)
    eid_fb, st_fb = await svc2.mutate(USER_ID, entry=_entry())
    assert (
        st_fb == "not_enabled"
        and eid_fb > 0
        and isinstance(svc2._nutrition, NutritionStorage)
    )

    set_container(container)
    try:
        assert get_meal_service().container is container
    finally:
        reset_container_for_tests()
