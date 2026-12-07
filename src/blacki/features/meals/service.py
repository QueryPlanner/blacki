"""Atomic local meal mutations and optional Google Health enrollment."""

from __future__ import annotations

import math
from datetime import UTC, datetime, time, timedelta
from functools import partial
from typing import Any

from blacki.container import AppContainer, get_container
from blacki.core.identity import health_user_id_for_telegram_user
from blacki.core.timezone import get_app_timezone
from blacki.features.health.config import GOOGLE_HEALTH_NUTRITION_SCOPES
from blacki.features.health.nutrition_storage import NutritionStorage

from .storage import CalorieEntry

VALID_MEAL_TYPES = frozenset({"breakfast", "lunch", "dinner", "snack"})


def validate_meal(entry: CalorieEntry) -> None:
    """Validate fields shared by create and edit mutations."""
    if not entry.description.strip():
        raise ValueError("description cannot be empty")
    if entry.calories <= 0:
        raise ValueError("estimated_calories must be > 0")
    if entry.meal_type not in {None, *VALID_MEAL_TYPES}:
        raise ValueError("meal_type must be breakfast, lunch, dinner, or snack")
    for value in (entry.protein_g, entry.carbs_g, entry.fat_g):
        if value is not None and (not math.isfinite(value) or value < 0):
            raise ValueError("macros must be finite and nonnegative")


def nutrition_payload(entry: CalorieEntry) -> dict[str, Any]:
    """Map a meal to the verified Google Health NutritionLog wire shape.

    Unknown nutrients and ``serving`` are intentionally omitted because Blacki
    has no source for a truthful ``foodMeasurementUnit``.
    """
    tz = get_app_timezone()
    logged = datetime.fromisoformat(entry.logged_at)
    logged = (
        logged.replace(tzinfo=tz) if logged.tzinfo is None else logged.astimezone(tz)
    )
    meal_date = datetime.strptime(entry.logged_date, "%Y-%m-%d").date()
    start = (
        logged
        if logged.date() == meal_date
        else datetime.combine(meal_date, time(12), tzinfo=tz)
    )
    end = start + timedelta(seconds=1)
    start_offset = start.utcoffset() or timedelta(0)
    end_offset = end.utcoffset() or timedelta(0)
    nutrition: dict[str, Any] = {
        "interval": {
            "startTime": start.astimezone(UTC).isoformat().replace("+00:00", "Z"),
            "endTime": end.astimezone(UTC).isoformat().replace("+00:00", "Z"),
            "startUtcOffset": f"{int(start_offset.total_seconds())}s",
            "endUtcOffset": f"{int(end_offset.total_seconds())}s",
        },
        "foodDisplayName": entry.description,
        "energy": {"kcal": entry.calories},
    }
    if entry.meal_type:
        nutrition["mealType"] = entry.meal_type.upper()
    if entry.protein_g is not None:
        nutrition["nutrients"] = [
            {"nutrient": "PROTEIN", "quantity": {"grams": entry.protein_g}}
        ]
    if entry.carbs_g is not None:
        nutrition["totalCarbohydrate"] = {"grams": entry.carbs_g}
    if entry.fat_g is not None:
        nutrition["totalFat"] = {"grams": entry.fat_g}
    return {"nutritionLog": nutrition}


class MealService:
    """Commit a calorie mutation and its export intent in one transaction."""

    def __init__(self, container: AppContainer) -> None:
        self.container = container
        self._nutrition: NutritionStorage | Any | None = None

    async def _get_nutrition_storage(self) -> NutritionStorage | Any:
        nutrition = getattr(self.container.google_health_storage, "nutrition", None)
        if nutrition is None:
            nutrition = NutritionStorage(self.container.conn, self.container.lock)
            self._nutrition = nutrition
        await nutrition.initialize()
        return nutrition

    async def mutate(
        self,
        user_id: str,
        *,
        private: bool = False,
        entry: CalorieEntry | None = None,
        entry_id: int | None = None,
        updates: dict[str, Any] | None = None,
    ) -> tuple[int, str]:
        """Create, edit, or delete a meal and return its sync status."""
        if entry_id is None and entry is None:
            raise ValueError("A new meal is required")
        if entry_id is not None and entry is not None:
            raise ValueError("entry and entry_id cannot both select a new meal")

        container = self.container
        calorie_storage = container.calorie_storage
        health = container.google_health_storage
        nutrition = await self._get_nutrition_storage()
        await calorie_storage.initialize()
        await health.initialize()

        async with calorie_storage._transaction():
            if entry is not None:
                if entry.user_id != user_id:
                    raise ValueError("Meal owner does not match the current user")
                validate_meal(entry)
                target_id = await calorie_storage.add_entry(entry, use_lock=False)
                created = True
            else:
                target_id = int(entry_id)  # type: ignore[arg-type]
                original = await calorie_storage.get_entry(target_id, user_id)
                if original is None:
                    raise ValueError("Meal not found or you do not have permission")
                created = False
                if updates:
                    entry = CalorieEntry.model_validate(
                        {**original.model_dump(), **updates}
                    )
                    validate_meal(entry)
                    await calorie_storage.update_entry(
                        target_id,
                        user_id,
                        use_lock=False,
                        description=entry.description,
                        calories=entry.calories,
                        protein_g=entry.protein_g,
                        carbs_g=entry.carbs_g,
                        fat_g=entry.fat_g,
                        meal_type=entry.meal_type,
                        logged_at=entry.logged_at,
                        logged_date=entry.logged_date,
                    )
                else:
                    await calorie_storage.delete_entry(
                        target_id, user_id, use_lock=False
                    )

            sync_status = await self._enqueue_export(
                nutrition=nutrition,
                health=health,
                user_id=user_id,
                private=private,
                entry_id=target_id,
                entry=entry,
                created=created,
                updates=updates,
            )

        if sync_status == "pending" and container.nutrition_export_worker:
            container.nutrition_export_worker.wake()
        return target_id, sync_status

    async def _enqueue_export(
        self,
        *,
        nutrition: NutritionStorage | Any,
        health: Any,
        user_id: str,
        private: bool,
        entry_id: int,
        entry: CalorieEntry | None,
        created: bool,
        updates: dict[str, Any] | None,
    ) -> str:
        canonical = health_user_id_for_telegram_user(user_id) if private else None
        connection = (
            await health.get_connection(canonical) if canonical is not None else None
        )
        previous = await nutrition.meal(entry_id)
        previous_cancelled = (
            previous is not None and str(previous["status"]) == "cancelled"
        )

        eligible = _nutrition_authorized(connection)
        existing_account = (
            str(previous["health_user_id"])
            if previous is not None and previous.get("health_user_id")
            else None
        )
        connection_account = (
            connection.health_user_id if connection is not None else existing_account
        )
        account_matches = (
            existing_account is None
            or connection_account is None
            or existing_account == connection_account
        )
        can_use_account = account_matches or (
            previous_cancelled and connection is not None
        )

        should_enqueue = (
            private
            and can_use_account
            and ((created and eligible) or (not created and previous is not None))
        )
        if not should_enqueue:
            if created and connection is not None and not eligible:
                return "authorization_required"
            return "not_enabled"

        health_user_id = (
            connection.health_user_id
            if previous_cancelled and connection is not None
            else existing_account
            or (connection.health_user_id if connection is not None else "")
        )
        if not health_user_id:
            return "authorization_required"

        enqueue = partial(
            nutrition.enqueue,
            meal_id=entry_id,
            owner_id=user_id,
            telegram_user_id=canonical or user_id,
            health_user_id=health_user_id,
        )
        if entry is None:
            target = await nutrition.latest_remote_resource(entry_id, health_user_id)
            await enqueue(payload=None, operation="delete", target_resource_name=target)
        else:
            payload = nutrition_payload(entry)
            if previous is not None and (
                updates is None or "logged_date" not in updates
            ):
                prior_interval = _interval_from_payload(
                    await nutrition.latest_payload(entry_id)
                )
                if prior_interval is not None:
                    payload["nutritionLog"]["interval"] = prior_interval

            if (
                previous is not None
                and str(previous.get("desired_operation")) == "upsert"
            ):
                target = await nutrition.latest_remote_resource(
                    entry_id, health_user_id
                )
                if target is not None:
                    await enqueue(
                        payload=None, operation="delete", target_resource_name=target
                    )
            await enqueue(payload=payload, operation="upsert")

        if eligible:
            return "pending"
        await self.container.conn.execute(
            "UPDATE nutrition_exports SET status = ? WHERE meal_id = ?",
            ("authorization_required", entry_id),
        )
        return "authorization_required"


def _nutrition_authorized(connection: Any | None) -> bool:
    return bool(
        connection is not None
        and connection.status == "connected"
        and set(GOOGLE_HEALTH_NUTRITION_SCOPES) <= set(connection.scopes)
    )


def _interval_from_payload(payload: dict[str, Any] | None) -> dict[str, Any] | None:
    nutrition = payload.get("nutritionLog") if payload is not None else None
    interval = nutrition.get("interval") if isinstance(nutrition, dict) else None
    return dict(interval) if isinstance(interval, dict) else None


def get_meal_service() -> MealService:
    """Return a meal service bound to the process container."""
    return MealService(get_container())
