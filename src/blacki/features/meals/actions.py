import logging
import math
from datetime import date as date_type
from datetime import timedelta
from typing import Any

from google.adk.tools import ToolContext
from pydantic import ValidationError

from blacki.container import get_container
from blacki.core.dates import parse_date
from blacki.core.identity import health_user_id_for_telegram_user
from blacki.core.storage.preferences import get_preferences_storage
from blacki.core.timezone import now_utc
from blacki.features.meals.service import (
    VALID_MEAL_TYPES,
    get_meal_service,
    validate_meal,
)
from blacki.features.meals.storage import CalorieEntry, get_storage

logger = logging.getLogger(__name__)

DEFAULT_CALORIE_GOAL = 2000


def _err(message: str) -> dict[str, Any]:
    return {"status": "error", "message": message}


def _require_user_id(tool_context: ToolContext) -> str | dict[str, Any]:
    return tool_context.user_id or _err("Missing user_id in tool_context")


async def log_meal(
    tool_context: ToolContext,
    description: str,
    estimated_calories: int,
    date: str | None = None,
    meal_type: str | None = None,
    protein_g: float | None = None,
    carbs_g: float | None = None,
    fat_g: float | None = None,
) -> dict[str, Any]:
    """Log a meal and estimate its calories and macros.

    The LLM MUST estimate the calories before calling this tool
    based on the food description.

    Args:
        date: Optional date for the meal (natural language like "yesterday",
              "last Monday", or "2024-01-15"). Defaults to today.
    """
    if estimated_calories <= 0:
        return _err("estimated_calories must be > 0")
    if not description.strip():
        return _err("description cannot be empty")
    if meal_type and meal_type.lower() not in VALID_MEAL_TYPES:
        return _err(f"meal_type must be one of {set(VALID_MEAL_TYPES)}")
    if isinstance(user_id := _require_user_id(tool_context), dict):
        return user_id

    try:
        local_date = parse_date(date)
        entry = CalorieEntry(
            user_id=user_id,
            description=description,
            calories=estimated_calories,
            protein_g=protein_g,
            carbs_g=carbs_g,
            fat_g=fat_g,
            meal_type=meal_type.lower() if meal_type else None,
            logged_at=now_utc().isoformat(timespec="seconds"),
            logged_date=local_date,
        )
        validate_meal(entry)

        service = _try_get_meal_service()
        if service is None:
            entry_id = await get_storage().add_entry(entry)
            google_health_sync = "not_enabled"
        else:
            entry_id, google_health_sync = await service.mutate(
                user_id, private=_is_private_tool_context(tool_context), entry=entry
            )

        storage = get_storage()
        result: dict[str, Any] = {
            "status": "success",
            "entry_id": entry_id,
            "message": _meal_saved_message(
                f"Logged {estimated_calories} kcal for '{description}'.",
                google_health_sync,
            ),
            "google_health_sync": google_health_sync,
        }
        try:
            summary = await storage.get_daily_summary(user_id, local_date)
            result["daily_total"] = summary.total_calories
        except Exception:
            logger.exception("Failed to read meal summary after local commit")
            result["message"] += (
                " The meal was saved, but the daily summary is unavailable."
            )
        try:
            goal = await get_preferences_storage().get(
                user_id, "calorie_goal", DEFAULT_CALORIE_GOAL
            )
            result["calorie_goal"] = goal
            if "daily_total" in result:
                result["remaining"] = goal - result["daily_total"]
        except Exception:
            logger.exception("Failed to read calorie goal after local commit")
        return result
    except ValidationError as e:
        return _err(f"Validation failed: {e}")
    except ValueError as e:
        return _err(str(e))
    except Exception as e:
        logger.exception("Failed to log meal")
        return _err(f"An unexpected error occurred: {e}")


async def get_calorie_summary(
    tool_context: ToolContext,
    date: str | None = None,
    days: int = 1,
) -> dict[str, Any]:
    """Get calorie intake summary for a specific day or date range.

    Use days=1 for a single day detailed view.
    Use days>1 for multi-day aggregates (up to 30 days).
    """
    if isinstance(user_id := _require_user_id(tool_context), dict):
        return user_id

    try:
        target_date = parse_date(date)
    except ValueError as e:
        return _err(str(e))

    storage = get_storage()
    goal = await get_preferences_storage().get(
        user_id, "calorie_goal", DEFAULT_CALORIE_GOAL
    )

    if days <= 1:
        summary = await storage.get_daily_summary(user_id, target_date)
        return {
            "status": "success",
            "calorie_goal": goal,
            "summary": summary.model_dump(),
        }

    start_date = (
        date_type.fromisoformat(target_date) - timedelta(days=min(days, 30) - 1)
    ).isoformat()
    summaries = await storage.get_date_range_summary(user_id, start_date, target_date)
    return {
        "status": "success",
        "calorie_goal": goal,
        "summaries": [s.model_dump() for s in summaries],
    }


async def edit_meal(
    tool_context: ToolContext,
    entry_id: int,
    description: str | None = None,
    estimated_calories: int | None = None,
    date: str | None = None,
    meal_type: str | None = None,
    protein_g: float | None = None,
    carbs_g: float | None = None,
    fat_g: float | None = None,
) -> dict[str, Any]:
    """Edit an existing meal entry.

    Args:
        date: Optional new date for the meal (natural language like
              "yesterday", "last Monday", or "2024-01-15").
    """
    if isinstance(user_id := _require_user_id(tool_context), dict):
        return user_id

    updates: dict[str, Any] = {
        k: v
        for k, v in (
            ("description", description),
            ("calories", estimated_calories),
            ("protein_g", protein_g),
            ("carbs_g", carbs_g),
            ("fat_g", fat_g),
        )
        if v is not None
    }
    if date is not None:
        try:
            updates["logged_date"] = parse_date(date)
        except ValueError as e:
            return _err(str(e))
    if meal_type is not None:
        if meal_type.lower() not in VALID_MEAL_TYPES:
            return _err(f"meal_type must be one of {set(VALID_MEAL_TYPES)}")
        updates["meal_type"] = meal_type.lower()

    if description is not None and not description.strip():
        return _err("description cannot be empty")
    if estimated_calories is not None and estimated_calories <= 0:
        return _err("estimated_calories must be > 0")
    for value in (protein_g, carbs_g, fat_g):
        if value is not None and (
            not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0
        ):
            return _err("macros must be finite and nonnegative")
    if not updates:
        return _err("No fields provided to update")

    return await _mutate_existing_meal(
        tool_context,
        user_id,
        entry_id,
        updates=updates,
        verb="Updated",
        log_action="edit",
    )


async def delete_meal(
    tool_context: ToolContext,
    entry_id: int,
) -> dict[str, Any]:
    """Delete a mis-logged meal entry."""
    if isinstance(user_id := _require_user_id(tool_context), dict):
        return user_id
    return await _mutate_existing_meal(
        tool_context,
        user_id,
        entry_id,
        updates=None,
        verb="Deleted",
        log_action="delete",
    )


async def _mutate_existing_meal(
    tool_context: ToolContext,
    user_id: str,
    entry_id: int,
    *,
    updates: dict[str, Any] | None,
    verb: str,
    log_action: str,
) -> dict[str, Any]:
    try:
        service = _try_get_meal_service()
        if service is None:
            storage = get_storage()
            ok = (
                await storage.update_entry(entry_id, user_id, **updates)
                if updates is not None
                else await storage.delete_entry(entry_id, user_id)
            )
            sync_status = "not_enabled"
        else:
            kwargs: dict[str, Any] = {"entry_id": entry_id}
            if updates is not None:
                kwargs["updates"] = updates
            _, sync_status = await service.mutate(
                user_id, private=_is_private_tool_context(tool_context), **kwargs
            )
            ok = True

        if ok:
            return {
                "status": "success",
                "message": _meal_saved_message(f"{verb} entry {entry_id}", sync_status),
                "google_health_sync": sync_status,
            }
        return _err(f"Entry {entry_id} not found or you don't have permission")
    except ValueError as e:
        return _err(str(e))
    except Exception:
        logger.exception("Failed to %s meal entry %s", log_action, entry_id)
        return _err("An unexpected error occurred")


async def set_calorie_goal(
    tool_context: ToolContext,
    daily_calories: int,
) -> dict[str, Any]:
    """Set the daily calorie goal."""
    if isinstance(user_id := _require_user_id(tool_context), dict):
        return user_id
    if not (500 <= daily_calories <= 10000):
        return _err("Calorie goal must be between 500 and 10000")

    await get_preferences_storage().set(user_id, "calorie_goal", daily_calories)
    return {
        "status": "success",
        "message": f"Daily calorie goal set to {daily_calories} kcal",
        "new_goal": daily_calories,
    }


async def get_meal_sync_status(tool_context: ToolContext) -> dict[str, Any]:
    """Read the current Google Health meal-export status for this private chat."""
    health_user_id = _meal_export_identity(tool_context)
    if isinstance(health_user_id, dict):
        return health_user_id

    try:
        health = get_container().google_health_storage
        await health.initialize()
        connection = await health.get_connection(health_user_id)
        counts = await health.nutrition.counts(health_user_id)
    except RuntimeError:
        return _err("Health storage is not initialized")
    except Exception:
        logger.exception("Failed to read Google Health meal-export status")
        return _err("Could not read meal export status")

    return {
        "status": "success",
        "google_health_connection": (
            connection.status if connection is not None else "not_connected"
        ),
        "nutrition_permissions": bool(
            connection is not None and connection.has_nutrition_scopes
        ),
        "google_health_sync": counts,
    }


async def retry_meal_sync(tool_context: ToolContext) -> dict[str, Any]:
    """Retry failed Google Health meal exports for this private chat."""
    health_user_id = _meal_export_identity(tool_context)
    if isinstance(health_user_id, dict):
        return health_user_id

    try:
        container = get_container()
        health = container.google_health_storage
        await health.initialize()
        connection = await health.get_connection(health_user_id)
        if connection is None:
            return {
                "status": "not_connected",
                "requeued": 0,
                "message": "Connect Google Health before retrying meal exports.",
            }
        if not connection.can_export_nutrition:
            return {
                "status": "authorization_required",
                "requeued": 0,
                "message": (
                    "Both Google Health nutrition permissions are required before "
                    "failed meal exports can be retried."
                ),
            }

        requeued = await health.nutrition.retry_failed(
            health_user_id, connection.health_user_id
        )
        if requeued and container.nutrition_export_worker is not None:
            container.nutrition_export_worker.wake()
        counts = await health.nutrition.counts(health_user_id)
        return {
            "status": "success",
            "requeued": requeued,
            "message": (
                f"Queued {requeued} failed meal export(s) for retry."
                if requeued
                else "No failed meal exports are safe to retry."
                if counts.get("unverified_meal_id")
                else "There are no failed meal exports to retry."
            ),
            "google_health_sync": counts,
        }
    except RuntimeError:
        return _err("Health storage is not initialized")
    except Exception:
        logger.exception("Failed to retry Google Health meal exports")
        return _err("Could not retry meal exports")


def _try_get_meal_service() -> Any | None:
    try:
        return get_meal_service()
    except RuntimeError:
        return None


def _meal_export_identity(tool_context: ToolContext) -> str | dict[str, Any]:
    """Return the private chat's Health identity, or a tool error result."""
    if isinstance(user_id := _require_user_id(tool_context), dict):
        return user_id
    if not _is_private_tool_context(tool_context):
        return _err("Google Health meal export is available only in private chats")
    health_user_id = health_user_id_for_telegram_user(user_id)
    if health_user_id is None:
        return _err("Invalid private Telegram identity")
    return health_user_id


def _is_private_tool_context(tool_context: ToolContext) -> bool:
    state = getattr(tool_context, "state", None)
    getter = getattr(state, "get", None)
    return bool(getter("telegram_chat_type") == "private") if getter else False


def _meal_saved_message(message: str, sync_status: str) -> str:
    if sync_status == "authorization_required":
        return f"{message} Saved in Blacki; reconnect Google Health to sync it."
    if sync_status == "failed":
        return (
            f"{message} Saved in Blacki; Google Health export failed. "
            "Ask me to retry failed meal exports."
        )
    return f"{message} Saved in Blacki."
