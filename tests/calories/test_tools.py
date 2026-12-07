# mypy: disable-error-code="no-untyped-def"
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, create_autospec, patch

import pytest
from google.adk.tools import ToolContext
from pydantic import ValidationError

from blacki.features.meals.actions import (
    _is_private_tool_context,
    _meal_saved_message,
    delete_meal,
    edit_meal,
    get_calorie_summary,
    get_meal_sync_status,
    log_meal,
    retry_meal_sync,
    set_calorie_goal,
)
from blacki.features.meals.storage import DailySummary


@pytest.fixture
def ctx():
    mock_context = create_autospec(ToolContext, spec_set=True, instance=True)
    mock_context.state = {}
    mock_context.user_id = "user1"
    return mock_context


@patch("blacki.features.meals.actions.get_storage")
@patch("blacki.features.meals.actions.get_preferences_storage")
async def test_log_meal_success_dates_and_fallback_reads(
    mock_get_pref, mock_get_storage, ctx
) -> None:
    mock_storage = AsyncMock()
    mock_get_storage.return_value = mock_storage
    mock_storage.add_entry.return_value = 1
    mock_storage.get_daily_summary.return_value = DailySummary(
        date="2026-04-26", total_calories=500, entry_count=1
    )
    mock_pref = AsyncMock()
    mock_get_pref.return_value = mock_pref
    mock_pref.get.return_value = 2000

    res = await log_meal(
        ctx, description="apple", estimated_calories=95, meal_type="snack"
    )
    assert (res["status"], res["entry_id"], res["daily_total"], res["remaining"]) == (
        "success",
        1,
        500,
        1500,
    )
    entry = mock_storage.add_entry.call_args[0][0]
    assert (entry.description, entry.calories, entry.meal_type) == (
        "apple",
        95,
        "snack",
    )

    for target_date in ("2026-04-25", "2026-04-20"):
        assert (await log_meal(ctx, "apple", 95, date=target_date))[
            "status"
        ] == "success"
        assert mock_storage.add_entry.call_args[0][0].logged_date == target_date

    # Summary read failure still succeeds
    mock_storage.get_daily_summary.side_effect = RuntimeError("db unavailable")
    res_no_sum = await log_meal(ctx, "apple", 95)
    assert res_no_sum["status"] == "success" and "daily_total" not in res_no_sum
    assert "daily summary is unavailable" in res_no_sum["message"]

    # Goal read failure still succeeds
    mock_storage.get_daily_summary.side_effect = None
    mock_get_pref.side_effect = RuntimeError("prefs unavailable")
    res_no_goal = await log_meal(ctx, "apple", 95)
    assert res_no_goal["status"] == "success" and res_no_goal["daily_total"] == 500
    assert "calorie_goal" not in res_no_goal


async def test_calorie_tool_validations_and_missing_user(ctx) -> None:
    log_cases: tuple[dict[str, Any], ...] = (
        {"description": "apple", "estimated_calories": -10},
        {"description": "", "estimated_calories": 100},
        {"description": "apple", "estimated_calories": 100, "meal_type": "invalid"},
        {"description": "apple", "estimated_calories": 95, "date": "not-a-real-date"},
    )
    for kwargs in log_cases:
        assert (await log_meal(ctx, **kwargs))["status"] == "error"

    assert (await get_calorie_summary(ctx, date="not-a-real-date"))["status"] == "error"

    edit_cases: tuple[dict[str, Any], ...] = (
        {"date": "not-a-real-date"},
        {"description": "   "},
        {"estimated_calories": 0},
        {"protein_g": -5.0},
        {"meal_type": "invalid"},
        {},
    )
    for edit_kwargs in edit_cases:
        assert (await edit_meal(ctx, entry_id=1, **edit_kwargs))["status"] == "error"

    assert (await set_calorie_goal(ctx, daily_calories=100))["status"] == "error"
    assert (await set_calorie_goal(ctx, daily_calories=20000))["status"] == "error"

    bad = create_autospec(ToolContext, spec_set=True, instance=True)
    bad.user_id = None
    for coro in (
        log_meal(bad, "apple", 95),
        get_calorie_summary(bad),
        edit_meal(bad, 1, estimated_calories=200),
        delete_meal(bad, 1),
        set_calorie_goal(bad, 2000),
        get_meal_sync_status(bad),
        retry_meal_sync(bad),
    ):
        assert (await coro)["status"] == "error"


@patch("blacki.features.meals.actions.get_storage")
@patch("blacki.features.meals.actions.get_preferences_storage")
async def test_summary_edit_delete_and_goal_success(
    mock_get_pref, mock_get_storage, ctx
) -> None:
    mock_storage = AsyncMock()
    mock_get_storage.return_value = mock_storage
    mock_storage.get_daily_summary.return_value = DailySummary(
        date="2026-04-26", total_calories=500, entry_count=1
    )
    mock_storage.get_date_range_summary.return_value = [
        DailySummary(date="2026-04-26", total_calories=500, entry_count=1),
        DailySummary(date="2026-04-25", total_calories=2000, entry_count=3),
    ]
    mock_storage.update_entry.return_value = True
    mock_storage.delete_entry.return_value = True
    mock_pref = AsyncMock()
    mock_get_pref.return_value = mock_pref
    mock_pref.get.return_value = 2000

    single = await get_calorie_summary(ctx, date="today", days=1)
    assert single["status"] == "success" and single["summary"]["total_calories"] == 500
    multi = await get_calorie_summary(ctx, date="today", days=7)
    assert multi["status"] == "success" and len(multi["summaries"]) == 2

    assert (
        await edit_meal(
            ctx, 1, estimated_calories=200, date="2026-04-15", meal_type="Lunch"
        )
    )["status"] == "success"
    mock_storage.update_entry.assert_called_once_with(
        1, "user1", calories=200, logged_date="2026-04-15", meal_type="lunch"
    )
    mock_storage.update_entry.return_value = False
    assert (await edit_meal(ctx, 99, estimated_calories=200))["status"] == "error"

    assert (await delete_meal(ctx, 1))["status"] == "success"
    mock_storage.delete_entry.return_value = False
    assert (await delete_meal(ctx, 99))["status"] == "error"

    goal = await set_calorie_goal(ctx, daily_calories=2500)
    assert goal["status"] == "success" and goal["new_goal"] == 2500
    mock_pref.set.assert_called_once_with("user1", "calorie_goal", 2500)


@patch("blacki.features.meals.actions.get_storage")
async def test_storage_exceptions_and_validation_error(mock_get_storage, ctx) -> None:
    mock_storage = AsyncMock()
    mock_get_storage.return_value = mock_storage
    mock_storage.add_entry.side_effect = RuntimeError("db err")
    mock_storage.update_entry.side_effect = RuntimeError("db err")
    mock_storage.delete_entry.side_effect = RuntimeError("db err")

    assert "unexpected error" in (await log_meal(ctx, "apple", 95))["message"].lower()
    assert (
        "unexpected error"
        in (await edit_meal(ctx, 1, estimated_calories=200))["message"].lower()
    )
    assert "unexpected error" in (await delete_meal(ctx, 1))["message"].lower()

    mock_storage.update_entry.side_effect = ValueError("owner mismatch")
    mock_storage.delete_entry.side_effect = ValueError("owner mismatch")
    assert (await edit_meal(ctx, 1, estimated_calories=200))[
        "message"
    ] == "owner mismatch"
    assert (await delete_meal(ctx, 1))["message"] == "owner mismatch"

    with patch(
        "blacki.features.meals.actions.CalorieEntry",
        side_effect=ValidationError.from_exception_data(
            "CalorieEntry", [{"type": "missing", "loc": ("description",), "input": {}}]
        ),
    ):
        assert (
            "validation failed" in (await log_meal(ctx, "apple", 95))["message"].lower()
        )


@patch("blacki.features.meals.actions.get_storage")
@patch("blacki.features.meals.actions.get_preferences_storage")
@patch("blacki.features.meals.actions._try_get_meal_service")
async def test_tools_delegate_to_meal_service(
    mock_try_service, mock_get_pref, mock_get_storage, ctx
) -> None:
    mock_service = AsyncMock()
    mock_try_service.return_value = mock_service
    mock_storage = AsyncMock()
    mock_get_storage.return_value = mock_storage
    mock_storage.get_daily_summary.return_value = DailySummary(
        date="2026-04-26", total_calories=500, entry_count=1
    )
    mock_pref = AsyncMock()
    mock_get_pref.return_value = mock_pref
    mock_pref.get.return_value = 2000

    ctx.state = {"telegram_chat_type": "private"}
    mock_service.mutate.return_value = (7, "pending")
    res_log = await log_meal(ctx, "apple", 95)
    assert res_log["entry_id"] == 7 and res_log["google_health_sync"] == "pending"
    assert mock_service.mutate.call_args.kwargs["private"] is True

    ctx.state = {}
    mock_service.mutate.return_value = (1, "pending")
    assert (await edit_meal(ctx, 1, estimated_calories=200))[
        "google_health_sync"
    ] == "pending"
    mock_service.mutate.assert_called_with(
        "user1", private=False, entry_id=1, updates={"calories": 200}
    )

    mock_service.mutate.return_value = (1, "not_enabled")
    assert (await delete_meal(ctx, 1))["google_health_sync"] == "not_enabled"
    mock_service.mutate.assert_called_with("user1", private=False, entry_id=1)


def test_private_context_and_saved_message_helpers() -> None:
    assert (
        _is_private_tool_context(
            cast(ToolContext, SimpleNamespace(state={"telegram_chat_type": "private"}))
        )
        is True
    )
    assert (
        _is_private_tool_context(
            cast(ToolContext, SimpleNamespace(state={"telegram_chat_type": "group"}))
        )
        is False
    )
    assert _is_private_tool_context(cast(ToolContext, SimpleNamespace())) is False
    assert (
        _is_private_tool_context(cast(ToolContext, SimpleNamespace(state=object())))
        is False
    )

    assert _meal_saved_message("Logged", "pending") == "Logged Saved in Blacki."
    assert _meal_saved_message("Logged", "not_enabled") == "Logged Saved in Blacki."
    assert (
        _meal_saved_message("Logged", "authorization_required")
        == "Logged Saved in Blacki; reconnect Google Health to sync it."
    )
    assert "retry failed meal exports" in _meal_saved_message("Logged", "failed")
