# mypy: disable-error-code="no-untyped-def"
import datetime
from unittest.mock import AsyncMock, create_autospec, patch

import pytest
from google.adk.tools import ToolContext

from blacki.features.workouts.storage import WorkoutSession
from blacki.features.workouts.tools import (
    delete_workout,
    get_last_workout,
    get_todays_workout,
    log_workout,
    set_workout_split,
)

FULL_SPLIT = {
    "monday": "push",
    "tuesday": "pull",
    "wednesday": "legs",
    "thursday": "push",
    "friday": "pull",
    "saturday": "legs",
    "sunday": "rest",
}


@pytest.fixture
def ctx():
    mock_context = create_autospec(ToolContext, spec_set=True, instance=True)
    mock_context.state = {}
    mock_context.user_id = "user1"
    return mock_context


def _sess(sid: int = 1, date: str = "2026-04-26") -> WorkoutSession:
    return WorkoutSession(
        id=sid,
        user_id="user1",
        workout_date=date,
        split_name="push",
        created_at=f"{date}T10:00:00",
    )


@patch("blacki.features.workouts.tools.get_storage")
async def test_log_workout_create_compare_and_shorthand(mock_get_storage, ctx) -> None:
    mock_storage = AsyncMock()
    mock_get_storage.return_value = mock_storage
    mock_storage.get_latest_split_session.return_value = None
    mock_storage.create_session.return_value = 1

    res = await log_workout(
        ctx, "push", [{"name": "bench press", "sets": [{"weight_kg": 100, "reps": 10}]}]
    )
    assert res["status"] == "success" and res["session_id"] == 1

    # Previous session comparison
    mock_storage.get_latest_split_session.return_value = _sess(7, "2020-01-01")
    mock_storage.create_session.return_value = 8
    res_cmp = await log_workout(
        ctx, "push", [{"name": "bench press", "sets": [{"weight_kg": 100, "reps": 10}]}]
    )
    assert res_cmp["comparison"]["last_workout_date"] == "2020-01-01"
    assert res_cmp["comparison"]["last_session"]["id"] == 7

    # Shorthand integer sets
    mock_storage.get_latest_split_session.return_value = None
    res_short = await log_workout(
        ctx, "Push", [{"name": "bench press", "sets": 3, "reps": 8, "weight": 100}]
    )
    assert res_short["status"] == "success"
    bench = mock_storage.create_session.call_args[0][0].exercises[0]
    assert len(bench.sets) == 3 and all(
        s.weight_kg == 100 and s.reps == 8 for s in bench.sets
    )


async def test_log_workout_and_split_validations(ctx) -> None:
    for kwargs in (
        {"split_name": "push", "exercises": [{"invalid": "format"}]},
        {
            "split_name": "push",
            "exercises": [],
            "workout_date": "definitely-not-a-real-date",
        },
        {
            "split_name": "push",
            "exercises": [{"name": "bench", "sets": [{"invalid": "x"}]}],
        },
    ):
        assert (await log_workout(ctx, **kwargs))["status"] == "error"

    assert (await set_workout_split(ctx, {"monday": "push"}))["status"] == "error"
    assert (await set_workout_split(ctx, {**FULL_SPLIT, "sunday": ""}))[
        "status"
    ] == "error"


@patch("blacki.features.workouts.tools.get_storage")
@patch("blacki.features.workouts.tools.get_preferences_storage")
async def test_last_delete_and_set_split(mock_get_pref, mock_get_storage, ctx) -> None:
    mock_storage = AsyncMock()
    mock_get_storage.return_value = mock_storage
    mock_pref = AsyncMock()
    mock_get_pref.return_value = mock_pref

    mock_storage.get_latest_split_session.return_value = _sess(1)
    assert (await get_last_workout(ctx, "push"))["session"]["id"] == 1
    mock_storage.get_latest_split_session.return_value = None
    assert (await get_last_workout(ctx, "push"))["status"] == "not_found"

    mock_storage.delete_session.return_value = True
    assert (await delete_workout(ctx, 1))["status"] == "success"
    mock_storage.delete_session.return_value = False
    assert (await delete_workout(ctx, 99))["status"] == "error"

    assert (await set_workout_split(ctx, FULL_SPLIT))["status"] == "success"
    mock_pref.set.assert_called_once_with("user1", "workout_split", FULL_SPLIT)


@patch("blacki.features.workouts.tools.get_storage")
@patch("blacki.features.workouts.tools.get_preferences_storage")
@patch("blacki.features.workouts.tools.now_utc")
async def test_get_todays_workout_scenarios(
    mock_now, mock_get_pref, mock_get_storage, ctx
) -> None:
    mock_pref = AsyncMock()
    mock_get_pref.return_value = mock_pref
    mock_storage = AsyncMock()
    mock_get_storage.return_value = mock_storage

    # Not configured
    mock_pref.get.return_value = None
    assert (await get_todays_workout(ctx))["status"] == "not_configured"

    # Monday push with previous session
    mock_now.return_value = datetime.datetime(2026, 4, 20, 12, tzinfo=datetime.UTC)
    mock_pref.get.return_value = {"monday": "push"}
    mock_storage.get_latest_split_session.return_value = _sess(1, "2026-04-13")
    res = await get_todays_workout(ctx)
    assert res["status"] == "success" and res["last_session"]["id"] == 1

    # Monday push without previous session
    mock_storage.get_latest_split_session.return_value = None
    res_none = await get_todays_workout(ctx)
    assert (
        res_none["status"] == "success" and "no previous session" in res_none["message"]
    )

    # Sunday rest day
    mock_now.return_value = datetime.datetime(2026, 4, 26, 12, tzinfo=datetime.UTC)
    mock_pref.get.return_value = {"sunday": "rest"}
    assert (await get_todays_workout(ctx))["status"] == "rest_day"


async def test_missing_user_id() -> None:
    bad = create_autospec(ToolContext, spec_set=True, instance=True)
    bad.user_id = None
    for coro in (
        log_workout(bad, "push", []),
        get_last_workout(bad, "push"),
        delete_workout(bad, 1),
        set_workout_split(bad, {}),
        get_todays_workout(bad),
    ):
        assert (await coro)["status"] == "error"
