# mypy: disable-error-code="no-untyped-def"
"""Unit tests for training-program storage, models, and tools."""

import asyncio
from contextlib import contextmanager
from typing import Any
from unittest.mock import AsyncMock, create_autospec, patch

import aiosqlite
import pytest
from google.adk.tools import ToolContext

from blacki.features.workouts.storage import (
    SetDetail,
    SqliteWorkoutStorage,
    TrainingMetric,
    TrainingProgram,
    TrainingProgramDay,
    TrainingProgramState,
    WorkoutExercise,
    WorkoutSession,
)
from blacki.features.workouts.tools import (
    advance_training_cycle,
    get_todays_training,
    get_training_history,
    get_training_metrics,
    log_training,
    set_training_program,
    update_training_metrics,
)

NOW = "2026-06-07T12:00:00"


@pytest.fixture
async def conn():
    conn = await aiosqlite.connect(":memory:", isolation_level=None)
    conn.row_factory = aiosqlite.Row
    yield conn
    await conn.close()


@pytest.fixture
def lock():
    return asyncio.Lock()


@pytest.fixture
async def storage(conn, lock):
    store = SqliteWorkoutStorage(conn, lock)
    await store.initialize()
    yield store
    await store.close()


@pytest.fixture
def ctx():
    mock_context = create_autospec(ToolContext, spec_set=True, instance=True)
    mock_context.state = {}
    mock_context.user_id = "user1"
    return mock_context


def _state(day: int = 1, week: int = 1) -> TrainingProgramState:
    return TrainingProgramState(
        user_id="user1",
        program_id=1,
        current_cycle_day=day,
        current_mesocycle_week=week,
        updated_at=NOW,
    )


def _program(
    days: list[TrainingProgramDay] | None = None,
    *,
    name: str = "Rotating Plan",
    program_id: int | None = None,
    state: TrainingProgramState | None = None,
) -> TrainingProgram:
    return TrainingProgram(
        id=program_id,
        user_id="user1",
        name=name,
        cycle_length_days=14,
        mesocycle_length_days=28,
        deload_week_interval=5,
        starts_on="2026-06-07",
        created_at=NOW,
        updated_at=NOW,
        days=days or [],
        state=state,
    )


def _session(**kwargs: Any) -> WorkoutSession:
    defaults: dict[str, Any] = {
        "user_id": "user1",
        "workout_date": "2026-06-07",
        "split_name": "Legs",
        "created_at": NOW,
        "cycle_day": 1,
        "session_type": "resistance",
    }
    defaults.update(kwargs)
    return WorkoutSession(**defaults)


@contextmanager
def _patch_none_lastrowid(storage: SqliteWorkoutStorage, sql_substr: str):
    orig_execute = storage._conn.execute

    class _NoneCursor:
        def __init__(self, orig: Any) -> None:
            self._orig = orig

        @property
        def lastrowid(self) -> None:
            return None

        def __getattr__(self, name: str) -> Any:
            return getattr(self._orig, name)

    class _AwaitableCursor:
        def __init__(self, ctx_obj: Any, force_none: bool) -> None:
            self._ctx = ctx_obj
            self._force_none = force_none

        def __await__(self) -> Any:
            return self._resolve().__await__()

        async def _resolve(self) -> Any:
            cursor = await self._ctx
            return _NoneCursor(cursor) if self._force_none else cursor

        async def __aenter__(self) -> Any:
            cursor = await self._ctx.__aenter__()
            return _NoneCursor(cursor) if self._force_none else cursor

        async def __aexit__(self, *exc: Any) -> None:
            await self._ctx.__aexit__(*exc)

    def _wrapped(query: str, *args: Any, **kwargs: Any) -> Any:
        return _AwaitableCursor(
            orig_execute(query, *args, **kwargs), sql_substr in query
        )

    with patch.object(storage._conn, "execute", side_effect=_wrapped):
        yield


class TestSqliteTrainingStorage:
    async def test_ensure_columns_idempotent_and_upgrades_legacy(
        self, conn, lock
    ) -> None:
        await conn.execute("""
            CREATE TABLE workout_sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT, user_id TEXT NOT NULL,
                workout_date TEXT NOT NULL, split_name TEXT NOT NULL,
                notes TEXT, created_at TEXT NOT NULL
            )
        """)
        store = SqliteWorkoutStorage(conn, lock)
        await store.initialize()
        store._schema_ready = False
        await store.initialize()
        assert store.is_initialized is True
        cursor = await conn.execute("PRAGMA table_info(workout_sessions)")
        cols = {row[1] for row in await cursor.fetchall()}
        assert {"program_id", "session_type"} <= cols

    async def test_create_get_and_advance_training_program(self, storage) -> None:
        assert await storage.get_active_training_program("missing") is None
        assert await storage.advance_training_state("user1", 1, NOW) is None

        days = [
            TrainingProgramDay(
                cycle_day=1,
                focus="Legs",
                session_type="resistance",
                prescription="3x5 Squats",
                exercises=[{"name": "squat", "sets": 3}],
            ),
            *[
                TrainingProgramDay(cycle_day=i, focus="Rest", session_type="rest")
                for i in range(2, 15)
            ],
        ]
        pid = await storage.create_training_program(_program(days), 1, 1)
        assert pid == 1
        active = await storage.get_active_training_program("user1")
        assert active is not None and active.days[0].focus == "Legs"
        assert active.days[0].exercises == [{"name": "squat", "sets": 3}]
        assert active.state is not None and (
            active.state.current_cycle_day,
            active.state.current_mesocycle_week,
        ) == (1, 1)

        for step, expected in (
            (6, (7, 1)),
            (1, (8, 2)),
            (7, (1, 3)),
            (13, (14, 4)),
            (1, (1, 5)),
            (6, (7, 5)),
            (1, (8, 1)),
        ):
            state = await storage.advance_training_state("user1", step, NOW)
            assert state is not None
            assert (state.current_cycle_day, state.current_mesocycle_week) == expected

    async def test_history_filters_and_metrics(self, storage) -> None:
        await storage.create_session(
            _session(
                exercises=[
                    WorkoutExercise(
                        exercise_name="squat",
                        sets=[SetDetail(set_num=1, weight_kg=150.0, reps=5)],
                    )
                ]
            )
        )
        await storage.create_session(
            _session(
                workout_date="2026-06-08",
                split_name="Elliptical",
                cycle_day=2,
                session_type="zone2",
                metrics={"duration_min": 45, "avg_hr_bpm": 135},
            )
        )

        assert (await storage.get_training_history("user1", cycle_day=1))[
            0
        ].split_name == "Legs"
        assert (await storage.get_training_history("user1", session_type="zone2"))[
            0
        ].split_name == "Elliptical"
        assert (await storage.get_training_history("user1", exercise_name="squat"))[
            0
        ].exercises[0].exercise_name == "squat"
        assert await storage.get_training_history("user1", exercise_name="bench") == []
        assert await storage.get_training_history("user2", limit=1) == []

        ids = await storage.add_training_metrics(
            [
                TrainingMetric(
                    user_id="user1",
                    metric_name="squat_1rm",
                    value=150.0,
                    unit="kg",
                    recorded_at="2026-06-07T12:00:00",
                ),
                TrainingMetric(
                    user_id="user1",
                    metric_name="squat_1rm",
                    value=152.5,
                    unit="kg",
                    recorded_at="2026-06-08T12:00:00",
                ),
                TrainingMetric(
                    user_id="user1",
                    metric_name="bench_1rm",
                    value=100.0,
                    unit="kg",
                    recorded_at="2026-06-07T12:00:00",
                ),
            ]
        )
        assert len(ids) == 3
        latest = {
            m.metric_name: m.value
            for m in await storage.get_latest_training_metrics("user1")
        }
        assert latest == {"bench_1rm": 100.0, "squat_1rm": 152.5}
        filtered = await storage.get_latest_training_metrics("user1", ["bench_1rm"])
        assert [m.metric_name for m in filtered] == ["bench_1rm"]

    async def test_storage_insert_errors_and_missing_lastrowid(self, storage) -> None:
        orig_execute = storage._conn.execute

        def _fail(query: str, *args: Any, **kwargs: Any) -> Any:
            if "INSERT INTO training_programs" in query:
                raise RuntimeError("mock commit fail")
            return orig_execute(query, *args, **kwargs)

        with (
            patch.object(storage._conn, "execute", side_effect=_fail),
            pytest.raises(RuntimeError, match="mock commit fail"),
        ):
            await storage.create_training_program(_program(), 1, 1)

        with (
            _patch_none_lastrowid(storage, "INSERT INTO training_programs"),
            pytest.raises(
                RuntimeError, match="Failed to get lastrowid after program insert"
            ),
        ):
            await storage.create_training_program(_program(), 1, 1)

        with (
            _patch_none_lastrowid(storage, "INSERT INTO training_metrics"),
            pytest.raises(
                RuntimeError, match="Failed to get lastrowid after metric insert"
            ),
        ):
            await storage.add_training_metrics(
                [
                    TrainingMetric(
                        user_id="user1",
                        metric_name="bench",
                        value=100.0,
                        unit="kg",
                        recorded_at=NOW,
                    )
                ]
            )


class TestTrainingTools:
    @patch("blacki.features.workouts.tools.get_storage")
    async def test_set_training_program_success(self, mock_get_storage, ctx) -> None:
        mock_storage = AsyncMock()
        mock_get_storage.return_value = mock_storage
        mock_storage.create_training_program.return_value = 1
        mock_storage.add_training_metrics.return_value = [1, 2]

        config = {
            "name": "Rotating Plan",
            "cycle_length_days": 14,
            "starts_on": "today",
            "days": [
                {
                    "cycle_day": 1,
                    "focus": "Legs",
                    "session_type": "resistance",
                    "exercises": [{"name": "squat", "sets": 3}],
                },
                {
                    "cycle_day": 2,
                    "focus": "Cardio",
                    "session_type": "zone2",
                    "target_duration_min": 45,
                },
            ],
            "baseline_metrics": {"squat_1rm": 150.0, "deadlift_1rm": 200.0},
        }
        result = await set_training_program(ctx, config)
        assert result["status"] == "success" and result["program_id"] == 1
        assert len(result["metric_ids"]) == 2

        # Without baseline metrics
        res2 = await set_training_program(
            ctx,
            {
                "days": [{"cycle_day": 1, "session_type": "rest"}],
                "cycle_length_days": 1,
                "baseline_metrics": None,
            },
        )
        assert res2["status"] == "success"

    @pytest.mark.parametrize(
        ("config", "baseline"),
        [
            ("not a dict", None),
            ({}, "not a dict"),
            ({}, None),
            (
                {
                    "days": [{"cycle_day": 20, "session_type": "rest"}],
                    "cycle_length_days": 14,
                },
                None,
            ),
            (
                {
                    "days": [{"cycle_day": 1, "session_type": "rest"}],
                    "cycle_length_days": 1,
                    "starts_on": "definitely-not-a-real-date",
                },
                None,
            ),
            (
                {
                    "days": [
                        {"cycle_day": 1, "session_type": "rest"},
                        {"cycle_day": 1, "session_type": "rest"},
                    ],
                    "cycle_length_days": 14,
                },
                None,
            ),
            (
                {
                    "days": [{"cycle_day": 1, "session_type": "invalid_type"}],
                    "cycle_length_days": 14,
                },
                None,
            ),
            ({"days": [None], "cycle_length_days": 14}, None),
            (
                {
                    "days": [{"cycle_day": 1, "session_type": "rest"}],
                    "cycle_length_days": 14,
                    "baseline_metrics": {"": 100},
                },
                None,
            ),
            (
                {
                    "days": [{"cycle_day": 1, "session_type": "rest"}],
                    "cycle_length_days": -5,
                },
                None,
            ),
            (
                {
                    "days": [{"cycle_day": 1, "session_type": "rest"}],
                    "cycle_length_days": 1,
                    "current_cycle_day": 5,
                },
                None,
            ),
            (
                {
                    "days": [{"cycle_day": 1, "session_type": "rest"}],
                    "cycle_length_days": 1,
                    "current_mesocycle_week": -5,
                },
                None,
            ),
            (
                {
                    "days": [
                        {
                            "cycle_day": 1,
                            "session_type": "rest",
                            "exercises": "not_list",
                        }
                    ],
                    "cycle_length_days": 1,
                },
                None,
            ),
            (
                {
                    "days": [
                        {"cycle_day": 1, "session_type": "rest", "rules": "not_dict"}
                    ],
                    "cycle_length_days": 1,
                },
                None,
            ),
        ],
    )
    @patch("blacki.features.workouts.tools.get_storage")
    async def test_set_training_program_validations(
        self, mock_get_storage, ctx, config: Any, baseline: Any
    ) -> None:
        mock_get_storage.return_value = AsyncMock()
        assert (await set_training_program(ctx, config, baseline_metrics=baseline))[
            "status"
        ] == "error"

    @patch("blacki.features.workouts.tools.get_storage")
    async def test_get_todays_training_scenarios(self, mock_get_storage, ctx) -> None:
        mock_storage = AsyncMock()
        mock_get_storage.return_value = mock_storage
        mock_storage.get_active_training_program.return_value = None
        assert (await get_todays_training(ctx))["status"] == "not_configured"

        program = _program(
            [
                TrainingProgramDay(
                    cycle_day=1, focus="Legs", session_type="resistance"
                ),
                TrainingProgramDay(cycle_day=6, focus="VO2 Max", session_type="vo2"),
            ],
            program_id=1,
            state=_state(day=6),
        )
        mock_storage.get_active_training_program.return_value = program

        # Day 6 with Day 4 lower-back pain -> swap recommendation
        mock_storage.get_training_history.side_effect = lambda _u, cycle_day, **_: (
            [_session(cycle_day=4, metrics={"lower_back_status": "pain"})]
            if cycle_day == 4
            else []
        )
        res = await get_todays_training(ctx)
        assert res["status"] == "success"
        assert res["recommendations"][0]["type"] == "conditional_swap"

        # Day 6 with Day 4 ok -> no swap
        mock_storage.get_training_history.side_effect = lambda _u, cycle_day, **_: (
            [_session(cycle_day=4, metrics={"lower_back_status": "ok"})]
            if cycle_day == 4
            else []
        )
        assert (await get_todays_training(ctx))["recommendations"] == []

        # Day 6 with no Day 4 session -> no swap
        mock_storage.get_training_history.side_effect = None
        mock_storage.get_training_history.return_value = []
        assert (await get_todays_training(ctx))["recommendations"] == []

        # Missing day config -> error
        assert program.state is not None
        program.state.current_cycle_day = 10
        assert (await get_todays_training(ctx))["status"] == "error"

        # Non-day-6 -> success
        program.state.current_cycle_day = 1
        res_d1 = await get_todays_training(ctx)
        assert (
            res_d1["status"] == "success" and res_d1["training_day"]["cycle_day"] == 1
        )

    @patch("blacki.features.workouts.tools.get_storage")
    async def test_log_training_success_shorthands_and_errors(
        self, mock_get_storage, ctx
    ) -> None:
        mock_storage = AsyncMock()
        mock_get_storage.return_value = mock_storage
        mock_storage.create_session.return_value = 123
        mock_storage.get_training_history.return_value = []
        mock_storage.get_active_training_program.return_value = _program(
            [TrainingProgramDay(cycle_day=1, focus="Legs", session_type="resistance")],
            program_id=1,
            state=_state(day=3),
        )
        mock_storage.advance_training_state.return_value = _state(day=2)

        res = await log_training(
            ctx,
            "resistance",
            cycle_day=1,
            exercises=[{"name": "squat", "sets": [{"weight_kg": 150.0, "reps": 5}]}],
            metrics={"lower_back_status": "ok"},
            advance_day=True,
        )
        assert (
            res["status"] == "success"
            and res["advanced_state"]["current_cycle_day"] == 2
        )

        # Default cycle_day from active state + empty exercises + dict-shorthand set
        assert (await log_training(ctx, "rest", exercises=None))["status"] == "success"
        assert mock_storage.create_session.call_args[0][0].cycle_day == 3
        assert (
            await log_training(
                ctx,
                "resistance",
                exercises=[{"name": "bench", "sets": {"weight_kg": 100, "reps": 10}}],
            )
        )["status"] == "success"

        for kwargs in (
            {"session_type": "invalid_type"},
            {"session_type": "rest", "completion_status": "invalid"},
            {"session_type": "rest", "workout_date": "definitely-not-a-real-date"},
            {"session_type": "resistance", "exercises": "not a list"},
            {"session_type": "resistance", "exercises": ["not a dict"]},
            {
                "session_type": "resistance",
                "exercises": [{"name": "b", "sets": ["not a dict"]}],
            },
            {
                "session_type": "resistance",
                "exercises": [{"name": "b", "sets": "invalid"}],
            },
            {
                "session_type": "resistance",
                "exercises": [{"name": "b", "sets": [{"weight_kg": 100}]}],
            },
            {"session_type": "resistance", "metrics": "not a dict"},
        ):
            assert (await log_training(ctx, **kwargs))["status"] == "error"

    @patch("blacki.features.workouts.tools.get_storage")
    async def test_advance_history_and_metrics_tools(
        self, mock_get_storage, ctx
    ) -> None:
        mock_storage = AsyncMock()
        mock_get_storage.return_value = mock_storage
        mock_storage.get_training_history.return_value = []
        mock_storage.add_training_metrics.return_value = [10]
        mock_storage.get_latest_training_metrics.return_value = [
            TrainingMetric(
                user_id="user1",
                metric_name="squat_1rm",
                value=150.0,
                unit="kg",
                recorded_at=NOW,
            )
        ]

        assert (await advance_training_cycle(ctx, days=0))["status"] == "error"
        mock_storage.advance_training_state.return_value = None
        assert (await advance_training_cycle(ctx, days=1))["status"] == "not_configured"
        mock_storage.advance_training_state.return_value = _state(day=5)
        assert (await advance_training_cycle(ctx, days=2))["state"][
            "current_cycle_day"
        ] == 5

        assert (await get_training_history(ctx, session_type="invalid"))[
            "status"
        ] == "error"
        assert (await get_training_history(ctx, session_type="zone2"))[
            "status"
        ] == "success"

        assert (
            await update_training_metrics(
                ctx,
                {
                    "cardio_bpm": 145.0,
                    "hike_km": 5.2,
                    "ruck_min": 90.0,
                    "squat_1rm": 150.0,
                    "random_metric": 42.0,
                },
            )
        )["status"] == "success"
        assert (
            await update_training_metrics(
                ctx, {"bench_1rm": {"value": 105.0, "unit": "lbs", "notes": "sore"}}
            )
        )["status"] == "success"
        bad_metrics: tuple[Any, ...] = (
            "not a dict",
            {},
            {"": 10},
            {"bench_1rm": {}},
            {"bench_1rm": "bad"},
        )
        for bad in bad_metrics:
            assert (await update_training_metrics(ctx, bad))["status"] == "error"

        metrics_res = await get_training_metrics(ctx, ["squat_1rm"])
        assert metrics_res["status"] == "success" and len(metrics_res["metrics"]) == 1

    async def test_missing_user_id_and_registry(self) -> None:
        bad = create_autospec(ToolContext, spec_set=True, instance=True)
        bad.user_id = None
        for call in (
            set_training_program(bad, {}),
            get_todays_training(bad),
            log_training(bad, "rest"),
            advance_training_cycle(bad),
            get_training_history(bad),
            get_training_metrics(bad),
            update_training_metrics(bad, {}),
        ):
            assert (await call)["status"] == "error"

        from blacki.runtime.registry import ToolConfig, build_tools

        tool_names = {
            getattr(t, "name", None) or getattr(t, "__name__", "")
            for t in build_tools(ToolConfig(sqlite_path="/tmp/test_tools.db"))
        }
        assert {
            "set_training_program",
            "get_todays_training",
            "log_training",
            "advance_training_cycle",
            "get_training_history",
            "get_training_metrics",
            "update_training_metrics",
        } <= tool_names
