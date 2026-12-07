# mypy: disable-error-code="no-untyped-def"
"""Unit tests for workout storage."""

import asyncio
from typing import Any
from unittest.mock import AsyncMock

import aiosqlite
import pytest

from blacki.container import reset_container_for_tests, set_container_from_connection
from blacki.features.workouts.storage import (
    SetDetail,
    SqliteWorkoutStorage,
    WorkoutExercise,
    WorkoutSession,
    get_storage,
)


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


def _session(**kwargs: Any) -> WorkoutSession:
    defaults: dict[str, Any] = {
        "user_id": "user1",
        "workout_date": "2026-04-26",
        "split_name": "push",
        "created_at": "2026-04-26T10:00:00",
        "exercises": [],
    }
    defaults.update(kwargs)
    return WorkoutSession(**defaults)


def _ex(name: str = "bench press", weight: float = 100, reps: int = 10, order: int = 0):
    return WorkoutExercise(
        exercise_name=name,
        sets=[SetDetail(set_num=1, weight_kg=weight, reps=reps)],
        exercise_order=order,
    )


class TestSqliteWorkoutStorage:
    async def test_initialize_creates_tables(self, conn, lock) -> None:
        store = SqliteWorkoutStorage(conn, lock)
        await store.initialize()
        assert store.is_initialized is True
        for table in ("workout_sessions", "workout_exercises"):
            cur = await conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name=?", (table,)
            )
            assert await cur.fetchone() is not None

    async def test_session_crud_exercises_and_isolation(self, storage) -> None:
        sid = await storage.create_session(
            _session(
                exercises=[
                    WorkoutExercise(
                        exercise_name="bench press",
                        sets=[
                            SetDetail(set_num=1, weight_kg=100, reps=10),
                            SetDetail(set_num=2, weight_kg=105, reps=8),
                        ],
                    ),
                    _ex("shoulder press", 60, 12, order=1),
                ]
            )
        )
        saved = await storage.get_session(sid, "user1")
        assert saved is not None and len(saved.exercises) == 2
        assert saved.exercises[0].sets[0].weight_kg == 100
        assert saved.exercises[1].exercise_name == "shoulder press"
        assert await storage.get_session(999, "user1") is None
        assert await storage.get_session(sid, "user2") is None

        ex_id = await storage.add_exercise(sid, _ex("squat", 120, 8, order=2))
        assert ex_id > 0
        assert len((await storage.get_session(sid, "user1")).exercises) == 3

        assert await storage.delete_session(sid, "user2") is False
        assert await storage.delete_session(sid, "user1") is True
        assert await storage.get_session(sid, "user1") is None

    async def test_latest_split_and_user_isolation(self, storage) -> None:
        for i in range(3):
            await storage.create_session(
                _session(
                    workout_date=f"2026-04-{20 + i:02d}",
                    split_name="push" if i < 2 else "pull",
                    created_at=f"2026-04-{20 + i:02d}T10:00:00",
                    exercises=[_ex(f"exercise {i}")],
                )
            )
        await storage.create_session(
            _session(
                user_id="user2", split_name="pull", exercises=[_ex("deadlift", 200, 5)]
            )
        )
        latest = await storage.get_latest_split_session("user1", "push")
        assert latest is not None and latest.workout_date == "2026-04-21"
        assert await storage.get_latest_split_session("user1", "legs") is None
        assert len(await storage.get_training_history("user1")) == 3
        assert len(await storage.get_training_history("user2")) == 1


class TestGetStorageAndEdgeCases:
    async def test_get_storage_lifecycle(self, conn, lock) -> None:
        container = set_container_from_connection(conn, lock)
        try:
            with pytest.raises(RuntimeError, match="Workout storage not initialized"):
                get_storage()
            await container.workout_storage.initialize()
            assert get_storage() is container.workout_storage
        finally:
            reset_container_for_tests()

    async def test_create_session_rollback_on_none_lastrowid_and_exception(
        self, lock
    ) -> None:
        mock_conn = AsyncMock(spec=aiosqlite.Connection)
        mock_conn.execute.return_value = AsyncMock(lastrowid=None)
        store = SqliteWorkoutStorage(mock_conn, lock)
        store._schema_ready = True
        with pytest.raises(
            RuntimeError, match="Failed to get lastrowid after session insert"
        ):
            await store.create_session(_session())
        assert "ROLLBACK" in [c[0][0] for c in mock_conn.execute.call_args_list]

        mock_conn2 = AsyncMock(spec=aiosqlite.Connection)

        async def _fail_ex(query, *args):
            if "workout_exercises" in query:
                raise RuntimeError("exercise insert failed")
            return AsyncMock(lastrowid=1)

        mock_conn2.execute.side_effect = _fail_ex
        store2 = SqliteWorkoutStorage(mock_conn2, lock)
        store2._schema_ready = True
        with pytest.raises(RuntimeError, match="exercise insert failed"):
            await store2.create_session(_session(exercises=[_ex()]))
        assert "ROLLBACK" in [c[0][0] for c in mock_conn2.execute.call_args_list]
