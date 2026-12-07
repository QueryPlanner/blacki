# mypy: disable-error-code="no-untyped-def"
"""Unit tests for calorie storage."""

import asyncio
from typing import Any

import aiosqlite
import pytest

from blacki.container import reset_container_for_tests, set_container_from_connection
from blacki.features.meals.storage import (
    CalorieEntry,
    SqliteCalorieStorage,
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
    store = SqliteCalorieStorage(conn, lock)
    await store.initialize()
    yield store
    await store.close()


def _entry(**kwargs: Any) -> CalorieEntry:
    return CalorieEntry(
        **{
            "user_id": "user1",
            "description": "apple",
            "calories": 100,
            "logged_at": "2026-04-26T10:00:00",
            "logged_date": "2026-04-26",
            **kwargs,
        }
    )


class TestSqliteCalorieStorage:
    async def test_schema_and_backfill_guards(self, conn, lock, storage) -> None:
        assert storage.is_initialized is True
        cur = await conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='calorie_logs'"
        )
        assert await cur.fetchone() is not None
        assert await storage.health_backfill_high_water("telegram-chat--100") == 0
        assert await storage.health_backfill_batch(
            "telegram-chat--100", after_id=0, through_id=10, limit=50
        ) == ([], None)
        assert await storage.health_backfill_batch(
            "telegram-chat-42", after_id=0, through_id=10, limit=50
        ) == ([], None)

    async def test_crud_summaries_isolation_and_updates(self, storage) -> None:
        empty = await storage.get_daily_summary("user1", "2026-04-26")
        assert (empty.entry_count, empty.total_calories) == (0, 0)

        id1 = await storage.add_entry(
            _entry(description="apple", calories=100, carbs_g=25.0, meal_type="snack")
        )
        await storage.add_entry(
            _entry(
                description="egg",
                calories=70,
                protein_g=6.0,
                fat_g=5.0,
                meal_type="breakfast",
                logged_at="2026-04-26T11:00:00",
            )
        )
        await storage.add_entry(
            _entry(user_id="user2", description="banana", calories=150)
        )

        s1 = await storage.get_daily_summary("user1", "2026-04-26")
        assert (
            s1.entry_count,
            s1.total_calories,
            s1.total_protein_g,
            s1.total_carbs_g,
            s1.total_fat_g,
        ) == (2, 170, 6.0, 25.0, 5.0)
        assert (
            await storage.get_daily_summary("user2", "2026-04-26")
        ).total_calories == 150

        assert await storage.update_entry(id1, "user1") is False
        assert await storage.update_entry(id1, "user2", calories=200) is False
        assert (
            await storage.update_entry(id1, "user1", calories=200, meal_type="lunch")
            is True
        )
        with pytest.raises(ValueError, match="Column 'bogus' is not allowed"):
            await storage.update_entry(id1, "user1", bogus="value")

        assert await storage.delete_entry(id1, "user2") is False
        assert await storage.delete_entry(999, "user1") is False
        assert await storage.delete_entry(id1, "user1") is True
        assert (await storage.get_daily_summary("user1", "2026-04-26")).entry_count == 1

    async def test_date_range_summary_and_get_storage(
        self, conn, lock, storage
    ) -> None:
        for day in range(20, 27):
            await storage.add_entry(
                _entry(
                    description=f"food {day}",
                    calories=500 + day,
                    protein_g=20.0 + day,
                    logged_at=f"2026-04-{day:02d}T10:00:00",
                    logged_date=f"2026-04-{day:02d}",
                )
            )
        summaries = await storage.get_date_range_summary(
            "user1", "2026-04-20", "2026-04-26"
        )
        assert len(summaries) == 7 and (
            summaries[0].date,
            summaries[0].total_calories,
        ) == (
            "2026-04-26",
            526,
        )

        container = set_container_from_connection(conn, lock)
        try:
            with pytest.raises(RuntimeError, match="Calorie storage not initialized"):
                get_storage()
            await container.calorie_storage.initialize()
            assert get_storage() is container.calorie_storage
        finally:
            reset_container_for_tests()
