"""Persistent storage for calorie tracking backed by SQLite."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel

from blacki.core.identity import (
    health_user_id_for_telegram_user,
    is_private_health_user_id,
)
from blacki.core.storage.base import SqlStorage

_ALLOWED_UPDATE_COLUMNS = frozenset(
    {
        "description",
        "calories",
        "protein_g",
        "carbs_g",
        "fat_g",
        "meal_type",
        "logged_at",
        "logged_date",
    }
)


class CalorieEntry(BaseModel):
    """A single calorie log entry."""

    id: int | None = None
    user_id: str
    description: str
    calories: int
    protein_g: float | None = None
    carbs_g: float | None = None
    fat_g: float | None = None
    meal_type: str | None = None
    logged_at: str
    logged_date: str


class DailySummary(BaseModel):
    """Summary of calorie intake for a specific date."""

    date: str
    total_calories: int = 0
    total_protein_g: float | None = None
    total_carbs_g: float | None = None
    total_fat_g: float | None = None
    entry_count: int = 0
    entries: list[CalorieEntry] = []


class SqliteCalorieStorage(SqlStorage):
    """Storage for calorie tracking using SQLite via aiosqlite."""

    async def _create_tables(self) -> None:
        await self._conn.execute("""
            CREATE TABLE IF NOT EXISTS calorie_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                description TEXT NOT NULL,
                calories INTEGER NOT NULL,
                protein_g REAL,
                carbs_g REAL,
                fat_g REAL,
                meal_type TEXT,
                logged_at TEXT NOT NULL,
                logged_date TEXT NOT NULL
            )
        """)
        await self._conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_calorie_logs_user_date
                ON calorie_logs (user_id, logged_date)
        """)

    async def get_entry(self, entry_id: int, user_id: str) -> CalorieEntry | None:
        """Fetch one calorie entry scoped to its owner."""
        row = await self._fetch_one(
            "SELECT * FROM calorie_logs WHERE id = ? AND user_id = ?",
            (entry_id, user_id),
        )
        return self._row_to_entry(row) if row else None

    async def add_entry(self, entry: CalorieEntry, *, use_lock: bool = True) -> int:
        """Insert a calorie entry and return its new row ID."""
        return await self._execute(
            """
            INSERT INTO calorie_logs
                (user_id, description, calories, protein_g, carbs_g, fat_g,
                 meal_type, logged_at, logged_date)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                entry.user_id,
                entry.description,
                entry.calories,
                entry.protein_g,
                entry.carbs_g,
                entry.fat_g,
                entry.meal_type,
                entry.logged_at,
                entry.logged_date,
            ),
            use_lock=use_lock,
        )

    async def health_backfill_high_water(self, health_user_id: str) -> int:
        """Return the current meal ID high-water mark for one private chat."""
        if not is_private_health_user_id(health_user_id):
            return 0
        row = await self._fetch_one(
            """
            SELECT MAX(id) AS high_water_meal_id
            FROM calorie_logs
            WHERE user_id = ? OR user_id LIKE ?
            """,
            (health_user_id, f"{health_user_id}-thread-%"),
        )
        return (
            int(row["high_water_meal_id"])
            if row is not None and row["high_water_meal_id"] is not None
            else 0
        )

    async def health_backfill_batch(
        self,
        health_user_id: str,
        *,
        after_id: int,
        through_id: int,
        limit: int,
    ) -> tuple[list[CalorieEntry], int | None]:
        """Return valid private-chat meals and the raw cursor for a batch."""
        if not is_private_health_user_id(health_user_id):
            return [], None
        rows = await self._fetch_all(
            """
            SELECT * FROM calorie_logs
            WHERE (user_id = ? OR user_id LIKE ?)
              AND id > ? AND id <= ?
            ORDER BY id ASC LIMIT ?
            """,
            (health_user_id, f"{health_user_id}-thread-%", after_id, through_id, limit),
        )
        if not rows:
            return [], None
        entries = [
            self._row_to_entry(row)
            for row in rows
            if health_user_id_for_telegram_user(str(row["user_id"])) == health_user_id
        ]
        return entries, max(int(row["id"]) for row in rows)

    async def get_daily_summary(self, user_id: str, date_str: str) -> DailySummary:
        """Get summary and entries for a specific day."""
        rows = await self._fetch_all(
            """
            SELECT * FROM calorie_logs
            WHERE user_id = ? AND logged_date = ?
            ORDER BY logged_at ASC
            """,
            (user_id, date_str),
        )
        entries = [self._row_to_entry(r) for r in rows]
        return DailySummary(
            date=date_str,
            total_calories=sum(e.calories for e in entries),
            total_protein_g=_sum_known([e.protein_g for e in entries]),
            total_carbs_g=_sum_known([e.carbs_g for e in entries]),
            total_fat_g=_sum_known([e.fat_g for e in entries]),
            entry_count=len(entries),
            entries=entries,
        )

    async def get_date_range_summary(
        self, user_id: str, start_date: str, end_date: str
    ) -> list[DailySummary]:
        """Get summaries for a date range, capped at 30 days (no individual entries)."""
        rows = await self._fetch_all(
            """
            SELECT
                logged_date AS date,
                COUNT(*) AS entry_count,
                COALESCE(SUM(calories), 0) AS total_calories,
                SUM(protein_g) AS total_protein_g,
                SUM(carbs_g) AS total_carbs_g,
                SUM(fat_g) AS total_fat_g
            FROM calorie_logs
            WHERE user_id = ? AND logged_date >= ? AND logged_date <= ?
            GROUP BY logged_date
            ORDER BY logged_date DESC
            LIMIT 30
            """,
            (user_id, start_date, end_date),
        )
        return [
            DailySummary.model_validate({**r, "date": str(r["date"])}) for r in rows
        ]

    async def update_entry(
        self,
        entry_id: int,
        user_id: str,
        *,
        use_lock: bool = True,
        **fields: Any,
    ) -> bool:
        """Update a specific calorie entry."""
        if not fields:
            return False

        for key in fields:
            if key not in _ALLOWED_UPDATE_COLUMNS:
                raise ValueError(
                    f"Column '{key}' is not allowed in calorie_logs UPDATE"
                )
        updates_str = ", ".join(f"{key} = ?" for key in fields)
        query = f"UPDATE calorie_logs SET {updates_str} WHERE id = ? AND user_id = ?"  # noqa: S608
        return (
            await self._execute_write(
                query, (*fields.values(), entry_id, user_id), use_lock=use_lock
            )
            > 0
        )

    async def delete_entry(
        self, entry_id: int, user_id: str, *, use_lock: bool = True
    ) -> bool:
        """Delete a calorie entry."""
        return (
            await self._execute_write(
                "DELETE FROM calorie_logs WHERE id = ? AND user_id = ?",
                (entry_id, user_id),
                use_lock=use_lock,
            )
            > 0
        )

    def _row_to_entry(self, row: dict[str, Any]) -> CalorieEntry:
        return CalorieEntry.model_validate(
            {**row, "logged_date": str(row["logged_date"])}
        )


def get_storage() -> SqliteCalorieStorage:
    """Return the process-wide singleton SqliteCalorieStorage instance."""
    from blacki.container import get_container

    storage = get_container().calorie_storage
    if not storage.is_initialized:
        raise RuntimeError(
            "Calorie storage not initialized. Call storage.initialize() first."
        )
    return storage


def _sum_known(values: list[float | None]) -> float | None:
    """Sum the known values, or return None when every value is unknown."""
    known = [value for value in values if value is not None]
    return sum(known) if known else None
