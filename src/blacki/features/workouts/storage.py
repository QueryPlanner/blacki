"""Persistent storage for workout tracking backed by SQLite."""

from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel, Field

from blacki.core.storage.base import SqlStorage

SESSION_TYPES = frozenset(
    {
        "resistance",
        "zone2",
        "vo2",
        "sugarcane",
        "ruck",
        "recovery",
        "rest",
        "mobility",
        "other",
    }
)
COMPLETION_STATUSES = frozenset({"planned", "completed", "partial", "skipped"})


class SetDetail(BaseModel):
    """Details for a single workout set."""

    set_num: int
    weight_kg: float
    reps: int
    is_warmup: bool = False


class WorkoutExercise(BaseModel):
    """An exercise within a workout session."""

    id: int | None = None
    session_id: int | None = None
    exercise_name: str
    sets: list[SetDetail] = Field(default_factory=list)
    exercise_order: int = 0
    notes: str | None = None


class WorkoutSession(BaseModel):
    """A full workout session including exercises."""

    id: int | None = None
    user_id: str
    workout_date: str
    split_name: str
    notes: str | None = None
    created_at: str
    exercises: list[WorkoutExercise] = Field(default_factory=list)
    program_id: int | None = None
    program_version: int | None = None
    cycle_day: int | None = None
    session_type: str = "resistance"
    completion_status: str = "completed"
    metrics: dict[str, Any] = Field(default_factory=dict)


class TrainingProgramDay(BaseModel):
    """One scheduled day in a rotating training program."""

    id: int | None = None
    program_id: int | None = None
    cycle_day: int
    focus: str
    session_type: str
    prescription: str | None = None
    modality: str | None = None
    target_zone: str | None = None
    target_duration_min: int | None = None
    exercises: list[dict[str, Any]] = Field(default_factory=list)
    rules: dict[str, Any] = Field(default_factory=dict)
    notes: str | None = None


class TrainingProgramState(BaseModel):
    """Current pointer for a user's active training program."""

    user_id: str
    program_id: int
    current_cycle_day: int
    current_mesocycle_week: int
    updated_at: str


class TrainingProgram(BaseModel):
    """A rotating training program and its scheduled days."""

    id: int | None = None
    user_id: str
    name: str
    cycle_length_days: int = 14
    mesocycle_length_days: int = 28
    deload_week_interval: int = 5
    starts_on: str
    version: int = 1
    is_active: bool = True
    notes: str | None = None
    created_at: str
    updated_at: str
    days: list[TrainingProgramDay] = Field(default_factory=list)
    state: TrainingProgramState | None = None


class TrainingMetric(BaseModel):
    """A user training metric measurement, stored as history."""

    id: int | None = None
    user_id: str
    metric_name: str
    value: float
    unit: str
    recorded_at: str
    notes: str | None = None


_WORKOUT_SESSION_MIGRATIONS = {
    "program_id": "INTEGER",
    "program_version": "INTEGER",
    "cycle_day": "INTEGER",
    "session_type": "TEXT NOT NULL DEFAULT 'resistance'",
    "completion_status": "TEXT NOT NULL DEFAULT 'completed'",
    "metrics": "TEXT NOT NULL DEFAULT '{}'",
}

_SCHEMA_DDL = (
    """CREATE TABLE IF NOT EXISTS workout_sessions (
        id INTEGER PRIMARY KEY AUTOINCREMENT, user_id TEXT NOT NULL,
        workout_date TEXT NOT NULL, split_name TEXT NOT NULL, notes TEXT,
        created_at TEXT NOT NULL, program_id INTEGER, program_version INTEGER,
        cycle_day INTEGER, session_type TEXT NOT NULL DEFAULT 'resistance',
        completion_status TEXT NOT NULL DEFAULT 'completed',
        metrics TEXT NOT NULL DEFAULT '{}')""",
    """CREATE TABLE IF NOT EXISTS workout_exercises (
        id INTEGER PRIMARY KEY AUTOINCREMENT, session_id INTEGER NOT NULL,
        exercise_name TEXT NOT NULL, sets TEXT NOT NULL,
        exercise_order INTEGER NOT NULL DEFAULT 0, notes TEXT,
        FOREIGN KEY (session_id) REFERENCES workout_sessions(id) ON DELETE CASCADE)""",
    "CREATE INDEX IF NOT EXISTS idx_workout_exercises_session "
    "ON workout_exercises (session_id)",
    """CREATE TABLE IF NOT EXISTS training_programs (
        id INTEGER PRIMARY KEY AUTOINCREMENT, user_id TEXT NOT NULL, name TEXT NOT NULL,
        cycle_length_days INTEGER NOT NULL, mesocycle_length_days INTEGER NOT NULL,
        deload_week_interval INTEGER NOT NULL, starts_on TEXT NOT NULL,
        version INTEGER NOT NULL, is_active INTEGER NOT NULL DEFAULT 1, notes TEXT,
        created_at TEXT NOT NULL, updated_at TEXT NOT NULL)""",
    "CREATE INDEX IF NOT EXISTS idx_training_programs_user_active "
    "ON training_programs (user_id, is_active, version DESC)",
    """CREATE TABLE IF NOT EXISTS training_program_days (
        id INTEGER PRIMARY KEY AUTOINCREMENT, program_id INTEGER NOT NULL,
        cycle_day INTEGER NOT NULL, focus TEXT NOT NULL, session_type TEXT NOT NULL,
        prescription TEXT, modality TEXT, target_zone TEXT, target_duration_min INTEGER,
        exercises TEXT NOT NULL DEFAULT '[]', rules TEXT NOT NULL DEFAULT '{}',
        notes TEXT, UNIQUE(program_id, cycle_day),
        FOREIGN KEY (program_id) REFERENCES training_programs(id) ON DELETE CASCADE)""",
    "CREATE INDEX IF NOT EXISTS idx_training_program_days_program_cycle "
    "ON training_program_days (program_id, cycle_day)",
    """CREATE TABLE IF NOT EXISTS training_program_state (
        user_id TEXT PRIMARY KEY, program_id INTEGER NOT NULL,
        current_cycle_day INTEGER NOT NULL, current_mesocycle_week INTEGER NOT NULL,
        updated_at TEXT NOT NULL,
        FOREIGN KEY (program_id) REFERENCES training_programs(id) ON DELETE CASCADE)""",
    """CREATE TABLE IF NOT EXISTS training_metrics (
        id INTEGER PRIMARY KEY AUTOINCREMENT, user_id TEXT NOT NULL,
        metric_name TEXT NOT NULL, value REAL NOT NULL, unit TEXT NOT NULL,
        recorded_at TEXT NOT NULL, notes TEXT)""",
    "CREATE INDEX IF NOT EXISTS idx_training_metrics_user_name_time "
    "ON training_metrics (user_id, metric_name, recorded_at DESC)",
)

_SESSION_INDEX_DDL = (
    "CREATE INDEX IF NOT EXISTS idx_workout_sessions_user_date "
    "ON workout_sessions (user_id, workout_date DESC)",
    "CREATE INDEX IF NOT EXISTS idx_workout_sessions_user_split "
    "ON workout_sessions (user_id, split_name)",
    "CREATE INDEX IF NOT EXISTS idx_workout_sessions_user_cycle "
    "ON workout_sessions (user_id, cycle_day, session_type)",
)

_INSERT_EXERCISE_SQL = """
    INSERT INTO workout_exercises
        (session_id, exercise_name, sets, exercise_order, notes)
    VALUES (?, ?, ?, ?, ?)
"""


class SqliteWorkoutStorage(SqlStorage):
    """Storage for workout tracking using SQLite via aiosqlite."""

    async def _create_tables(self) -> None:
        await self._conn.execute(_SCHEMA_DDL[0])
        await self._ensure_columns("workout_sessions", _WORKOUT_SESSION_MIGRATIONS)
        for ddl in (*_SESSION_INDEX_DDL, *_SCHEMA_DDL[1:]):
            await self._conn.execute(ddl)

    async def create_session(self, session: WorkoutSession) -> int:
        """Create session row + all exercises atomically."""
        async with self._transaction():
            cursor = await self._conn.execute(
                """
                INSERT INTO workout_sessions
                    (user_id, workout_date, split_name, notes, created_at,
                     program_id, program_version, cycle_day, session_type,
                     completion_status, metrics)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session.user_id,
                    session.workout_date,
                    session.split_name,
                    session.notes,
                    session.created_at,
                    session.program_id,
                    session.program_version,
                    session.cycle_day,
                    session.session_type,
                    session.completion_status,
                    json.dumps(session.metrics),
                ),
            )
            sid = cursor.lastrowid
            if sid is None:
                raise RuntimeError("Failed to get lastrowid after session insert")

            for exercise in session.exercises:
                await self._conn.execute(
                    _INSERT_EXERCISE_SQL, _exercise_params(sid, exercise)
                )
        return sid

    async def add_exercise(self, session_id: int, exercise: WorkoutExercise) -> int:
        """Add one exercise to an existing session."""
        return await self._execute(
            _INSERT_EXERCISE_SQL, _exercise_params(session_id, exercise)
        )

    async def get_session(self, session_id: int, user_id: str) -> WorkoutSession | None:
        """Get full session with exercises."""
        row = await self._fetch_one(
            "SELECT * FROM workout_sessions WHERE id = ? AND user_id = ?",
            (session_id, user_id),
        )
        if not row:
            return None

        session = self._row_to_session(row)
        ex_rows = await self._fetch_all(
            "SELECT * FROM workout_exercises WHERE session_id = ? "
            "ORDER BY exercise_order ASC, id ASC",
            (session_id,),
        )
        session.exercises = [self._row_to_exercise(r) for r in ex_rows]
        return session

    async def get_latest_split_session(
        self, user_id: str, split_name: str
    ) -> WorkoutSession | None:
        """Returns the most recent session for a given split."""
        row = await self._fetch_one(
            """
            SELECT id FROM workout_sessions
            WHERE user_id = ? AND split_name = ?
            ORDER BY workout_date DESC, created_at DESC LIMIT 1
            """,
            (user_id, split_name),
        )
        return await self.get_session(row["id"], user_id) if row else None

    async def create_training_program(
        self,
        program: TrainingProgram,
        current_cycle_day: int,
        current_mesocycle_week: int,
    ) -> int:
        """Create a new active training program and its cycle pointer."""
        version_row = await self._fetch_one(
            "SELECT COALESCE(MAX(version), 0) + 1 AS next_version "
            "FROM training_programs WHERE user_id = ?",
            (program.user_id,),
        )
        version = int(version_row["next_version"]) if version_row else 1

        async with self._transaction():
            await self._conn.execute(
                "UPDATE training_programs SET is_active = 0, updated_at = ? "
                "WHERE user_id = ?",
                (program.updated_at, program.user_id),
            )
            cursor = await self._conn.execute(
                """
                INSERT INTO training_programs
                    (user_id, name, cycle_length_days, mesocycle_length_days,
                     deload_week_interval, starts_on, version, is_active,
                     notes, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?)
                """,
                (
                    program.user_id,
                    program.name,
                    program.cycle_length_days,
                    program.mesocycle_length_days,
                    program.deload_week_interval,
                    program.starts_on,
                    version,
                    program.notes,
                    program.created_at,
                    program.updated_at,
                ),
            )
            program_id = cursor.lastrowid
            if program_id is None:
                raise RuntimeError("Failed to get lastrowid after program insert")

            for day in program.days:
                await self._conn.execute(
                    """
                    INSERT INTO training_program_days
                        (program_id, cycle_day, focus, session_type, prescription,
                         modality, target_zone, target_duration_min,
                         exercises, rules, notes)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        program_id,
                        day.cycle_day,
                        day.focus,
                        day.session_type,
                        day.prescription,
                        day.modality,
                        day.target_zone,
                        day.target_duration_min,
                        json.dumps(day.exercises),
                        json.dumps(day.rules),
                        day.notes,
                    ),
                )

            await self._conn.execute(
                """
                INSERT INTO training_program_state
                    (user_id, program_id, current_cycle_day,
                     current_mesocycle_week, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(user_id) DO UPDATE SET
                    program_id = excluded.program_id,
                    current_cycle_day = excluded.current_cycle_day,
                    current_mesocycle_week = excluded.current_mesocycle_week,
                    updated_at = excluded.updated_at
                """,
                (
                    program.user_id,
                    program_id,
                    current_cycle_day,
                    current_mesocycle_week,
                    program.updated_at,
                ),
            )
        return int(program_id)

    async def get_active_training_program(self, user_id: str) -> TrainingProgram | None:
        """Return the active training program with days and state."""
        row = await self._fetch_one(
            """
            SELECT * FROM training_programs
            WHERE user_id = ? AND is_active = 1
            ORDER BY version DESC, id DESC LIMIT 1
            """,
            (user_id,),
        )
        if row is None:
            return None

        program_id = int(row["id"])
        program = self._row_to_training_program(row)
        day_rows = await self._fetch_all(
            "SELECT * FROM training_program_days WHERE program_id = ? "
            "ORDER BY cycle_day ASC",
            (program_id,),
        )
        program.days = [self._row_to_training_program_day(r) for r in day_rows]
        program.state = await self.get_training_state(user_id)
        return program

    async def get_training_state(self, user_id: str) -> TrainingProgramState | None:
        """Return the current training cycle pointer for a user."""
        row = await self._fetch_one(
            "SELECT * FROM training_program_state WHERE user_id = ?", (user_id,)
        )
        return TrainingProgramState.model_validate(row) if row else None

    async def advance_training_state(
        self, user_id: str, days: int, updated_at: str
    ) -> TrainingProgramState | None:
        """Advance the active program pointer by a number of calendar days."""
        async with self._lock:
            program = await self.get_active_training_program(user_id)
            if program is None or program.state is None or program.id is None:
                return None

            current_day = program.state.current_cycle_day
            current_week = program.state.current_mesocycle_week
            for _ in range(days):
                if current_day % 7 == 0:
                    current_week = (
                        current_week + 1
                        if current_week < program.deload_week_interval
                        else 1
                    )
                current_day = (
                    current_day + 1 if current_day < program.cycle_length_days else 1
                )

            await self._conn.execute(
                """
                UPDATE training_program_state
                SET current_cycle_day = ?, current_mesocycle_week = ?, updated_at = ?
                WHERE user_id = ?
                """,
                (current_day, current_week, updated_at, user_id),
            )
            return TrainingProgramState(
                user_id=user_id,
                program_id=program.id,
                current_cycle_day=current_day,
                current_mesocycle_week=current_week,
                updated_at=updated_at,
            )

    async def get_training_history(
        self,
        user_id: str,
        cycle_day: int | None = None,
        session_type: str | None = None,
        exercise_name: str | None = None,
        limit: int = 8,
    ) -> list[WorkoutSession]:
        """Return comparable training sessions by cycle day, type, or exercise."""
        limit = min(max(limit, 1), 20)
        joins = ""
        where = ["s.user_id = ?"]
        values: list[Any] = [user_id]
        if exercise_name:
            joins = "JOIN workout_exercises e ON e.session_id = s.id"
            where.append("e.exercise_name = ?")
            values.append(exercise_name.lower())
        if cycle_day is not None:
            where.append("s.cycle_day = ?")
            values.append(cycle_day)
        if session_type is not None:
            where.append("s.session_type = ?")
            values.append(session_type)

        values.append(limit)
        query = f"""
            SELECT DISTINCT s.* FROM workout_sessions s {joins}
            WHERE {" AND ".join(where)}
            ORDER BY s.workout_date DESC, s.created_at DESC LIMIT ?
        """  # noqa: S608
        rows = await self._fetch_all(query, tuple(values))
        if not rows:
            return []

        sessions = [self._row_to_session(row) for row in rows]
        by_id = {
            int(row["id"]): session for row, session in zip(rows, sessions, strict=True)
        }
        placeholders = ", ".join("?" for _ in by_id)
        ex_sql = (
            f"SELECT * FROM workout_exercises WHERE session_id IN ({placeholders}) "  # noqa: S608
            "ORDER BY exercise_order ASC, id ASC"
        )
        ex_rows = await self._fetch_all(ex_sql, tuple(by_id))
        for r in ex_rows:
            by_id[int(r["session_id"])].exercises.append(self._row_to_exercise(r))
        return sessions

    async def add_training_metrics(self, metrics: list[TrainingMetric]) -> list[int]:
        """Insert metric history rows and return their IDs."""
        ids = []
        async with self._lock:
            for m in metrics:
                cursor = await self._conn.execute(
                    """
                    INSERT INTO training_metrics
                        (user_id, metric_name, value, unit, recorded_at, notes)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (m.user_id, m.metric_name, m.value, m.unit, m.recorded_at, m.notes),
                )
                if cursor.lastrowid is None:
                    raise RuntimeError("Failed to get lastrowid after metric insert")
                ids.append(cursor.lastrowid)
        return ids

    async def get_latest_training_metrics(
        self, user_id: str, metric_names: list[str] | None = None
    ) -> list[TrainingMetric]:
        """Return the latest row for each requested metric name."""
        values: list[Any] = [user_id]
        where = "WHERE user_id = ?"
        if metric_names:
            placeholders = ", ".join("?" for _ in metric_names)
            where = f"{where} AND metric_name IN ({placeholders})"
            values.extend(metric_names)

        rows = await self._fetch_all(
            f"""
            WITH ranked_metrics AS (
                SELECT *, ROW_NUMBER() OVER (
                    PARTITION BY metric_name ORDER BY recorded_at DESC, id DESC
                ) AS rn
                FROM training_metrics {where}
            )
            SELECT * FROM ranked_metrics WHERE rn = 1 ORDER BY metric_name ASC
            """,  # noqa: S608
            tuple(values),
        )
        return [TrainingMetric.model_validate(row) for row in rows]

    async def delete_session(self, session_id: int, user_id: str) -> bool:
        """Cascades to exercises."""
        return (
            await self._execute_write(
                "DELETE FROM workout_sessions WHERE id = ? AND user_id = ?",
                (session_id, user_id),
            )
            > 0
        )

    def _row_to_session(self, row: dict[str, Any]) -> WorkoutSession:
        return WorkoutSession.model_validate(
            {
                **row,
                "workout_date": str(row["workout_date"]),
                "session_type": row.get("session_type") or "resistance",
                "completion_status": row.get("completion_status") or "completed",
                "metrics": _decode_json(row.get("metrics") or "{}"),
            }
        )

    def _row_to_exercise(self, row: dict[str, Any]) -> WorkoutExercise:
        return WorkoutExercise.model_validate(
            {**row, "sets": _decode_json(row["sets"])}
        )

    def _row_to_training_program(self, row: dict[str, Any]) -> TrainingProgram:
        return TrainingProgram.model_validate(
            {**row, "starts_on": str(row["starts_on"])}
        )

    def _row_to_training_program_day(self, row: dict[str, Any]) -> TrainingProgramDay:
        return TrainingProgramDay.model_validate(
            {
                **row,
                "exercises": _decode_json(row.get("exercises") or "[]"),
                "rules": _decode_json(row.get("rules") or "{}"),
            }
        )


def _exercise_params(
    session_id: int, exercise: WorkoutExercise
) -> tuple[int, str, str, int, str | None]:
    return (
        session_id,
        exercise.exercise_name,
        json.dumps([s.model_dump() for s in exercise.sets]),
        exercise.exercise_order,
        exercise.notes,
    )


def _decode_json(value: Any) -> Any:
    """Decode a JSON column unless the driver already returned a value."""
    return json.loads(value) if isinstance(value, str) else value


def get_storage() -> SqliteWorkoutStorage:
    """Return the process-wide singleton SqliteWorkoutStorage instance."""
    from blacki.container import get_container

    storage = get_container().workout_storage
    if not storage.is_initialized:
        raise RuntimeError(
            "Workout storage not initialized. Call storage.initialize() first."
        )
    return storage
