"""Persistent storage for scheduled reminders backed by SQLite."""

from __future__ import annotations

import logging
from typing import Literal
from zoneinfo import ZoneInfoNotFoundError

from pydantic import BaseModel

from blacki.core.storage.base import SqlStorage
from blacki.core.timezone import get_app_timezone, now_utc, utc_iso_seconds

from .recurrence import fixed_clock, next_after_edit

logger = logging.getLogger(__name__)

DUE_REMINDERS_FETCH_LIMIT = 100
_REMINDER_COLS = (
    "id, user_id, message, trigger_time, is_sent, "
    "recurrence_rule, recurrence_text, timezone_name, created_at, private_telegram, "
    "paused, version"
)


class Reminder(BaseModel):
    """A scheduled reminder."""

    id: int | None = None
    user_id: str
    message: str
    trigger_time: str
    is_sent: bool = False
    recurrence_rule: str | None = None
    recurrence_text: str | None = None
    timezone_name: str | None = None
    created_at: str
    # NULL identifies rows written before Telegram origin was recorded.
    private_telegram: bool | None = None
    paused: bool = False
    version: int = 1

    @property
    def occurrence(self) -> str:
        return f"reminder:{self.id}:{self.trigger_time}"

    @property
    def is_recurring(self) -> bool:
        """True when this reminder will be rescheduled after firing."""
        return bool(self.recurrence_rule)


class SqliteReminderStorage(SqlStorage):
    """Storage for reminders using SQLite via aiosqlite."""

    async def _create_tables(self) -> None:
        await self._conn.execute("""
            CREATE TABLE IF NOT EXISTS reminders (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                message TEXT NOT NULL,
                trigger_time TEXT NOT NULL,
                is_sent INTEGER NOT NULL DEFAULT 0,
                recurrence_rule TEXT,
                recurrence_text TEXT,
                timezone_name TEXT,
                created_at TEXT NOT NULL,
                private_telegram INTEGER
            )
        """)
        await self._ensure_columns(
            "reminders",
            {
                "private_telegram": "INTEGER",
                "paused": "INTEGER NOT NULL DEFAULT 0",
                "version": "INTEGER NOT NULL DEFAULT 1",
            },
        )
        await self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_reminders_due "
            "ON reminders (is_sent, trigger_time)"
        )
        await self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_reminders_user_id ON reminders (user_id)"
        )

        await self._conn.execute("""
            CREATE TABLE IF NOT EXISTS reminder_runs (
                occurrence TEXT PRIMARY KEY, reminder_id INTEGER NOT NULL,
                trigger_time TEXT NOT NULL, state TEXT NOT NULL,
                created INTEGER NOT NULL DEFAULT (unixepoch()),
                UNIQUE(reminder_id, trigger_time)
            )
        """)

    async def claim(
        self, reminder: Reminder, next_time: str | None, state: str
    ) -> bool:
        """Advance exactly the selected occurrence before running any tools."""
        async with self._transaction("BEGIN IMMEDIATE"):
            won = await self._execute_write(
                "INSERT OR IGNORE INTO reminder_runs "
                "(occurrence, reminder_id, trigger_time, state) "
                "SELECT ?, id, trigger_time, ? FROM reminders "
                "WHERE id=? AND user_id=? AND trigger_time=? AND is_sent=0 "
                "AND paused=0 AND version=?",
                (
                    reminder.occurrence,
                    state,
                    reminder.id,
                    reminder.user_id,
                    reminder.trigger_time,
                    reminder.version,
                ),
                use_lock=False,
            )
            if won and next_time:
                await self._conn.execute(
                    "UPDATE reminders SET trigger_time=?,version=version+1 WHERE id=?",
                    (next_time, reminder.id),
                )
            return bool(won)

    async def edit_private_schedule(
        self,
        owner: str,
        reminder_id: int,
        version: int,
        action: Literal["pause", "resume", "time"],
        clock: str | None,
    ) -> bool:
        """Edit only the displayed revision, never an in-flight delivery."""
        async with self._transaction("BEGIN IMMEDIATE"):
            row = await self._fetch_one(
                """
                SELECT recurrence_rule, recurrence_text, timezone_name,
                       trigger_time, paused
                FROM reminders r
                WHERE id=? AND user_id=? AND private_telegram=1 AND version=?
                  AND is_sent=0 AND recurrence_rule IS NOT NULL AND NOT EXISTS (
                    SELECT 1 FROM reminder_runs s WHERE s.reminder_id=r.id
                    AND (s.state IN ('running','queued')
                         OR s.trigger_time=r.trigger_time)
                  )
                """,
                (reminder_id, owner, version),
            )
            if row is None:
                return False
            paused = bool(row["paused"])
            rule = str(row["recurrence_rule"])
            description = row["recurrence_text"]
            trigger = row["trigger_time"]
            if action == "time":
                displayed = fixed_clock(rule)
                if not clock or not displayed or displayed == clock:
                    return False
                hour, minute = clock.split(":")
                rule = f"{int(minute)} {int(hour)} {rule.split(' ', 2)[2]}"
                description = f"cron: {rule}"
            elif paused == (action == "pause"):
                return False
            else:
                paused = action == "pause"
            if action != "pause":
                zone = row["timezone_name"] or str(get_app_timezone())
                try:
                    trigger = utc_iso_seconds(next_after_edit(rule, zone, now_utc()))
                except (ValueError, ZoneInfoNotFoundError, OverflowError):
                    return False
            await self._conn.execute(
                "UPDATE reminders SET paused=?,trigger_time=?,recurrence_rule=?,"
                "recurrence_text=?, version=version+1 WHERE id=? AND version=?",
                (paused, trigger, rule, description, reminder_id, version),
            )
            return True

    async def finish_run(self, reminder: Reminder, state: str) -> None:
        await self._execute_write(
            "UPDATE reminder_runs SET state=? WHERE occurrence=? AND state='running'",
            (state, reminder.occurrence),
        )

    async def add_reminder(self, reminder: Reminder) -> int:
        rid = await self._execute(
            """
            INSERT INTO reminders (
                user_id, message, trigger_time, is_sent, recurrence_rule,
                recurrence_text, timezone_name, created_at, private_telegram,
                paused, version
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                reminder.user_id,
                reminder.message,
                reminder.trigger_time,
                int(reminder.is_sent),
                reminder.recurrence_rule,
                reminder.recurrence_text,
                reminder.timezone_name,
                reminder.created_at,
                reminder.private_telegram,
                reminder.paused,
                reminder.version,
            ),
        )
        logger.info(
            "Added reminder %s for user %s at %s (SQLite)",
            rid,
            reminder.user_id,
            reminder.trigger_time,
        )
        return rid

    async def get_due_reminders(self) -> list[Reminder]:
        now = now_utc().isoformat(timespec="seconds")
        rows = await self._fetch_all(
            f"SELECT {_REMINDER_COLS} FROM reminders "  # noqa: S608
            "WHERE trigger_time <= ? AND is_sent = 0 AND paused = 0 AND NOT EXISTS "
            "(SELECT 1 FROM reminder_runs r WHERE r.reminder_id=reminders.id "
            "AND r.trigger_time=reminders.trigger_time) ORDER BY trigger_time "
            "ASC LIMIT ?",
            (now, DUE_REMINDERS_FETCH_LIMIT),
        )
        return [Reminder.model_validate(r) for r in rows]

    async def mark_sent(self, reminder_id: int) -> None:
        await self._execute_write(
            "UPDATE reminders SET is_sent = 1 WHERE id = ?", (reminder_id,)
        )
        logger.info("Marked reminder %s as sent (SQLite)", reminder_id)

    async def reschedule_reminder(
        self, reminder_id: int, next_trigger_time: str
    ) -> None:
        await self._execute_write(
            "UPDATE reminders SET trigger_time = ?, is_sent = 0, "
            "version=version+1 WHERE id = ?",
            (next_trigger_time, reminder_id),
        )
        logger.info(
            "Rescheduled recurring reminder %s for %s (SQLite)",
            reminder_id,
            next_trigger_time,
        )

    async def get_user_reminders(
        self, user_id: str, include_sent: bool = False
    ) -> list[Reminder]:
        sent_filter = (
            ""
            if include_sent
            else (
                " AND is_sent = 0 AND NOT EXISTS (SELECT 1 FROM reminder_runs r "
                "WHERE r.reminder_id=reminders.id AND "
                "r.trigger_time=reminders.trigger_time)"
            )
        )
        rows = await self._fetch_all(
            f"SELECT {_REMINDER_COLS} FROM reminders "  # noqa: S608
            f"WHERE user_id = ?{sent_filter} ORDER BY trigger_time ASC",
            (user_id,),
        )
        return [Reminder.model_validate(r) for r in rows]

    async def delete_reminder(self, reminder_id: int, user_id: str) -> bool:
        deleted = (
            await self._execute_write(
                "DELETE FROM reminders WHERE id = ? AND user_id = ?",
                (reminder_id, user_id),
            )
            > 0
        )
        if deleted:
            logger.info("Deleted reminder %s (SQLite)", reminder_id)
        return deleted


def get_storage() -> SqliteReminderStorage:
    """Return the process-wide singleton ReminderStorage instance."""
    from blacki.container import get_container

    storage = get_container().reminder_storage
    if not storage.is_initialized:
        raise RuntimeError(
            "Reminder storage not initialized. Call storage.initialize() first."
        )
    return storage
