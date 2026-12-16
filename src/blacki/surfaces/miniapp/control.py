"""Private, on-demand Telegram activity. Never a model-visible page source."""

from __future__ import annotations

import re
from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from blacki.container import AppContainer
from blacki.core.timezone import get_app_timezone
from blacki.features.reminders.recurrence import fixed_clock
from blacki.surfaces.telegram.tasks import HELP, STALE, Owner, Tasks

from .sources import MiniAppUser

_WEEK = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
_CUSTOM = "Custom schedule"


def _cadence(rule: str, clock: str | None) -> str:
    """Describe only unambiguous calendar rules supported by our scheduler."""
    if clock is None:
        return _CUSTOM
    _, _, day, month, weekday = rule.lower().split()
    if month != "*":
        return _CUSTOM
    if day != "*":
        if weekday != "*" or not re.fullmatch(r"0?[1-9]|[12][0-9]|3[01]", day):
            return _CUSTOM
        number = int(day)
        ends = {1: "st", 2: "nd", 3: "rd"}
        suffix = "th" if 11 <= number <= 13 else ends.get(number % 10, "th")
        return f"Monthly on the {number}{suffix}"
    if weekday == "*":
        return "Daily"
    # APScheduler weekday numbers start at Monday (0), not Sunday.
    weekdays = {name[:3].lower(): index for index, name in enumerate(_WEEK)}
    weekdays.update({str(i): i for i in range(7)})
    selected: set[int] = set()
    for part in weekday.split(","):
        first, separator, last = part.partition("-")
        start = weekdays.get(first)
        end = weekdays.get(last) if separator else start
        if start is None or end is None or end < start:
            return _CUSTOM
        selected.update(range(start, end + 1))
    if len(selected) == 7:
        return "Daily"
    if selected == set(range(5)):
        return "Weekdays"
    if selected == {5, 6}:
        return "Weekends"
    if len(selected) == 1:
        return "Every " + _WEEK[next(iter(selected))]
    return ", ".join(_WEEK[i][:3] for i in sorted(selected))


class ControlChange(BaseModel):
    """A direct, confirmed tap. No arbitrary commands or scope arguments."""

    model_config = ConfigDict(strict=True, extra="forbid")

    target: Literal["task", "reminder"]
    action: Literal["pause", "resume", "time"]
    id: int = Field(ge=1, le=999_999_999_999_999)
    version: int = Field(ge=1, le=999_999_999_999_999)
    confirmed: bool
    clock: str | None = Field(default=None, pattern=r"^([01][0-9]|2[0-3]):[0-5][0-9]$")

    @model_validator(mode="after")
    def validate_change(self) -> Self:
        if not self.confirmed:
            raise ValueError("Confirm this change first")
        if self.action == "time":
            if self.target != "reminder" or self.clock is None:
                raise ValueError("Choose a reminder and a time")
        elif self.clock is not None:
            raise ValueError("Only a time change takes a clock")
        return self


async def change_control(
    container: AppContainer, user: MiniAppUser, bot_id: str, change: ControlChange
) -> bool:
    """Apply the same private-chat scope and state transitions as Telegram."""
    if change.target == "reminder":
        return await container.reminder_storage.edit_private_schedule(
            user.chat_user_id, change.id, change.version, change.action, change.clock
        )
    tasks = Tasks(container.conn, container.lock)
    result = await tasks.command(
        Owner(bot_id, user.telegram_user_id),
        f"/task {change.action} {change.id} v{change.version}",
    )
    return result not in {HELP, STALE}


async def control_snapshot(
    container: AppContainer, user: MiniAppUser, bot_id: str
) -> dict[str, Any]:
    """Read a bounded snapshot of the main private chat, excluding all topics.

    Telegram's Mini App signature authenticates an individual, not a topic.
    Do not look up legacy reminders by chat name alone, read ADK transcripts,
    mark private skills as previewed or expose outgoing message bodies.
    """
    owner = Owner(bot_id, user.telegram_user_id)

    async def rows(sql: str, *args: str | int) -> list[dict[str, Any]]:
        async with container.conn.execute(sql, args) as cursor:
            return [dict(row) for row in await cursor.fetchall()]

    # The scheduler and task manager share this connection and lock. Never
    # read their in-flight, potentially uncommitted multi-statement changes.
    async with container.lock:
        tasks = await rows(
            """
            SELECT t.id,t.version,t.status,t.goal,t.result,t.step,t.decision,
                   w.due,w.deadline,w.attempts,w.budget
            FROM private_tasks t LEFT JOIN price_watches w ON w.task=t.id
            WHERE t.bot=? AND t.chat=? AND t.topic=?
              AND t.status IN ('active','blocked','paused','expired','exhausted')
            ORDER BY (t.status='blocked' OR t.decision!='') DESC,
                     t.status='active' DESC, t.updated DESC, t.id DESC
            LIMIT 30
            """,
            *owner.key,
        )
        skills = await rows(
            """
            SELECT source,version,kind,minutes,checks FROM private_procedures
            WHERE bot=? AND chat=? AND topic=? AND state='pending'
            ORDER BY source DESC LIMIT 20
            """,
            *owner.key,
        )
        reminders = await rows(
            """
            SELECT id,message,trigger_time,timezone_name,recurrence_rule,paused,version
            FROM reminders r
            WHERE user_id=? AND private_telegram=1 AND is_sent=0
              AND recurrence_rule IS NOT NULL
              AND NOT EXISTS (
                SELECT 1 FROM reminder_runs s
                WHERE s.reminder_id=r.id AND s.trigger_time=r.trigger_time
              )
            ORDER BY trigger_time,id LIMIT 30
            """,
            user.chat_user_id,
        )
        for reminder in reminders:
            rule = reminder.pop("recurrence_rule")
            reminder["clock"] = fixed_clock(rule)
            reminder["recurrence_text"] = _cadence(rule, reminder["clock"])
            if reminder["recurrence_text"] == _CUSTOM:
                reminder["custom_rule"] = rule
            reminder["timezone_name"] = reminder["timezone_name"] or str(
                get_app_timezone()
            )
            reminder["paused"] = bool(reminder["paused"])
            if reminder["paused"]:
                reminder["trigger_time"] = None
        failures = await rows(
            """
            SELECT r.id,r.message,s.trigger_time,s.state
            FROM reminders r JOIN reminder_runs s ON s.reminder_id=r.id
            WHERE r.user_id=? AND r.private_telegram=1
              AND s.state IN (
                'failed','unknown','uncertain','expired','exhausted','denied'
              )
              AND s.created >= unixepoch()-604800
            ORDER BY s.created DESC,s.trigger_time DESC LIMIT 20
            """,
            user.chat_user_id,
        )
        deliveries = await rows(
            """
            SELECT state,COUNT(*) AS total FROM telegram_outbox
            WHERE bot=? AND chat=? AND COALESCE(topic,0)=?
              AND event NOT LIKE 'reminder:%'
              AND state IN ('failed','unknown','expired','exhausted','denied')
            GROUP BY state
            """,
            *owner.key,
        )
    return {
        "tasks": tasks,
        "skills": skills,
        "reminders": reminders,
        "failures": failures,
        "deliveries": deliveries,
    }
