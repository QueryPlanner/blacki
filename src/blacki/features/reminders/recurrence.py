"""Helpers for recurring reminder schedules and cron validation."""

import re
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

from apscheduler.triggers.cron import CronTrigger

from blacki.core.timezone import now_utc


@dataclass(frozen=True)
class RecurringSchedule:
    """Declarative recurring schedule metadata (cron + timezone)."""

    cron_expression: str
    description: str
    timezone_name: str


def fixed_clock(rule: str) -> str | None:
    """Only offer a clock editor when a rule fires at one specific daily time."""
    match = re.fullmatch(r"([0-5]?[0-9]) ([01]?[0-9]|2[0-3]) \S+ \S+ \S+", rule)
    if not match:
        return None
    return f"{int(match[2]):02d}:{int(match[1]):02d}"


def next_after_edit(rule: str, zone: str, now: datetime) -> datetime:
    """Skip missed runs. Reject an ambiguous or nonexistent next wall time."""
    upcoming = get_next_trigger_time(rule, zone, now + timedelta(microseconds=1))
    local = upcoming.astimezone(ZoneInfo(zone))
    clock = fixed_clock(rule)
    if (
        upcoming <= now
        or local.replace(fold=0).utcoffset() != local.replace(fold=1).utcoffset()
        or (clock and local.strftime("%H:%M") != clock)
    ):
        raise ValueError("Schedule has no unambiguous next time")
    return upcoming


def validate_cron_expression(cron_expression: str, timezone_name: str) -> str:
    """Validate a five-field cron expression and return the normalized text."""
    normalized_expression = " ".join(cron_expression.split())
    CronTrigger.from_crontab(
        normalized_expression,
        timezone=ZoneInfo(timezone_name),
    )
    return normalized_expression


def get_next_trigger_time(
    cron_expression: str,
    timezone_name: str,
    reference_time: datetime | None = None,
) -> datetime:
    """Return the next UTC fire time strictly after the reference instant."""
    normalized_expression = validate_cron_expression(cron_expression, timezone_name)
    utc_reference_time = reference_time or now_utc()
    if utc_reference_time.tzinfo is None:
        utc_reference_time = utc_reference_time.replace(tzinfo=UTC)

    timezone = ZoneInfo(timezone_name)
    local_reference_time = utc_reference_time.astimezone(timezone)

    trigger = CronTrigger.from_crontab(
        normalized_expression,
        timezone=timezone,
    )
    next_fire_time: datetime | None = trigger.get_next_fire_time(
        previous_fire_time=None,
        now=local_reference_time,
    )

    if next_fire_time is None:
        raise ValueError(
            f"Recurring schedule has no future fire time: {normalized_expression}"
        )

    if next_fire_time.tzinfo is None:
        next_fire_time = next_fire_time.replace(tzinfo=timezone)

    return next_fire_time.astimezone(UTC)
