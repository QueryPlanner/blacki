"""Normalize Google Health data points into daily Blacki records."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from typing import Any, TypeGuard

from .models import HealthDay, HealthSleep, HealthWorkout

DATA_COMPONENTS = {
    "distance": "distance",
    "active-energy-burned": "activeEnergyBurned",
    "active-minutes": "activeMinutes",
    "active-zone-minutes": "activeZoneMinutes",
    "exercise": "exercise",
    "sleep": "sleep",
    "daily-resting-heart-rate": "dailyRestingHeartRate",
    "daily-heart-rate-zones": "dailyHeartRateZones",
    "time-in-heart-rate-zone": "timeInHeartRateZone",
    "weight": "weight",
    "body-fat": "bodyFat",
}

_DURATION_PATTERN = re.compile(r"^(?P<seconds>-?\d+(?:\.\d+)?)s$")


@dataclass
class _DayBuilder:
    """Mutable accumulator used only during one in-memory sync."""

    steps: int | None = None
    distance_meters: float | None = None
    active_calories_kcal: float | None = None
    active_minutes: int | None = None
    active_zone_minutes: int | None = None
    resting_heart_rate_bpm: int | None = None
    weight_kg: float | None = None
    body_fat_percent: float | None = None
    heart_rate_zones: dict[str, int] = field(default_factory=dict)
    heart_rate_zone_thresholds: list[dict[str, Any]] = field(default_factory=list)
    workouts: list[HealthWorkout] = field(default_factory=list)
    workout_keys: set[str] = field(default_factory=set)
    sleep: list[HealthSleep] = field(default_factory=list)
    sleep_keys: set[str] = field(default_factory=set)
    latest_weight_time: str = ""
    latest_body_fat_time: str = ""

    def to_day(self, day: str) -> HealthDay:
        """Build an immutable normalized day."""
        return HealthDay(
            date=day,
            steps=self.steps,
            distance_meters=_opt_round(self.distance_meters, 3),
            active_calories_kcal=_opt_round(self.active_calories_kcal, 2),
            active_minutes=self.active_minutes,
            active_zone_minutes=self.active_zone_minutes,
            resting_heart_rate_bpm=self.resting_heart_rate_bpm,
            weight_kg=_opt_round(self.weight_kg, 3),
            body_fat_percent=_opt_round(self.body_fat_percent, 2),
            heart_rate_zones=self.heart_rate_zones,
            heart_rate_zone_thresholds=tuple(self.heart_rate_zone_thresholds),
            workouts=tuple(self.workouts),
            sleep=tuple(self.sleep),
        )


def daily_steps(points: Iterable[Mapping[str, Any]]) -> dict[str, int]:
    """Count each platform separately. A watch and a phone can track the same walk."""
    totals: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for point in points:
        body = point.get("steps")
        if not isinstance(body, Mapping):
            continue
        count = _number(body.get("count"))
        day = _date_for_component(body, "steps")
        if day is None or count is None or count < 0:
            continue
        source = point.get("dataSource")
        platform = source.get("platform") if isinstance(source, Mapping) else None
        totals[day][str(platform or "?")] += int(count)
    return {day: max(values.values()) for day, values in totals.items()}


def normalize_data_points(
    data_points_by_type: Mapping[str, Sequence[Mapping[str, Any]]],
) -> list[HealthDay]:
    """Normalize API data points and omit records with no usable date."""
    builders: dict[str, _DayBuilder] = defaultdict(_DayBuilder)
    for step_date, total in daily_steps(data_points_by_type.get("steps", ())).items():
        builders[step_date].steps = total
    for data_type, points in data_points_by_type.items():
        component_name = DATA_COMPONENTS.get(data_type)
        if component_name is None:
            continue
        for point in points:
            component = point.get(component_name)
            if not isinstance(component, Mapping):
                continue
            day = _date_for_component(component, data_type)
            if day is not None:
                _apply_component(builders[day], component, data_type, point)
    return [builders[day].to_day(day) for day in sorted(builders)]


def _apply_component(
    builder: _DayBuilder,
    component: Mapping[str, Any],
    data_type: str,
    point: Mapping[str, Any],
) -> None:
    if data_type == "distance":
        if (value := _number(component.get("millimeters"))) is not None:
            builder.distance_meters = (builder.distance_meters or 0.0) + max(
                0.0, value / 1000
            )
    elif data_type == "active-energy-burned":
        if (value := _number(component.get("kcal"))) is not None:
            builder.active_calories_kcal = (builder.active_calories_kcal or 0.0) + max(
                0.0, value
            )
    elif data_type == "active-minutes":
        records = component.get("activeMinutesByActivityLevel")
        if _is_seq(records):
            total = sum(
                max(0, int(value))
                for record in records
                if isinstance(record, Mapping)
                for value in (_number(record.get("activeMinutes")),)
                if value is not None
            )
            builder.active_minutes = (builder.active_minutes or 0) + total
    elif data_type == "active-zone-minutes":
        if (value := _number(component.get("activeZoneMinutes"))) is not None:
            builder.active_zone_minutes = (builder.active_zone_minutes or 0) + max(
                0, int(value)
            )
    elif data_type == "time-in-heart-rate-zone":
        zone = component.get("heartRateZoneType")
        minutes = _interval_minutes(component.get("interval"))
        if isinstance(zone, str) and minutes is not None:
            builder.heart_rate_zones[zone] = builder.heart_rate_zones.get(
                zone, 0
            ) + max(0, minutes)
    elif data_type == "daily-resting-heart-rate":
        if (value := _number(component.get("beatsPerMinute"))) is not None:
            builder.resting_heart_rate_bpm = max(0, int(value))
    elif data_type == "daily-heart-rate-zones":
        _add_zone_thresholds(builder, component)
    elif data_type == "exercise":
        _add_workout(builder, component, point)
    elif data_type == "sleep":
        _add_sleep(builder, component, point)
    elif data_type == "weight":
        _set_latest_measurement(
            builder,
            point,
            component,
            value=_number(component.get("weightGrams")),
            field_name="weight_kg",
            scale=1000,
        )
    elif data_type == "body-fat":
        _set_latest_measurement(
            builder,
            point,
            component,
            value=_number(component.get("percentage")),
            field_name="body_fat_percent",
            scale=1,
        )


def _add_workout(
    builder: _DayBuilder,
    component: Mapping[str, Any],
    point: Mapping[str, Any],
) -> None:
    key = _record_key(point)
    interval = component.get("interval")
    if key in builder.workout_keys or not isinstance(interval, Mapping):
        return
    duration = _duration_seconds(component.get("activeDuration"))
    if duration is None:
        duration = _interval_seconds(interval)
    if duration is None:
        return
    exercise_type = (
        _string_value(component.get("displayName"))
        or _string_value(component.get("exerciseType"))
        or "Workout"
    )
    raw_metrics = component.get("metricsSummary")
    metrics = raw_metrics if isinstance(raw_metrics, Mapping) else {}
    calories = _number(metrics.get("caloriesKcal"))
    azm = _number(metrics.get("activeZoneMinutes"))
    builder.workouts.append(
        HealthWorkout(
            type=exercise_type,
            minutes=max(0, int(round(duration / 60))),
            calories_kcal=round(max(0.0, calories), 2)
            if calories is not None
            else None,
            active_zone_minutes=max(0, int(azm)) if azm is not None else None,
        )
    )
    builder.workout_keys.add(key)


def _add_sleep(
    builder: _DayBuilder,
    component: Mapping[str, Any],
    point: Mapping[str, Any],
) -> None:
    key = _record_key(point)
    interval = component.get("interval")
    if key in builder.sleep_keys or not isinstance(interval, Mapping):
        return
    minutes = _sleep_minutes(component, interval)
    if minutes is None:
        return
    builder.sleep.append(
        HealthSleep(
            minutes=max(0, int(minutes)),
            start_time=_string_value(interval.get("startTime")),
            end_time=_string_value(interval.get("endTime")),
            stages=tuple(_sleep_stages(component)),
        )
    )
    builder.sleep_keys.add(key)


def _sleep_minutes(
    component: Mapping[str, Any], interval: Mapping[str, Any]
) -> int | None:
    summary = component.get("summary")
    if (
        isinstance(summary, Mapping)
        and (minutes := _number(summary.get("minutesAsleep"))) is not None
    ):
        return int(minutes)
    seconds = _interval_seconds(interval)
    return int(round(seconds / 60)) if seconds is not None else None


def _sleep_stages(component: Mapping[str, Any]) -> list[dict[str, Any]]:
    summary = component.get("summary")
    raw_stages = summary.get("stagesSummary") if isinstance(summary, Mapping) else None
    if not _is_seq(raw_stages):
        return []
    return [
        {"type": stage_type, "minutes": max(0, int(minutes))}
        for stage in raw_stages
        if isinstance(stage, Mapping)
        and isinstance(stage_type := stage.get("type"), str)
        and (minutes := _number(stage.get("minutes"))) is not None
    ]


def _add_zone_thresholds(builder: _DayBuilder, component: Mapping[str, Any]) -> None:
    zones = component.get("heartRateZones")
    if not _is_seq(zones):
        return
    for zone in zones:
        if not isinstance(zone, Mapping):
            continue
        zone_type = zone.get("heartRateZoneType")
        minimum = _number(zone.get("minBeatsPerMinute"))
        maximum = _number(zone.get("maxBeatsPerMinute"))
        if isinstance(zone_type, str) and minimum is not None and maximum is not None:
            builder.heart_rate_zone_thresholds.append(
                {
                    "type": zone_type,
                    "min_bpm": max(0, int(minimum)),
                    "max_bpm": max(0, int(maximum)),
                }
            )


def _set_latest_measurement(
    builder: _DayBuilder,
    point: Mapping[str, Any],
    component: Mapping[str, Any],
    *,
    value: float | None,
    field_name: str,
    scale: float,
) -> None:
    if value is None:
        return
    sample_time = component.get("sampleTime")
    timestamp = (
        (_string_value(sample_time.get("physicalTime")) or "")
        if isinstance(sample_time, Mapping)
        else ""
    ) or (_string_value(point.get("name")) or "")
    latest_field = (
        "latest_weight_time" if field_name == "weight_kg" else "latest_body_fat_time"
    )
    previous = getattr(builder, latest_field)
    if previous and timestamp < previous:
        return
    setattr(builder, field_name, max(0.0, value / scale))
    setattr(builder, latest_field, timestamp)


def _first_date(mapping: Any, keys: tuple[str, ...]) -> str | None:
    if not isinstance(mapping, Mapping):
        return None
    for key in keys:
        if (parsed := _date_from_value(mapping.get(key))) is not None:
            return parsed
    return None


def _date_for_component(component: Mapping[str, Any], data_type: str) -> str | None:
    if data_type in {"daily-resting-heart-rate", "daily-heart-rate-zones"} and (
        direct := _date_from_value(component.get("date"))
    ):
        return direct
    interval = component.get("interval")
    if isinstance(interval, Mapping):
        anchor = "end" if data_type == "sleep" else "start"
        if local_day := _date_from_value(interval.get(f"civil{anchor.title()}Time")):
            return local_day
        stamp = interval.get(f"{anchor}Time")
        offset = interval.get(f"{anchor}UtcOffset")
        if (
            isinstance(stamp, str)
            and isinstance(offset, str)
            and _DURATION_PATTERN.fullmatch(offset)
        ):
            try:
                instant = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
                shifted = instant.replace(tzinfo=instant.tzinfo or UTC).astimezone(
                    UTC
                ) + timedelta(seconds=float(offset[:-1]))
                return shifted.date().isoformat()
            except (ValueError, OverflowError):
                pass
    interval_keys = (
        ("civilEndTime", "endTime", "civilStartTime", "startTime")
        if data_type == "sleep"
        else ("civilStartTime", "startTime", "civilEndTime", "endTime")
    )
    return _first_date(component.get("interval"), interval_keys) or _first_date(
        component.get("sampleTime"), ("civilTime", "physicalTime")
    )


def _date_from_value(value: Any) -> str | None:
    if isinstance(value, Mapping):
        year, month, day = (
            _number(value.get("year")),
            _number(value.get("month")),
            _number(value.get("day")),
        )
        if year is not None and month is not None and day is not None:
            try:
                return date(int(year), int(month), int(day)).isoformat()
            except ValueError:
                return None
        nested = value.get("date")
        return _date_from_value(nested) if isinstance(nested, Mapping) else None
    if isinstance(value, str):
        try:
            return (
                datetime.fromisoformat(value.replace("Z", "+00:00")).date().isoformat()
            )
        except ValueError:
            return None
    return None


def _interval_minutes(value: Any) -> int | None:
    seconds = _interval_seconds(value)
    return int(round(seconds / 60)) if seconds is not None else None


def _interval_seconds(value: Any) -> float | None:
    if not isinstance(value, Mapping):
        return None
    start, end = value.get("startTime"), value.get("endTime")
    if not isinstance(start, str) or not isinstance(end, str):
        return None
    try:
        seconds = (
            datetime.fromisoformat(end.replace("Z", "+00:00"))
            - datetime.fromisoformat(start.replace("Z", "+00:00"))
        ).total_seconds()
    except ValueError:
        return None
    return seconds if math.isfinite(seconds) and seconds >= 0 else None


def _duration_seconds(value: Any) -> float | None:
    match = _DURATION_PATTERN.fullmatch(value) if isinstance(value, str) else None
    if match is None:
        return None
    seconds = float(match.group("seconds"))
    return seconds if math.isfinite(seconds) and seconds >= 0 else None


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def _opt_round(value: float | None, digits: int) -> float | None:
    return round(value, digits) if value is not None else None


def _is_seq(value: Any) -> TypeGuard[Sequence[Any]]:
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes))


def _string_value(value: Any) -> str | None:
    return value.strip() if isinstance(value, str) and value.strip() else None


def _record_key(point: Mapping[str, Any]) -> str:
    name = point.get("name")
    if not isinstance(name, str) or not name:
        name = json.dumps(point, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(name.encode("utf-8")).hexdigest()
