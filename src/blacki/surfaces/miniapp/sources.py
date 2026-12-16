"""Named, owner-scoped data sources the Mini App pages can read.

Pages name a source with ``Query("health.sleep", {days: 14})``; the compiler
validates the parameters against ``SOURCES`` and the server resolves the
rows for the authenticated user only. Health data is read from the local
Google Health archive with a read-only SQLite connection, mirroring
``blacki.features.health.query``. Nothing here writes.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import sqlite3
from collections import OrderedDict, defaultdict
from collections.abc import Awaitable, Callable, Iterable, Iterator
from contextlib import closing
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from threading import Lock
from typing import Any

from blacki.container import AppContainer
from blacki.core.identity import health_user_id_for_telegram_user
from blacki.core.timezone import get_app_timezone, now_utc
from blacki.features.health.config import GOOGLE_HEALTH_ARCHIVE_CONSENT_VERSION
from blacki.features.health.normalize import (
    _duration_seconds,
    _interval_seconds,
    daily_steps,
)
from blacki.features.health.step_index import local_key, ready

logger = logging.getLogger(__name__)

MAX_ROWS = 400
_NAME_RE = re.compile(r"[a-z][a-z0-9_]{0,63}")


@dataclass(frozen=True)
class MiniAppUser:
    """The verified Telegram user behind a Mini App request."""

    telegram_user_id: int

    @property
    def chat_user_id(self) -> str:
        """The private-chat identity used by meals, workouts and pages."""
        return f"telegram-chat-{self.telegram_user_id}"

    @property
    def sender_id(self) -> str:
        """The sender identity used by durable user files."""
        return str(self.telegram_user_id)


@dataclass(frozen=True)
class SourceParam:
    kind: str  # int, enum, text
    default: Any = None
    min: int | None = None
    max: int | None = None
    options: tuple[str, ...] = ()
    required: bool = False


@dataclass(frozen=True)
class SourceSpec:
    name: str
    doc: str
    params: dict[str, SourceParam]
    fields: tuple[str, ...] | None  # None: fields are only known at runtime
    public: bool = True


HEALTH_METRICS = (
    "hrv",
    "resting_hr",
    "spo2",
    "breathing",
    "vo2_max",
    "steps",
    "skin_temp",
)


def _ip(default: int, mn: int, mx: int) -> SourceParam:
    return SourceParam("int", default, mn, mx)


_S = SourceSpec
SOURCES: dict[str, SourceSpec] = {
    s.name: s
    for s in (
        _S(
            "health.history",
            "60 calendar days through today, with gaps left empty.",
            {},
            ("date", "hrv", "resting_hr", "asleep", "steps"),
        ),
        _S(
            "health.days",
            "One row per day: sleep, heart and steps together.",
            {"days": _ip(7, 1, 31)},
            ("date", "hrv", "resting_hr", "asleep", "deep", "rem", "steps", "kcal_in"),
        ),
        _S(
            "health.sleep",
            "Main sleep per night with stage minutes.",
            {"days": _ip(14, 1, 90)},
            ("date", "bed", "wake", "asleep", "deep", "rem", "light", "awake"),
        ),
        _S(
            "health.daily",
            "One daily health metric as date + value.",
            {
                "metric": SourceParam(
                    "enum", None, options=HEALTH_METRICS, required=True
                ),
                "days": _ip(30, 1, 90),
            },
            ("date", "value"),
        ),
        _S(
            "body.weighins",
            "Weigh-ins with body fat when measured.",
            {"days": _ip(180, 7, 365)},
            ("date", "kg", "fat"),
        ),
        _S(
            "training.sessions",
            "Workouts from the tracker and from Blacki's log.",
            {"days": _ip(30, 1, 90)},
            ("date", "time", "name", "minutes", "kcal", "km", "source"),
        ),
        _S(
            "training.weekly",
            "Training totals per week (Monday start).",
            {"weeks": _ip(10, 1, 26)},
            ("week", "minutes", "sessions", "kcal"),
        ),
        _S(
            "food.days",
            "Logged food totals per day (days with logs only).",
            {"days": _ip(14, 1, 30)},
            ("date", "kcal", "protein", "carbs", "fat", "entries"),
        ),
        _S(
            "food.logged_days",
            "The most recent days with food totals within the past 60 days.",
            {"days": _ip(14, 1, 14)},
            ("date", "kcal", "protein", "carbs", "fat", "entries"),
        ),
        _S(
            "food.meals",
            "Meals from the most recent days that have logs.",
            {"days": _ip(3, 1, 14)},
            (
                "id",
                "date",
                "time",
                "name",
                "kcal",
                "protein",
                "carbs",
                "fat",
                "meal_type",
                "source",
            ),  # noqa: E501
        ),
        _S(
            "files.list",
            "Stored files (names and sizes only).",
            {},
            ("id", "name", "kind", "mime", "size", "uploaded"),
        ),
        _S(
            "targets",
            "The user's saved daily targets as one row.",
            {},
            (
                "calories_kcal",
                "protein_g",
                "steps",
                "sleep_minutes",
                "water_ml",
                "weekly_training_minutes",
            ),  # noqa: E501
        ),
        _S(
            "tracker",
            "Rows from one of the user's saved SELECT query templates.",
            {
                "template": SourceParam("text", None, required=True),
                "limit": _ip(50, 1, 200),
            },
            None,
        ),
        _S("cards.recent", "Cards for the feed.", {}, None, public=False),
        _S("cards.pinned", "Pinned cards.", {}, None, public=False),
    )
}


_ACTIVITY = frozenset({"steps", "exercise"})
_PROJECTED = _ACTIVITY | {"sleep"}
_MAX_PROJECTIONS = 16
_ProjectionKey = tuple[str, str, str, str, str]
_Projection = tuple[date, str, list[dict[str, Any]]]


class ArchiveProjections:
    """Bounded, process-local cache for expensive tracker summaries.

    Access and consent are checked by _archive on every request. The import
    worker commits observations and updated_at together. Read that revision
    and its data in one snapshot, including on a cold open. Worker locks
    coalesce simultaneous misses without blocking the server event loop.
    Sleep can load while activity is still being processed.
    """

    def __init__(self) -> None:
        self._cache: OrderedDict[_ProjectionKey, _Projection] = OrderedDict()
        self._lock = Lock()
        self._sleep_lock = Lock()
        self._cache_lock = Lock()

    def read(
        self,
        path: str,
        owner: str,
        account: str,
        generation: str,
        stream: str,
        today: date,
        *,
        cached_only: bool = False,
    ) -> list[dict[str, Any]] | None:
        key = (path, owner, account, generation, stream)
        # An opening screen should never queue behind a cold archive scan.
        lock = self._sleep_lock if stream == "sleep" else self._lock
        if not lock.acquire(blocking=not cached_only):
            return None
        try:
            return self._read_locked(key, today, cached_only)
        finally:
            lock.release()

    def _read_locked(
        self, key: _ProjectionKey, today: date, cached_only: bool
    ) -> list[dict[str, Any]] | None:
        path, owner, account, generation, stream = key
        uri = Path(path).resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True, timeout=5)) as db:
            db.execute("BEGIN")
            revision = db.execute(
                "SELECT updated_at FROM google_health_imports "
                "WHERE owner=? AND stream=? AND generation=?",
                (owner, stream, generation),
            ).fetchone()
            with self._cache_lock:
                previous = self._cache.get(key)
                if revision and previous and previous[:2] == (today, revision[0]):
                    self._cache.move_to_end(key)
                    cached = [row.copy() for row in previous[2]]
                else:
                    cached = None
            if cached is not None:
                return _current_totals(db, key, today, cached)
            if cached_only:
                return None

            # Public queries are limited to 90 days, including today.
            start = today - timedelta(days=89)
            if stream == "steps":
                rows = _step_projection(db, owner, account, start, today)
            else:
                records = _latest_records(db, owner, account, stream)
                if stream == "sleep":
                    # Preserve the original chronological tie-break for naps.
                    rows = _sleep_nights(reversed(list(records)), start, today)
                else:
                    rows = _tcx_sessions(records, start, today)

            # Retain only compact numeric summaries and known TCX sport enums.
            # Never cache raw XML, provider payloads or arbitrary labels.
            if (
                revision
                and len(rows) <= MAX_ROWS
                and all(
                    r.get("name") in {None, "Running", "Biking", "Workout"}
                    for r in rows
                )
            ):
                with self._cache_lock:
                    self._cache[key] = (today, revision[0], [r.copy() for r in rows])
                    self._cache.move_to_end(key)
                    if len(self._cache) > _MAX_PROJECTIONS:
                        self._cache.popitem(last=False)
            return _current_totals(db, key, today, rows)


def _current_totals(
    db: sqlite3.Connection,
    key: _ProjectionKey,
    today: date,
    rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Prefer the owner's refreshed totals. The archive retains withdrawn samples."""
    _, owner, account, generation, stream = key
    if (
        stream != "steps"
        or not db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' "
            "AND name='google_health_daily_summaries'"
        ).fetchone()
    ):
        return rows
    # A history scan can replay an old reading. Use the same daily snapshot as
    # chat until a subsequent refresh replaces it. Retain the archive on gaps.
    # Match the 14-day summary window. Older summaries may predate the
    # per-platform counting rule. Use the archive for long-term comparisons.
    # Read after the cache lookup within the same transaction.
    days = {r["date"]: r["value"] for r in rows}
    for day, count in db.execute(
        """
        SELECT d.summary_date,json_extract(d.summary_json,'$.steps')
        FROM google_health_daily_summaries d
        JOIN google_health_connections c USING (telegram_user_id)
        WHERE c.telegram_user_id=? AND c.health_user_id=? AND c.generation=?
          AND c.status='connected' AND c.last_synced_at IS NOT NULL
          AND d.summary_date BETWEEN ? AND ?
          AND json_valid(d.summary_json)
          AND json_type(d.summary_json,'$.steps')='integer'
          AND json_extract(d.summary_json,'$.steps')>=0
        """,
        (
            owner,
            account,
            generation,
            (today - timedelta(days=13)).isoformat(),
            today.isoformat(),
        ),
    ):
        days[day] = count
    return [{"date": day, "value": days[day]} for day in sorted(days)]


@dataclass
class SourceContext:
    """Per-request resolution context with a small cache of archive reads."""

    user: MiniAppUser
    container: AppContainer
    store: Any  # MiniAppStore; typed loosely to avoid an import cycle
    page_id: str = ""
    projections: ArchiveProjections = field(default_factory=ArchiveProjections)
    preview_only: bool = False
    _archive: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    _archive_status: str | None = None
    _archive_identity: tuple[str, str] | None = None

    async def defer_activity(self) -> bool:
        """Check the current revisions without starting either large scan."""
        streams = ("steps",) if self.page_id == "health" else ("steps", "exercise")
        await _archive(self, *streams, cached_only=True)
        if self._archive_status is not None or self._archive.keys() >= set(streams):
            return False
        # health.days will still return the dated sleep and heart metrics.
        self.preview_only = True
        self._archive.setdefault("steps", [])
        return True


Resolver = Callable[[SourceContext, dict[str, Any]], Awaitable[dict[str, Any]]]


def _today() -> date:
    return now_utc().astimezone(get_app_timezone()).date()


def _window(days: int) -> tuple[date, date]:
    end = _today()
    return end - timedelta(days=days - 1), end


def _ok(rows: list[dict[str, Any]], **extra: Any) -> dict[str, Any]:
    return {"status": "ok", "rows": rows[-MAX_ROWS:], **extra}


def _not_ready(status: str) -> dict[str, Any]:
    return {"status": status, "rows": []}


def _error(message: str) -> dict[str, Any]:
    return {"status": "error", "rows": [], "error": message}


# ---------------------------------------------------------------- archive


def _step_projection(
    db: sqlite3.Connection, owner: str, account: str, start: date, end: date
) -> list[dict[str, Any]]:
    """Use compact totals once indexing is complete for this account."""
    if not ready(db, owner, account):
        records = _latest_records(db, owner, account, "steps")
        return [
            {"date": d.isoformat(), "value": n}
            for d, n in sorted(_steps_by_day(records).items())
            if start <= d <= end
        ]
    # Rank across the whole account. A newer correction can invalidate a
    # sample or move it out of the requested window, superseding the old day.
    rows = db.execute(
        """
        WITH ranked AS (
            SELECT local_day,platform,step_count,
                   row_number() OVER (
                       PARTITION BY local_key ORDER BY seen DESC,ordinal DESC
                   ) AS position
            FROM google_health_step_index
            WHERE owner=? AND account=?
        ), totals AS (
            SELECT local_day,platform,sum(step_count) AS steps
            FROM ranked
            WHERE position=1 AND local_day BETWEEN ? AND ? AND step_count IS NOT NULL
            GROUP BY local_day,platform
        )
        SELECT local_day,max(steps) FROM totals GROUP BY local_day ORDER BY local_day
        """,
        (owner, account, start.isoformat(), end.isoformat()),
    )
    return [{"date": day, "value": count} for day, count in rows]


def _latest_records(
    db: sqlite3.Connection, owner: str, account: str, stream: str
) -> Iterator[dict[str, Any]]:
    """Sort row IDs only, then decode one observation at a time, newest first."""
    ids = db.execute(
        "SELECT rowid FROM google_health_archive "
        "WHERE owner=? AND account=? AND stream=? ORDER BY last_seen DESC, rowid DESC",
        (owner, account, stream),
    )
    seen: set[str] = set()
    for (rowid,) in ids:
        payload, digest = db.execute(
            "SELECT payload, digest FROM google_health_archive WHERE rowid=?",
            (rowid,),
        ).fetchone()
        try:
            inner = json.loads(payload).get("data") or {}
        except json.JSONDecodeError:
            continue
        if stream == "exercise" and "tcx" not in inner:
            # Keep a fresh exercise available until its TCX export arrives.
            if isinstance(inner.get("exercise"), dict) and inner.get("name"):
                native = "native:" + str(inner["name"])
                if native not in seen:
                    seen.add(native)
                    yield inner
            continue
        if stream == "steps":
            key = local_key(inner, digest)
        else:
            key = str(
                inner.get("name")
                or inner.get("dataPointName")
                or inner.get("exercise")
                or digest
            )
        if key not in seen:
            seen.add(key)
            yield inner


def _read_archive(
    path: str, owner: str, account: str, streams: list[str]
) -> dict[str, list[dict[str, Any]]]:
    """Small streams stay fresh and request-local, in chronological order."""
    uri = Path(path).resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True, timeout=5)) as conn:
        conn.execute("BEGIN")
        return {
            s: list(_latest_records(conn, owner, account, s))[::-1] for s in streams
        }


async def _archive(
    ctx: SourceContext, *streams: str, cached_only: bool = False
) -> dict[str, list[dict[str, Any]]] | None:
    """Load archive streams once per request; None when health isn't readable."""
    missing = [s for s in streams if s not in ctx._archive]
    if missing and ctx._archive_status is None:
        storage = ctx.container.google_health_storage
        owner = health_user_id_for_telegram_user(ctx.user.chat_user_id)
        conn = await storage.get_connection(owner) if owner else None
        if conn is None:
            ctx._archive_status = "not_connected"
        elif conn.status != "connected":
            ctx._archive_status = conn.status
        elif conn.archive_consent_version < GOOGLE_HEALTH_ARCHIVE_CONSENT_VERSION:
            ctx._archive_status = "archive_consent_required"
        elif ctx._archive_identity not in (
            None,
            (conn.health_user_id, conn.generation),
        ) or not (path := await storage.archive.database_path()):
            ctx._archive_status = "unavailable"
        else:
            ctx._archive_identity = (conn.health_user_id, conn.generation)
            try:
                small = [s for s in missing if s not in _PROJECTED]
                if small:
                    loaded = await asyncio.to_thread(
                        _read_archive, path, owner or "", conn.health_user_id, small
                    )
                    ctx._archive.update(loaded)
                for stream in _PROJECTED.intersection(missing):
                    projected = await asyncio.to_thread(
                        ctx.projections.read,
                        path,
                        owner or "",
                        conn.health_user_id,
                        conn.generation,
                        stream,
                        _today(),
                        cached_only=cached_only,
                    )
                    if projected is not None:
                        ctx._archive[stream] = projected
                # A slow worker read may span a disconnect or account change.
                current = await storage.get_connection(owner or "")
                if (
                    current is None
                    or current.status != "connected"
                    or current.archive_consent_version
                    < GOOGLE_HEALTH_ARCHIVE_CONSENT_VERSION
                    or (current.health_user_id, current.generation)
                    != ctx._archive_identity
                ):
                    ctx._archive_status = "unavailable"
            except sqlite3.Error:
                logger.exception("Mini App archive read failed")
                ctx._archive_status = "unavailable"
    if ctx._archive_status is not None:
        ctx._archive.clear()
        return None
    return {s: ctx._archive.get(s, []) for s in streams}


def _civil(d: dict[str, Any]) -> date:
    return date(int(d["year"]), int(d["month"]), int(d["day"]))


def _ts(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def _local(value: str, offset: str | None) -> datetime:
    return _ts(value) + timedelta(seconds=int((offset or "0s").rstrip("s") or 0))


def _num(value: Any) -> float | None:
    try:
        n = float(value)
    except (TypeError, ValueError):
        return None
    return n if n == n else None


_DAILY = {
    "hrv": (
        "daily-heart-rate-variability",
        "dailyHeartRateVariability",
        "averageHeartRateVariabilityMilliseconds",
    ),
    "resting_hr": (
        "daily-resting-heart-rate",
        "dailyRestingHeartRate",
        "beatsPerMinute",
    ),
    "spo2": ("daily-oxygen-saturation", "dailyOxygenSaturation", "averagePercentage"),
    "breathing": ("daily-respiratory-rate", "dailyRespiratoryRate", "breathsPerMinute"),
    "vo2_max": ("daily-vo2-max", "dailyVo2Max", "vo2Max"),
    "skin_temp": (
        "daily-sleep-temperature-derivations",
        "dailySleepTemperatureDerivations",
        "nightlyTemperatureCelsius",
    ),
}


def _daily_values(
    records: list[dict[str, Any]], key: str, value_field: str
) -> dict[date, float]:
    out: dict[date, float] = {}
    for rec in records:
        body = rec.get(key) or {}
        try:
            day = _civil(body["date"])
        except (KeyError, TypeError, ValueError):
            continue
        if (value := _num(body.get(value_field))) is not None:
            out[day] = round(value, 1)
    return out


def _steps_by_day(records: Iterable[dict[str, Any]]) -> dict[date, int]:
    """Use the same daily totals as the private Telegram summary."""
    return {
        date.fromisoformat(day): count for day, count in daily_steps(records).items()
    }


def _sleep_nights(
    records: Iterable[dict[str, Any]], first: date, last: date
) -> list[dict[str, Any]]:
    nights: dict[date, dict[str, Any]] = {}
    for rec in records:
        sleep = rec.get("sleep") or {}
        iv = sleep.get("interval") or {}
        try:
            wake = _local(iv["endTime"], iv.get("endUtcOffset"))
            bed = _local(iv["startTime"], iv.get("startUtcOffset"))
        except (KeyError, ValueError):
            continue
        night = wake.date()
        if not first <= night <= last:
            continue
        stages: dict[str, float] = defaultdict(float)
        for st in sleep.get("stages") or []:
            try:
                mins = (_ts(st["endTime"]) - _ts(st["startTime"])).total_seconds() / 60
            except (KeyError, ValueError):
                continue
            stages[str(st.get("type", "UNKNOWN"))] += mins
        asleep = _num((sleep.get("summary") or {}).get("minutesAsleep"))
        if asleep is None:
            asleep = sum(v for k, v in stages.items() if k != "AWAKE")
        if not asleep or (night in nights and nights[night]["asleep"] >= asleep):
            continue
        nights[night] = {
            "date": night.isoformat(),
            "bed": bed.strftime("%H:%M"),
            "wake": wake.strftime("%H:%M"),
            "asleep": round(asleep),
            "deep": round(stages["DEEP"]),
            "rem": round(stages["REM"]),
            "light": round(stages["LIGHT"]),
            "awake": round(stages["AWAKE"]),
        }
    return [nights[day] for day in sorted(nights)]


def _tcx_sessions(
    records: Iterable[dict[str, Any]], first: date, last: date
) -> list[dict[str, Any]]:
    sessions = []
    native = {}
    exported = set()
    for rec in records:
        if isinstance(rec.get("exercise"), dict):
            native[rec["name"]] = rec["exercise"]
            continue
        tcx = str(rec.get("tcx") or "")
        if not (ident := re.search(r"<Id>([^<]+)</Id>", tcx)):
            continue
        try:
            start = datetime.fromisoformat(ident.group(1))
        except ValueError:
            continue
        if not first <= start.date() <= last:
            continue
        exported.add(rec.get("exercise"))
        sport = re.search(r'Sport="([^"]+)"', tcx)
        secs = sum(float(x) for x in re.findall(r"<TotalTimeSeconds>([^<]+)<", tcx))
        kcal = sum(int(x) for x in re.findall(r"<Calories>(\d+)<", tcx))
        meters = sum(
            float(x)
            for x in re.findall(
                r"<DistanceMeters>([^<]+)</DistanceMeters>\s*<Calories>", tcx
            )  # noqa: E501
        )
        name = sport.group(1) if sport else "Workout"
        sessions.append(
            {
                "date": start.date().isoformat(),
                "time": start.strftime("%H:%M"),
                "name": "Workout" if name == "Other" else name,
                "minutes": round(secs / 60),
                "kcal": kcal,
                "km": round(meters / 1000, 2),
                "source": "tracker",
            }
        )
    for key, activity in native.items():
        if key in exported:
            continue
        iv = activity.get("interval") or {}
        try:
            start = _local(iv["startTime"], iv.get("startUtcOffset"))
        except (ValueError, KeyError):
            continue
        duration = _duration_seconds(activity.get("activeDuration"))
        if duration is None:
            duration = _interval_seconds(iv)
        if duration is not None and first <= start.date() <= last:
            summary = activity.get("metricsSummary") or {}
            sessions.append(
                {
                    "date": start.date().isoformat(),
                    "time": start.strftime("%H:%M"),
                    "name": "Workout",
                    "minutes": round(duration / 60),
                    "kcal": _num(summary.get("caloriesKcal")),
                    "km": None,
                    "source": "tracker",
                }
            )
    sessions.reverse()
    return sessions


# ---------------------------------------------------------------- resolvers


def _archive_not_ready(ctx: SourceContext) -> dict[str, Any]:
    return _not_ready(ctx._archive_status or "unavailable")


async def _health_daily(ctx: SourceContext, params: dict[str, Any]) -> dict[str, Any]:
    metric = params["metric"]
    start, end = _window(params["days"])
    stream = "steps" if metric == "steps" else _DAILY[metric][0]
    if (data := await _archive(ctx, stream)) is None:
        return _archive_not_ready(ctx)
    values: dict[date, float] = (
        {date.fromisoformat(r["date"]): float(r["value"]) for r in data["steps"]}
        if metric == "steps"
        else _daily_values(data[stream], *_DAILY[metric][1:])
    )
    return _ok(
        [
            {"date": d.isoformat(), "value": v}
            for d, v in sorted(values.items())
            if start <= d <= end
        ]
    )


async def _health_sleep(ctx: SourceContext, params: dict[str, Any]) -> dict[str, Any]:
    if (data := await _archive(ctx, "sleep")) is None:
        return _archive_not_ready(ctx)
    start, end = _window(params["days"])
    return _ok(
        [n for n in data["sleep"] if start.isoformat() <= n["date"] <= end.isoformat()]
    )


async def _health_days(ctx: SourceContext, params: dict[str, Any]) -> dict[str, Any]:
    return await _calendar_days(ctx, params["days"], history=False)


async def _health_history(ctx: SourceContext, params: dict[str, Any]) -> dict[str, Any]:
    return await _calendar_days(ctx, 60, history=True)


async def _calendar_days(
    ctx: SourceContext, days: int, *, history: bool
) -> dict[str, Any]:
    # Preserve a slot for every calendar date, even when a stream has gaps.
    # Health comparisons need neither meal records nor detailed sleep stages.
    streams = (
        "daily-heart-rate-variability",
        "daily-resting-heart-rate",
        "sleep",
        "steps",
    )
    if (data := await _archive(ctx, *streams)) is None:
        return _archive_not_ready(ctx)
    start, _ = _window(days)
    hrv = _daily_values(data[streams[0]], *_DAILY["hrv"][1:])
    rhr = _daily_values(data[streams[1]], *_DAILY["resting_hr"][1:])
    nights = {r["date"]: r for r in data["sleep"]}
    steps = {date.fromisoformat(r["date"]): r["value"] for r in data["steps"]}
    food = {}
    if not history and not ctx.preview_only:
        food = {
            r["date"]: r["kcal"]
            for r in (await _food_days(ctx, {"days": days}))["rows"]
        }
    rows = []
    for i in range(days):
        day = start + timedelta(days=i)
        iso = day.isoformat()
        night = nights.get(iso) or {}
        row = {
            "date": iso,
            "hrv": hrv.get(day),
            "resting_hr": rhr.get(day),
            "asleep": night.get("asleep"),
            "steps": steps.get(day),
        }
        if not history:
            row.update(
                deep=night.get("deep"), rem=night.get("rem"), kcal_in=food.get(iso)
            )
        rows.append(row)
    return _ok(rows)


async def _body_weighins(ctx: SourceContext, params: dict[str, Any]) -> dict[str, Any]:
    if (data := await _archive(ctx, "weight", "body-fat")) is None:
        return _archive_not_ready(ctx)
    start, end = _window(params["days"])
    fat: dict[str, float] = {}
    for rec in data["body-fat"]:
        body = rec.get("bodyFat") or {}
        try:
            day = _civil(body["sampleTime"]["civilTime"]["date"])
            fat[day.isoformat()] = float(body["percentage"])
        except (KeyError, TypeError, ValueError):
            continue
    rows = []
    for rec in data["weight"]:
        body = rec.get("weight") or {}
        try:
            day = _civil(body["sampleTime"]["civilTime"]["date"])
            kg = round(float(body["weightGrams"]) / 1000, 1)
        except (KeyError, TypeError, ValueError):
            continue
        if start <= day <= end:
            iso = day.isoformat()
            rows.append({"date": iso, "kg": kg, "fat": fat.get(iso)})
    rows.sort(key=lambda r: str(r["date"]))
    return _ok(rows)


def _owner_clause(user: MiniAppUser) -> tuple[str, tuple[str, str]]:
    """Match the private chat and its topic threads, as calorie storage does."""
    return "(user_id = ? OR user_id LIKE ?)", (
        user.chat_user_id,
        f"{user.chat_user_id}-thread-%",
    )


async def _fetch(
    ctx: SourceContext, sql: str, params: tuple[Any, ...]
) -> list[dict[str, Any]]:
    async with ctx.container.conn.execute(sql, params) as cursor:
        cols = [c[0] for c in cursor.description or ()]
        return [dict(zip(cols, row, strict=False)) for row in await cursor.fetchall()]


def _archive_meals(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Meals from Google Health nutrition logs, read-only (no local id)."""
    meals = []
    for rec in records:
        log = rec.get("nutritionLog") or {}
        try:
            civil = (log.get("interval") or {})["civilStartTime"]
            day = _civil(civil["date"])
            clock = civil.get("time") or {}
        except (KeyError, TypeError, ValueError):
            continue
        nutrients = {
            str(n.get("nutrient")): _num((n.get("quantity") or {}).get("grams"))
            for n in log.get("nutrients") or []
        }
        meals.append(
            {
                "id": None,
                "date": day.isoformat(),
                "time": f"{int(clock.get('hours', 0)):02d}:{int(clock.get('minutes', 0)):02d}",  # noqa: E501
                "name": str(log.get("foodDisplayName") or "Meal"),
                "kcal": round(_num((log.get("energy") or {}).get("kcal")) or 0),
                "protein": nutrients.get("PROTEIN"),
                "carbs": nutrients.get("TOTAL_CARBOHYDRATE"),
                "fat": nutrients.get("TOTAL_FAT"),
                "meal_type": None,
                "source": "google_health",
            }
        )
    return meals


async def _all_meals(
    ctx: SourceContext, start: date, end: date
) -> list[dict[str, Any]]:
    """Local meals, plus Google Health logs for days with no local entries."""
    await ctx.container.calorie_storage.initialize()
    clause, owner = _owner_clause(ctx.user)
    local = await _fetch(
        ctx,
        "SELECT id, logged_date AS date, logged_at, description AS name, "  # noqa: S608
        "calories AS kcal, protein_g AS protein, carbs_g AS carbs, "
        f"fat_g AS fat, meal_type FROM calorie_logs WHERE {clause} "
        "AND logged_date >= ? AND logged_date <= ? ORDER BY logged_date DESC, logged_at DESC LIMIT 400",  # noqa: E501
        (*owner, start.isoformat(), end.isoformat()),
    )
    for row in local:
        stamp = str(row.pop("logged_at") or "")
        row["time"] = stamp[11:16] if len(stamp) >= 16 else ""
        row["source"] = "blacki"
    local_days = {row["date"] for row in local}
    data = await _archive(ctx, "nutrition-log")
    remote = [
        m
        for m in (_archive_meals(data["nutrition-log"]) if data else [])
        if start.isoformat() <= m["date"] <= end.isoformat()
        and m["date"] not in local_days
    ]
    return sorted(local + remote, key=lambda m: (str(m["date"]), str(m["time"])))


async def _food_days(ctx: SourceContext, params: dict[str, Any]) -> dict[str, Any]:
    start, end = _window(params["days"])
    totals: dict[str, dict[str, Any]] = {}
    for meal in await _all_meals(ctx, start, end):
        day = totals.setdefault(
            meal["date"],
            {
                "date": meal["date"],
                "kcal": 0,
                "protein": None,
                "carbs": None,
                "fat": None,
                "entries": 0,
            },  # noqa: E501
        )
        day["kcal"] += meal["kcal"] or 0
        day["entries"] += 1
        for key in ("protein", "carbs", "fat"):
            if meal[key] is not None:
                day[key] = (day[key] or 0) + meal[key]
    rows = [
        {
            **totals[d],
            **{
                k: round(float(totals[d][k]))
                for k in ("protein", "carbs", "fat")
                if totals[d][k] is not None
            },
        }
        for d in sorted(totals)
    ]
    return _ok(rows)


async def _food_logged_days(
    ctx: SourceContext, params: dict[str, Any]
) -> dict[str, Any]:
    """Use the meal log's lookback even when recent calendar days have gaps."""
    summary = await _food_days(ctx, {"days": 60})
    return _ok(summary["rows"][-params["days"] :])


async def _food_meals(ctx: SourceContext, params: dict[str, Any]) -> dict[str, Any]:
    """Meals from the most recent ``days`` days that have any logs (up to 60 back)."""
    meals = await _all_meals(ctx, *_window(60))
    keep = sorted({m["date"] for m in meals})[-params["days"] :]
    return _ok([m for m in meals if m["date"] in keep])


async def _local_sessions(
    ctx: SourceContext, start: date, end: date
) -> list[dict[str, Any]]:
    await ctx.container.workout_storage.initialize()
    clause, owner = _owner_clause(ctx.user)
    rows = await _fetch(
        ctx,
        "SELECT workout_date, created_at, split_name, metrics FROM workout_sessions "  # noqa: S608
        f"WHERE {clause} AND workout_date >= ? AND workout_date <= ? "
        "ORDER BY workout_date",
        (*owner, start.isoformat(), end.isoformat()),
    )
    out = []
    for row in rows:
        try:
            metrics = json.loads(row["metrics"] or "{}")
        except (TypeError, json.JSONDecodeError):
            metrics = {}
        mins = _num(metrics.get("duration_min") or metrics.get("duration_minutes")) or 0
        out.append(
            {
                "date": row["workout_date"],
                "time": str(row["created_at"] or "")[11:16],
                "name": str(row["split_name"] or "Workout").title(),
                "minutes": round(mins),
                "kcal": round(_num(metrics.get("kcal")) or 0),
                "km": round(_num(metrics.get("km")) or 0, 2),
                "source": "blacki",
            }
        )
    return out


async def _training_sessions(
    ctx: SourceContext, params: dict[str, Any]
) -> dict[str, Any]:
    start, end = _window(params["days"])
    data = await _archive(ctx, "exercise")
    tracker = data["exercise"] if data else []
    rows = [s for s in tracker if start.isoformat() <= s["date"] <= end.isoformat()]
    rows += await _local_sessions(ctx, start, end)
    rows.sort(key=lambda r: (r["date"], r["time"]))
    return _ok(rows)


async def _training_weekly(
    ctx: SourceContext, params: dict[str, Any]
) -> dict[str, Any]:
    weeks = params["weeks"]
    sessions = (await _training_sessions(ctx, {"days": min(weeks * 7, 90)}))["rows"]
    today = _today()
    monday = today - timedelta(days=today.weekday())
    totals = {
        (monday - timedelta(weeks=i)).isoformat(): {
            "minutes": 0,
            "sessions": 0,
            "kcal": 0,
        }  # noqa: E501
        for i in range(weeks)
    }
    for s in sessions:
        d = date.fromisoformat(s["date"])
        if (key := (d - timedelta(days=d.weekday())).isoformat()) in totals:
            totals[key]["minutes"] += s["minutes"]
            totals[key]["sessions"] += 1
            totals[key]["kcal"] += s["kcal"] or 0
    return _ok([{"week": k, **v} for k, v in sorted(totals.items())])


async def _files_list(ctx: SourceContext, params: dict[str, Any]) -> dict[str, Any]:
    from blacki.features.user_files.service import get_user_file_service

    try:
        files = await get_user_file_service().list_files(ctx.user.sender_id, "", 50)
    except Exception:
        logger.exception("Mini App file listing failed")
        return _not_ready("unavailable")
    return _ok(
        [
            {
                "id": f.object_id,
                "name": f.display_name,
                "kind": f.media_kind,
                "mime": f.mime_type,
                "size": f.size_bytes,
                "uploaded": f.uploaded_at,
            }
            for f in files
        ]
    )


async def _targets(ctx: SourceContext, params: dict[str, Any]) -> dict[str, Any]:
    targets = await ctx.store.get_pref(ctx.user.chat_user_id, "targets") or {}
    return _ok([{k: targets.get(k) for k in SOURCES["targets"].fields or ()}])


async def _tracker(ctx: SourceContext, params: dict[str, Any]) -> dict[str, Any]:
    storage = ctx.container.declarative_db_storage
    await storage.initialize()
    template = await _fetch(
        ctx,
        "SELECT query_type FROM saved_query_templates WHERE user_id = ? AND template_name = ?",  # noqa: E501
        (ctx.user.chat_user_id, params["template"]),
    )
    if not template:
        return _error("No saved query template with that name")
    if str(template[0]["query_type"]).upper() != "SELECT":
        return _error("Tracker sources must be SELECT templates")
    try:
        result = await storage.execute_query_template(
            ctx.user.chat_user_id, params["template"], {}
        )
    except ValueError as exc:
        return _error(str(exc))
    return _ok((result if isinstance(result, list) else [])[: params["limit"]])


async def _cards(
    ctx: SourceContext, params: dict[str, Any], *, pinned: bool
) -> dict[str, Any]:
    return _ok(await ctx.store.list_cards(ctx.user.chat_user_id, pinned_only=pinned))


RESOLVERS: dict[str, Resolver] = {
    "health.history": _health_history,
    "health.days": _health_days,
    "health.sleep": _health_sleep,
    "health.daily": _health_daily,
    "body.weighins": _body_weighins,
    "training.sessions": _training_sessions,
    "training.weekly": _training_weekly,
    "food.days": _food_days,
    "food.logged_days": _food_logged_days,
    "food.meals": _food_meals,
    "files.list": _files_list,
    "targets": _targets,
    "tracker": _tracker,
    "cards.recent": lambda ctx, p: _cards(ctx, p, pinned=False),
    "cards.pinned": lambda ctx, p: _cards(ctx, p, pinned=True),
}


def validate_params(
    source: str, raw: dict[str, Any]
) -> tuple[dict[str, Any], list[str]]:
    """Check query parameters against the source's declared limits."""
    spec = SOURCES[source]
    allowed = ", ".join(spec.params) or "none"
    errors = [
        f"{source} has no setting {k!r} (allowed: {allowed})"
        for k in raw
        if k not in spec.params
    ]
    out: dict[str, Any] = {}
    for key, p in spec.params.items():
        value = raw.get(key, p.default)
        if value is None:
            if p.required:
                errors.append(f"{source} needs {key!r}")
            continue
        if p.kind == "int" and (
            type(value) is not int or not p.min <= value <= p.max  # type: ignore[operator]
        ):
            errors.append(f"{source} {key} must be a whole number {p.min}..{p.max}")
        elif p.kind == "enum" and value not in p.options:
            errors.append(f"{source} {key} must be one of {', '.join(p.options)}")
        elif p.kind == "text" and (
            not isinstance(value, str) or not _NAME_RE.fullmatch(value)
        ):
            errors.append(f"{source} {key} must be a lowercase name")
        else:
            out[key] = value
    return out, errors


async def resolve(
    ctx: SourceContext, source: str, params: dict[str, Any]
) -> dict[str, Any]:
    """Resolve one validated query, never raising to the page."""
    try:
        return await RESOLVERS[source](ctx, params)
    except Exception:
        logger.exception("Mini App source %s failed", source)
        return _error("This data could not be loaded")
