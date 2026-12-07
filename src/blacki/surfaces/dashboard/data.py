"""Read-only data access for Blacki's local observability dashboard."""

from __future__ import annotations

import asyncio
import json
import math
import os
import re
import sqlite3
from collections import defaultdict, deque
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, BinaryIO
from urllib.parse import quote

from blacki.core.observability.ledger import (
    LedgerSummary,
    UsageLedgerSnapshot,
    fixed_cost_to_usd,
    read_usage_ledger,
)

from . import models as m
from .models import JsonObject

_SESSION_VERSION_RE = re.compile(r"^(?P<prefix>.+)-v(?P<version>[0-9]+)$")
_TELEGRAM_DIRECT_USER_ID_RE = re.compile(r"^telegram-chat-(?P<user_id>[0-9]+)$")
_WINDOW_RE = re.compile(r"^(?P<count>[0-9]{1,4})(?P<unit>[hdw])$")
_MIN_TS, _MAX_TS = -62_135_596_800.0, 253_402_300_799.999999
COST_METADATA_KEY = "blacki.cost"

_SELECT_COLUMNS = [
    "app_name",
    "user_id",
    "id",
    "session_id",
    "create_time",
    "update_time",
    "invocation_id",
    "timestamp",
    "event_data",
    "author",
    "content",
    "usage_metadata",
    "error_code",
    "error_message",
    "partial",
    "turn_complete",
]
_OVERVIEW_ALIASES = [
    "users",
    "sessions",
    "traces",
    "messages",
    "invocations",
    "requests",
    "tokens",
    "errors",
    "cost_usd",
    "cumulative_cost_usd",
    "monthly_cost_usd",
    "estimated_cost_usd",
    "cumulative_estimated_cost_usd",
    "monthly_estimated_cost_usd",
    "average_user_monthly_cost_usd",
    "error_rate",
]
_USAGE_KEY_GROUPS = (
    ("prompt_token_count", "promptTokenCount", "input_tokens", "inputTokens"),
    (
        "candidates_token_count",
        "candidatesTokenCount",
        "output_tokens",
        "outputTokens",
    ),
    ("total_token_count", "totalTokenCount", "total_tokens", "totalTokens"),
)


@dataclass(frozen=True, slots=True)
class _SessionRow:
    user_id: str
    session_id: str
    created_at: float | None
    updated_at: float | None


@dataclass(frozen=True, slots=True)
class _EventRow:
    event_id: str
    user_id: str
    session_id: str
    invocation_id: str
    timestamp: float | None
    data: dict[str, Any]


@dataclass(frozen=True, slots=True)
class _Snapshot:
    sessions: tuple[_SessionRow, ...]
    events: tuple[_EventRow, ...]
    warnings: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _JsonlScan:
    records: tuple[dict[str, Any], ...]
    accepted: int
    invalid: int
    oversized: int
    unavailable: bool = False
    truncated: bool = False


def _as_dict(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}


def _normalize_epoch_seconds(value: float) -> float | None:
    try:
        if not math.isfinite(value):
            return None
        mag = abs(value)
        for threshold, scale in ((1e18, 1e9), (1e15, 1e6), (1e12, 1e3)):
            if mag >= threshold:
                value /= scale
                break
    except (OverflowError, TypeError, ValueError):
        return None
    return value if _MIN_TS <= value <= _MAX_TS else None


def _parse_timestamp(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, str):
        text = value.strip()
        try:
            return _normalize_epoch_seconds(float(text))
        except ValueError:
            try:
                value = datetime.fromisoformat(text.replace("Z", "+00:00"))
            except ValueError:
                return None
    if isinstance(value, (int, float)):
        try:
            return _normalize_epoch_seconds(float(value))
        except (OverflowError, TypeError, ValueError):
            return None
    if isinstance(value, datetime):
        parsed = value if value.tzinfo else value.replace(tzinfo=UTC)
        try:
            return _normalize_epoch_seconds(parsed.timestamp())
        except (OSError, OverflowError, ValueError):
            return None
    return None


def _iso_timestamp(timestamp: float | None) -> str | None:
    if timestamp is None or (norm := _normalize_epoch_seconds(timestamp)) is None:
        return None
    try:
        return datetime.fromtimestamp(norm, tz=UTC).isoformat()
    except (OSError, OverflowError, ValueError):
        return None


def _number(value: Any) -> int:
    if isinstance(value, bool):
        return 0
    if isinstance(value, (int, float)):
        return max(0, int(value))
    if isinstance(value, str):
        try:
            return max(0, int(float(value)))
        except ValueError:
            return 0
    return 0


def _parse_json_object(value: Any) -> tuple[dict[str, Any], bool]:
    if isinstance(value, Mapping):
        return dict(value), False
    if isinstance(value, (bytes, bytearray, memoryview)):
        value = bytes(value).decode("utf-8", errors="replace")
    if not isinstance(value, str):
        return {}, value is not None
    try:
        decoded = json.loads(value)
    except (json.JSONDecodeError, RecursionError, TypeError, ValueError):
        return {}, True
    return (decoded, False) if isinstance(decoded, dict) else ({}, True)


@contextmanager
def _readonly_connection(path: Path) -> Iterator[sqlite3.Connection]:
    uri = f"file:{quote(path.resolve().as_posix(), safe='/')}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=1.0, isolation_level=None)
    try:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA query_only = ON")
        yield conn
    finally:
        conn.close()


def _select_table_rows(
    connection: sqlite3.Connection,
    *,
    table: str,
    columns: set[str],
    where: str,
    parameters: tuple[Any, ...],
    order_by: str | None = None,
) -> list[sqlite3.Row]:
    selected = [name for name in _SELECT_COLUMNS if name in columns]
    if not selected:
        return []
    order = f" ORDER BY {order_by} DESC" if order_by and order_by in columns else ""
    sql = f"SELECT {', '.join(selected)} FROM {table} WHERE {where}{order}"  # noqa: S608
    sql += f" LIMIT {m.MAX_DATABASE_ROWS}"
    return list(connection.execute(sql, parameters).fetchall())


def _load_snapshot_sync(path: Path, app_name: str) -> _Snapshot:
    warnings: list[str] = []
    sessions: list[_SessionRow] = []
    events: list[_EventRow] = []
    malformed = 0
    try:
        if not path.is_file():
            return _Snapshot((), (), (m.DEGRADED_DATABASE_WARNING,))
    except OSError:
        return _Snapshot((), (), (m.DEGRADED_DATABASE_WARNING,))

    def get(row: sqlite3.Row, col: str) -> Any:
        return row[col] if col in row.keys() else None  # noqa: SIM118

    try:
        with _readonly_connection(path) as conn:
            conn.execute("BEGIN")
            q = "SELECT name FROM sqlite_master WHERE type = 'table'"
            tables = {str(r[0]) for r in conn.execute(q).fetchall()}

            def cols(name: str) -> set[str]:
                if name not in tables:
                    return set()
                return {str(r[1]) for r in conn.execute(f"PRAGMA table_info({name})")}

            s_cols = cols("sessions")
            if not {"app_name", "user_id", "id"} <= s_cols:
                warnings.append(m.DEGRADED_DATABASE_WARNING)
            else:
                s_rows = _select_table_rows(
                    conn,
                    table="sessions",
                    columns=s_cols,
                    where="app_name = ?",
                    parameters=(app_name,),
                    order_by="update_time",
                )
                for row in s_rows:
                    uid, sid = get(row, "user_id"), get(row, "id")
                    if isinstance(uid, str) and isinstance(sid, str):
                        ct = _parse_timestamp(get(row, "create_time"))
                        ut = _parse_timestamp(get(row, "update_time"))
                        sessions.append(_SessionRow(uid, sid, ct, ut))

            e_cols = cols("events")
            if not {"app_name", "user_id", "session_id"} <= e_cols:
                warnings.append(m.MISSING_EVENTS_WARNING)
            else:
                e_rows = _select_table_rows(
                    conn,
                    table="events",
                    columns=e_cols,
                    where="app_name = ?",
                    parameters=(app_name,),
                    order_by="timestamp",
                )
                for row in e_rows:
                    uid, sid = get(row, "user_id"), get(row, "session_id")
                    if not isinstance(uid, str) or not isinstance(sid, str):
                        continue
                    data, bad = _parse_json_object(get(row, "event_data"))
                    malformed += int(bad)
                    for key in _SELECT_COLUMNS[9:]:
                        val = get(row, key)
                        if key in data or val is None:
                            continue
                        if key in {"content", "usage_metadata"}:
                            val, lbad = _parse_json_object(val)
                            malformed += int(lbad)
                        data[key] = val
                    eid, inv = get(row, "id"), get(row, "invocation_id")
                    ts = _parse_timestamp(data.get("timestamp"))
                    if ts is None:
                        ts = _parse_timestamp(get(row, "timestamp"))
                    eid_s = eid if isinstance(eid, str) else str(data.get("id") or "")
                    inv_s = (
                        inv
                        if isinstance(inv, str) and inv
                        else str(data.get("invocation_id") or "")
                    )
                    events.append(_EventRow(eid_s, uid, sid, inv_s, ts, data))
            conn.rollback()
    except (OSError, sqlite3.Error, ValueError):
        sessions, events, warnings = [], [], [m.DEGRADED_DATABASE_WARNING]

    if malformed:
        warnings.append("Some session events could not be decoded.")
    return _Snapshot(tuple(sessions), tuple(events), tuple(dict.fromkeys(warnings)))


def _load_telegram_identities_sync(path: Path) -> dict[int, tuple[str, str | None]]:
    if not path.is_file():
        return {}
    try:
        with _readonly_connection(path) as conn:
            sql = (
                "SELECT telegram_user_id, display_name, username "
                "FROM telegram_identities"
            )
            rows = conn.execute(sql).fetchall()
    except (OSError, sqlite3.Error, ValueError):
        return {}
    return {
        int(r["telegram_user_id"]): (str(r["display_name"]), r["username"])
        for r in rows
        if isinstance(r["telegram_user_id"], int)
        and isinstance(r["display_name"], str)
        and (r["username"] is None or isinstance(r["username"], str))
    }


def _iter_raw_jsonl_lines(
    handle: BinaryIO,
    *,
    remaining_bytes: int,
    max_line_bytes: int = m.MAX_JSONL_LINE_BYTES,
) -> Iterator[tuple[bytes, bool]]:
    buf = bytearray()
    oversized = False
    while remaining_bytes and (chunk := handle.read(min(remaining_bytes, 65536))):
        remaining_bytes -= len(chunk)
        buf.extend(chunk)
        while (nl := buf.find(b"\n")) >= 0:
            line = bytes(buf[:nl]).rstrip(b"\r")
            del buf[: nl + 1]
            if oversized or len(line) > max_line_bytes:
                oversized = False
                yield b"", True
            else:
                yield line, False
        if oversized or len(buf) > max_line_bytes:
            buf.clear()
            oversized = True
    if oversized:
        yield b"", True
    elif buf:
        yield bytes(buf).rstrip(b"\r"), False


def _scan_jsonl_sync(
    path: Path,
    *,
    max_line_bytes: int = m.MAX_JSONL_LINE_BYTES,
    max_tail_bytes: int = m.MAX_JSONL_TAIL_BYTES,
) -> _JsonlScan:
    records: deque[dict[str, Any]] = deque(maxlen=m.MAX_ACCEPTED_JSONL_RECORDS)
    invalid = oversized = accepted = 0
    truncated = False
    with ExitStack() as stack:
        segments: list[tuple[BinaryIO, int, int]] = []
        remaining = max_tail_bytes
        seen: set[tuple[int, int]] = set()
        for segment in (path, path.with_suffix(path.suffix + ".1")):
            try:
                handle: BinaryIO = stack.enter_context(segment.open("rb"))
                stat = os.fstat(handle.fileno())
            except (OSError, ValueError):
                continue
            identity = (stat.st_dev, stat.st_ino)
            if identity in seen:
                continue
            seen.add(identity)
            offset = max(0, stat.st_size - remaining)
            remaining -= stat.st_size - offset
            truncated |= offset > 0
            segments.append((handle, offset, stat.st_size))
        if not segments:
            return _JsonlScan((), 0, 0, 0, unavailable=True)

        for handle, offset, end in reversed(segments):
            if offset:
                handle.seek(offset - 1)
                while (pos := handle.tell()) < end:
                    if not (chunk := handle.read(min(end - pos, 65536))):
                        break
                    if (nl := chunk.find(b"\n")) >= 0:
                        handle.seek(pos + nl + 1)
                        break
            lines = _iter_raw_jsonl_lines(
                handle,
                max_line_bytes=max_line_bytes,
                remaining_bytes=max(0, end - handle.tell()),
            )
            for raw_line, was_oversized in lines:
                if was_oversized:
                    oversized += 1
                    continue
                try:
                    decoded = json.loads(raw_line.decode("utf-8", errors="replace"))
                except (json.JSONDecodeError, RecursionError, TypeError, ValueError):
                    invalid += 1
                    continue
                if not isinstance(decoded, dict):
                    invalid += 1
                    continue
                accepted = min(m.MAX_ACCEPTED_JSONL_RECORDS, accepted + 1)
                records.append(decoded)
    return _JsonlScan(tuple(records), accepted, invalid, oversized, truncated=truncated)


def _tool_status(response: Mapping[str, Any]) -> str:
    for cand in (response, response.get("response")):
        if not isinstance(cand, Mapping):
            continue
        s = cand.get("status")
        if (isinstance(s, str) and s.lower() in {"error", "failed", "failure"}) or any(
            k in cand for k in ("error", "error_code", "errorCode")
        ):
            return "error"
    return "completed"


def _attachment_item(
    part: Mapping[str, Any], *, event: _EventRow, index: int
) -> JsonObject | None:
    keys = ("inline_data", "inlineData", "file_data", "fileData")
    att = next((part.get(k) for k in keys if k in part), None)
    if att is None:
        return None
    mime = (
        att.get("mime_type", att.get("mimeType")) if isinstance(att, Mapping) else None
    )
    return {
        "id": f"{event.event_id}:attachment:{index}",
        "timestamp": _iso_timestamp(event.timestamp),
        "type": "attachment",
        "mime_type": mime if isinstance(mime, str) and mime else "unknown",
    }


def _event_messages(event: _EventRow) -> list[JsonObject]:
    content = _as_dict(event.data.get("content"))
    parts = content.get("parts")
    if not isinstance(parts, list):
        return []
    author = str(event.data.get("author") or "").lower()
    role = "human" if content.get("role") == "user" or author == "user" else "model"
    ts = _iso_timestamp(event.timestamp)
    result: list[JsonObject] = []
    for idx, part in enumerate(parts):
        if not isinstance(part, Mapping) or part.get("thought"):
            continue
        if isinstance(text := part.get("text"), str) and text:
            result.append(
                {"id": event.event_id, "timestamp": ts, "role": role, "text": text}
            )
        if (att := _attachment_item(part, event=event, index=idx)) is not None:
            result.append(att)
        pairs = (
            ("function_call", "functionCall"),
            ("function_response", "functionResponse"),
        )
        for key, camel in pairs:
            call = part.get(key) or part.get(camel)
            if (
                isinstance(call, Mapping)
                and isinstance(nm := call.get("name"), str)
                and nm
            ):
                st = "requested" if key == "function_call" else _tool_status(call)
                result.append(
                    {
                        "id": f"{event.event_id}:tool:{idx}",
                        "timestamp": ts,
                        "type": "tool",
                        "name": nm,
                        "status": st,
                    }
                )
    return result


def _event_usage(event: _EventRow) -> tuple[int, int, int]:
    usage = event.data.get("usage_metadata") or event.data.get("usageMetadata")
    if not isinstance(usage, Mapping):
        return 0, 0, 0
    inp, out, tot = (
        _number(next((usage[k] for k in keys if k in usage), 0))
        for keys in _USAGE_KEY_GROUPS
    )
    return inp, out, tot or (inp + out)


def _money_value(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return round(num, 9) if math.isfinite(num) and num >= 0 else None


def _sum_or_none(values: list[float]) -> float | None:
    return round(sum(values), 9) if values else None


def _event_cost(event: _EventRow) -> dict[str, Any] | None:
    def as_map(val: Any) -> Mapping[str, Any] | None:
        if isinstance(val, str):
            parsed, bad = _parse_json_object(val)
            return None if bad else parsed
        return val if isinstance(val, Mapping) else None

    meta = as_map(event.data.get("custom_metadata") or event.data.get("customMetadata"))
    if meta is None:
        return None
    raw = meta.get(COST_METADATA_KEY) or meta.get("blacki_cost")
    cost_keys = ("cost_usd", "upstream_cost_usd", "estimated_cost_usd", "cost_kind")
    if raw is None and any(k in meta for k in cost_keys):
        raw = meta
    raw_cost = as_map(raw)
    if raw_cost is None:
        return None
    cost = _money_value(raw_cost.get("cost_usd", raw_cost.get("cost")))
    up = _money_value(
        raw_cost.get("upstream_cost_usd", raw_cost.get("upstream_inference_cost"))
    )
    est = _money_value(raw_cost.get("estimated_cost_usd", raw_cost.get("estimate")))
    if (
        cost is None
        and up is None
        and est is None
        and str(raw_cost.get("cost_kind", "unknown")) != "unknown"
    ):
        return None
    return {
        "cost_usd": cost,
        "upstream_cost_usd": up,
        "estimated_cost_usd": est,
        "cost_kind": str(raw_cost.get("cost_kind", "reported")),
        "cost_source": str(raw_cost.get("cost_source", "event_metadata")),
    }


def _event_cost_summary(
    events: Iterable[_EventRow],
    *,
    since: float | None = None,
    until: float | None = None,
) -> dict[str, Any]:
    if until is None:
        until = datetime.now(tz=UTC).timestamp()
    records = usage_records = inp = out = tot = 0
    buckets: dict[str, list[float]] = {
        "cost_usd": [],
        "estimated_cost_usd": [],
        "upstream_cost_usd": [],
    }
    for event in events:
        if not _in_window(event.timestamp, since, until):
            continue
        ci, co, ct = _event_usage(event)
        usage_records += int(bool(ci or co or ct))
        inp, out, tot = inp + ci, out + co, tot + ct
        if (cost := _event_cost(event)) is None:
            continue
        records += 1
        for k, b in buckets.items():
            if cost[k] is not None:
                b.append(cost[k])
    return {
        "records": records,
        "reported_records": len(buckets["cost_usd"]),
        "estimated_records": len(buckets["estimated_cost_usd"]),
        "usage_records": usage_records,
        "input_tokens": inp,
        "output_tokens": out,
        "total_tokens": tot,
        **{k: _sum_or_none(b) for k, b in buckets.items()},
    }


def _ledger_cost_summary(s: LedgerSummary) -> dict[str, Any]:
    return {
        "records": s.records,
        "reported_records": s.reported_records,
        "estimated_records": s.estimated_records,
        "usage_records": s.records,
        "input_tokens": s.input_tokens,
        "output_tokens": s.output_tokens,
        "total_tokens": s.total_tokens,
        "cost_usd": fixed_cost_to_usd(s.cost_nano_usd),
        "upstream_cost_usd": fixed_cost_to_usd(s.upstream_cost_nano_usd),
        "estimated_cost_usd": fixed_cost_to_usd(s.estimated_cost_nano_usd),
    }


def _cost_coverage(summary: Mapping[str, Any]) -> float | None:
    denom = max(int(summary.get("records", 0)), int(summary.get("usage_records", 0)))
    if denom <= 0:
        return None
    return round(int(summary.get("reported_records", 0)) / denom, 4)


def _cost_fields(cum: Mapping[str, Any], mon: Mapping[str, Any]) -> JsonObject:
    cost, est = cum.get("cost_usd"), cum.get("estimated_cost_usd")
    source = (
        "reported"
        if cost is not None
        else "estimated"
        if est is not None
        else "upstream_only"
        if cum.get("upstream_cost_usd") is not None
        else "unavailable"
        if cum.get("usage_records", 0)
        else "none"
    )
    return {
        "cost_usd": cost,
        "cumulative_cost_usd": cost,
        "monthly_cost_usd": mon.get("cost_usd"),
        "provider_cost_usd": cum.get("upstream_cost_usd"),
        "monthly_provider_cost_usd": mon.get("upstream_cost_usd"),
        "estimated_cost_usd": est,
        "monthly_estimated_cost_usd": mon.get("estimated_cost_usd"),
        "cost_records": cum.get("reported_records", 0),
        "usage_records": cum.get("usage_records", 0),
        "cost_coverage": _cost_coverage(cum),
        "cost_source": source,
    }


def _month_start(now: float) -> float:
    cur = datetime.fromtimestamp(now, tz=UTC)
    return datetime(cur.year, cur.month, 1, tzinfo=UTC).timestamp()


def _event_is_error(event: _EventRow) -> bool:
    keys = ("error_code", "errorCode", "error_message", "errorMessage", "error")
    return any(event.data.get(k) for k in keys)


def _latency_summary(values: Iterable[float]) -> dict[str, float]:
    ordered = sorted(values)
    if not ordered:
        return {"average": 0.0, "p95": 0.0, "max": 0.0}
    p95 = ordered[min(len(ordered) - 1, math.ceil(len(ordered) * 0.95) - 1)]
    avg = round(sum(ordered) / len(ordered), 2)
    return {"average": avg, "p95": round(p95, 2), "max": round(ordered[-1], 2)}


def _event_stats(events: Iterable[_EventRow]) -> dict[str, Any]:
    inv_ts: dict[str, list[float]] = defaultdict(list)
    inp = out = tot = errors = messages = 0
    err_invs: set[str] = set()
    for event in events:
        messages += sum(1 for item in _event_messages(event) if item.get("role"))
        if event.invocation_id and event.timestamp is not None:
            inv_ts[event.invocation_id].append(event.timestamp)
        ci, co, ct = _event_usage(event)
        inp, out, tot = inp + ci, out + co, tot + ct
        if _event_is_error(event):
            errors += 1
            if event.invocation_id:
                err_invs.add(event.invocation_id)
    lats = [(max(ts) - min(ts)) * 1000 for ts in inv_ts.values() if len(ts) > 1]
    return {
        "messages": messages,
        "invocations": len(inv_ts),
        "input_tokens": inp,
        "output_tokens": out,
        "tokens": tot,
        "errors": errors,
        "request_errors": len(err_invs),
        "latency_ms": _latency_summary(lats),
    }


def _session_version(session_id: str) -> tuple[str, int | None]:
    if (match := _SESSION_VERSION_RE.match(session_id)) is None:
        return session_id, None
    try:
        return match.group("prefix"), int(match.group("version"))
    except ValueError:
        return session_id, None


def _session_sort_key(s: _SessionRow) -> tuple[int, float, str]:
    _, ver = _session_version(s.session_id)
    return (ver if ver is not None else -1, s.updated_at or 0.0, s.session_id)


def _event_sort_key(event: _EventRow) -> tuple[float, str]:
    return (event.timestamp or 0.0, event.event_id)


def _session_item(
    session: _SessionRow,
    events: Iterable[_EventRow],
    *,
    is_current: bool,
    retained_session_ids: list[str],
    cost_fields: Mapping[str, Any] | None = None,
) -> JsonObject:
    evs = list(events)
    _, ver = _session_version(session.session_id)
    stats = _event_stats(evs)
    if cost_fields is None:
        now = datetime.now(tz=UTC).timestamp()
        cost_fields = _cost_fields(
            _event_cost_summary(evs, until=now),
            _event_cost_summary(evs, since=_month_start(now), until=now),
        )
    return {
        "id": session.session_id,
        "session_id": session.session_id,
        "user_id": session.user_id,
        "version": ver,
        "generation": ver,
        "reset_generation": max(0, ver - 1) if ver is not None else None,
        "is_current": is_current,
        "retained_history": bool(retained_session_ids),
        "retained_session_ids": retained_session_ids,
        "created_at": _iso_timestamp(session.created_at),
        "updated_at": _iso_timestamp(session.updated_at),
        "event_count": len(evs),
        "message_count": stats["messages"],
        "invocation_count": stats["invocations"],
        "input_tokens": stats["input_tokens"],
        "output_tokens": stats["output_tokens"],
        "tokens": stats["tokens"],
        "error_count": stats["errors"],
        "latency_ms": stats["latency_ms"],
        **cost_fields,
    }


def _window_bounds(window: str | None) -> tuple[str, float | None, float, list[str]]:
    now = datetime.now(tz=UTC).timestamp()
    val = str(window or "24h").strip().lower()
    if val == "all":
        return val, None, now, []
    if (match := _WINDOW_RE.match(val)) is None:
        return "24h", now - 86400, now, ["Unknown window; using 24h."]
    unit = {"h": 3600, "d": 86400, "w": 604800}[match["unit"]]
    return val, now - min(int(match["count"]) * unit, 31536000), now, []


def _in_window(ts: float | None, since: float | None, until: float) -> bool:
    return ts is not None and (since is None or ts >= since) and ts <= until


def _activity_series(
    events: Iterable[_EventRow], *, since: float | None, until: float, window: str
) -> list[JsonObject]:
    evs = list(events)
    if since is None:
        ts_list = [e.timestamp for e in evs if e.timestamp is not None]
        start = min(ts_list) if ts_list else until - 86400
        end = max(until, start + 3600)
        count = min(24, max(1, math.ceil((end - start) / 3600)))
    else:
        start, end = since, until
        n = int(window[:-1] or "0")
        small = (window.endswith("h") and n <= 24) or (window.endswith("d") and n <= 30)
        count = max(1, n) if small else 24
    width = max((end - start) / count, 1.0)
    buckets: list[dict[str, Any]] = [
        {
            "timestamp": _iso_timestamp(start + i * width),
            "messages": 0,
            "invocations": set(),
            "tokens": 0,
            "errors": 0,
        }
        for i in range(count)
    ]
    for event in evs:
        if not _in_window(event.timestamp, since, until) or event.timestamp is None:
            continue
        b = buckets[min(count - 1, max(0, int((event.timestamp - start) / width)))]
        b["messages"] += sum(1 for item in _event_messages(event) if item.get("role"))
        if event.invocation_id:
            b["invocations"].add(event.invocation_id)
        b["tokens"] += _event_usage(event)[2]
        b["errors"] += int(_event_is_error(event))
    return [{**b, "invocations": len(b["invocations"])} for b in buckets]


def _scan_warning(scan: _JsonlScan, *, missing: str) -> list[str]:
    checks = (
        (scan.unavailable, missing),
        (bool(scan.invalid), "Some log records were malformed and were skipped."),
        (bool(scan.oversized), "Some log records exceeded the 1 MiB line limit."),
        (scan.truncated, "Only the most recent log tail was scanned."),
        (
            scan.accepted >= m.MAX_ACCEPTED_JSONL_RECORDS,
            "The log scan reached its safety limit.",
        ),
    )
    return [msg for active, msg in checks if active]


def _otel_id(value: Any) -> Any:
    return value[2:] if isinstance(value, str) and value.startswith("0x") else value


def _log_item(record: dict[str, Any]) -> JsonObject:
    item: JsonObject = dict(record)
    if (ts := _parse_timestamp(record.get("timestamp"))) is not None:
        item["timestamp"] = _iso_timestamp(ts)
    level = record.get("severity_text", record.get("level"))
    if isinstance(level, str) and level:
        item["level"] = level.upper()
    if "body" in record or "event_name" in record:
        body, ename = record.get("body"), record.get("event_name")
        item["message"] = (
            ename
            if body is None and isinstance(ename, str) and ename
            else body
            if isinstance(body, str)
            else json.dumps(body, ensure_ascii=False)
        )
    scope = record.get("instrumentation_scope")
    if isinstance(scope, Mapping) and isinstance(scope.get("name"), str):
        item["logger"] = scope["name"]
    elif isinstance(record.get("name"), str):
        item["logger"] = record["name"]
    for key in ("trace_id", "span_id"):
        if key in item:
            val = _otel_id(item[key])
            item[key] = None if isinstance(val, str) and not val.strip("0") else val
    return item


def _trace_time(record: Mapping[str, Any], key: str) -> float | None:
    val = record.get(key)
    if val is None:
        val = record.get("startTime" if key == "start_time" else "endTime")
    return _parse_timestamp(val)


def _attributes(value: Any) -> JsonObject:
    return {str(k): v for k, v in value.items()} if isinstance(value, Mapping) else {}


def _trace_item(record: dict[str, Any]) -> JsonObject | None:
    ctx = _as_dict(record.get("context"))

    def id_field(k: str, ck: str) -> Any:
        return _otel_id(record.get(k) or record.get(ck) or ctx.get(k) or ctx.get(ck))

    trace_id = id_field("trace_id", "traceId")
    if not isinstance(trace_id, str) or not trace_id:
        return None
    span_id = id_field("span_id", "spanId")
    parent_id = id_field("parent_id", "parentId")
    start, end = _trace_time(record, "start_time"), _trace_time(record, "end_time")
    dur = (
        (end - start) * 1000
        if start is not None and end is not None and end >= start
        else 0.0
    )
    status = record.get("status")
    code = (
        status.get("status_code", status.get("statusCode"))
        if isinstance(status, Mapping)
        else status
    )
    kind, raw_ev = record.get("kind"), record.get("events")
    attrs = _attributes(record.get("attributes"))
    return {
        "trace_id": trace_id,
        "span_id": span_id if isinstance(span_id, str) else None,
        "parent_span_id": parent_id if isinstance(parent_id, str) else None,
        "name": record["name"] if isinstance(record.get("name"), str) else "span",
        "kind": str(kind).removeprefix("SpanKind.") if kind is not None else None,
        "start_time": _iso_timestamp(start),
        "end_time": _iso_timestamp(end),
        "duration_ms": round(dur, 2),
        "status": str(code or "UNSET").upper(),
        "span_count": 1,
        "spans": 1,
        "attributes": attrs,
        "cost_usd": _money_value(attrs.get("gen_ai.usage.cost")),
        "estimated_cost_usd": _money_value(attrs.get("gen_ai.usage.cost_estimate")),
        "upstream_cost_usd": _money_value(
            attrs.get("gen_ai.cost.upstream_inference_cost")
        ),
        "cost_source": attrs.get("gen_ai.cost.source"),
        "events": [
            {
                "name": e["name"],
                "timestamp": _iso_timestamp(_parse_timestamp(e.get("timestamp"))),
                "attributes": _attributes(e.get("attributes")),
            }
            for e in (raw_ev[:100] if isinstance(raw_ev, list) else [])
            if isinstance(e, Mapping) and isinstance(e.get("name"), str)
        ],
    }


def _trace_matches(item: JsonObject, search: str) -> bool:
    if not search:
        return True
    blob = json.dumps(item, ensure_ascii=False, sort_keys=True).lower()
    return search.lower() in blob


def _trace_ts(item: Mapping[str, Any]) -> float | None:
    start = _parse_timestamp(item.get("start_time"))
    return start if start is not None else _parse_timestamp(item.get("end_time"))


def _trace_sort_key(item: Mapping[str, Any]) -> float:
    return ts if (ts := _trace_ts(item)) is not None else float("-inf")


def _trace_summary(spans: list[JsonObject]) -> JsonObject:
    ordered = sorted(spans, key=_trace_sort_key, reverse=True)
    latest = ordered[0]

    def vals(key: str, parse: Callable[[Any], float | None]) -> list[float]:
        return [v for s in spans if (v := parse(s.get(key))) is not None]

    start = min(vals("start_time", _parse_timestamp), default=None)
    end = max(vals("end_time", _parse_timestamp), default=None)
    dur = (end - start) * 1000 if start is not None and end is not None else 0.0
    attrs: JsonObject = {}
    for span in reversed(ordered):
        if isinstance(raw := span.get("attributes"), Mapping):
            attrs.update(raw)
    statuses = [str(s.get("status", "UNSET")).upper() for s in ordered]
    has_err = any(s in {"ERROR", "FAILED", "FAILURE"} for s in statuses)
    return {
        "trace_id": latest.get("trace_id"),
        "span_id": latest.get("span_id"),
        "parent_span_id": latest.get("parent_span_id"),
        "name": latest.get("name", "span"),
        "kind": latest.get("kind"),
        "start_time": _iso_timestamp(start),
        "end_time": _iso_timestamp(end),
        "duration_ms": round(max(0.0, dur), 2),
        "status": "ERROR" if has_err else statuses[0],
        "span_count": len(spans),
        "spans": len(spans),
        "attributes": attrs,
        "cost_usd": _sum_or_none(vals("cost_usd", _money_value)),
        "estimated_cost_usd": _sum_or_none(vals("estimated_cost_usd", _money_value)),
        "upstream_cost_usd": _sum_or_none(vals("upstream_cost_usd", _money_value)),
        "events": [],
    }


def _trace_groups(
    spans: Iterable[JsonObject],
) -> list[tuple[JsonObject, list[JsonObject]]]:
    grouped: dict[str, list[JsonObject]] = defaultdict(list)
    for span in spans:
        if isinstance(tid := span.get("trace_id"), str) and tid:
            grouped[tid].append(span)
    groups = [(_trace_summary(members), members) for members in grouped.values()]
    groups.sort(key=lambda g: _trace_sort_key(g[0]), reverse=True)
    return groups


def _trace_latency_stats(
    groups: Iterable[tuple[JsonObject, list[JsonObject]]],
) -> dict[str, float]:
    return _latency_summary(
        float(s["duration_ms"])
        for s, _ in groups
        if isinstance(s.get("duration_ms"), (int, float))
        and float(s["duration_ms"]) >= 0
    )


def _resolve_costs(
    ledger: UsageLedgerSnapshot,
    cum_map: Mapping[Any, LedgerSummary],
    mon_map: Mapping[Any, LedgerSummary],
    key: Any,
    events: Iterable[_EventRow],
    month_start: float,
    now: float,
) -> JsonObject:
    if ledger.available:
        return _cost_fields(
            _ledger_cost_summary(cum_map.get(key, LedgerSummary())),
            _ledger_cost_summary(mon_map.get(key, LedgerSummary())),
        )
    ev_list = list(events)
    return _cost_fields(
        _event_cost_summary(ev_list, until=now),
        _event_cost_summary(ev_list, since=month_start, until=now),
    )


def scan_traces_sync(path: Path) -> _JsonlScan:
    """Scan the newest spans in the trace file."""
    return _scan_jsonl_sync(
        path,
        max_line_bytes=m.MAX_TRACE_JSONL_LINE_BYTES,
        max_tail_bytes=m.MAX_TRACE_JSONL_TAIL_BYTES,
    )


class DashboardStore:
    """Read-only adapter over ADK sessions and local JSONL telemetry."""

    def __init__(
        self,
        session_db_path: Path,
        log_dir: Path,
        app_name: str = "blacki",
        identity_db_path: Path | None = None,
        cost_ledger_path: Path | None = None,
    ) -> None:
        self.session_db_path = Path(session_db_path)
        self.log_dir = Path(log_dir)
        self.app_name = str(app_name)
        self.identity_db_path = Path(identity_db_path) if identity_db_path else None
        self.cost_ledger_path = (
            Path(cost_ledger_path)
            if cost_ledger_path is not None
            else self.log_dir / "blacki-costs.db"
        )

    async def _snapshot(self) -> _Snapshot:
        return await asyncio.to_thread(
            _load_snapshot_sync, self.session_db_path, self.app_name
        )

    async def _cost_ledger(
        self, *, selected_since: float | None, selected_until: float
    ) -> UsageLedgerSnapshot:
        now = datetime.now(tz=UTC).timestamp()
        return await asyncio.to_thread(
            read_usage_ledger,
            self.cost_ledger_path,
            selected_since=selected_since,
            selected_until=selected_until,
            month_start=_month_start(now),
            now=now,
        )

    async def get_overview(self, window: str) -> JsonObject:
        snapshot, log_scan, trace_scan = await asyncio.gather(
            self._snapshot(),
            asyncio.to_thread(_scan_jsonl_sync, self.log_dir / "blacki-telemetry.log"),
            asyncio.to_thread(scan_traces_sync, self.log_dir / "blacki-traces.log"),
        )
        log_items = [_log_item(r) for r in log_scan.records]
        trace_spans = [item for r in trace_scan.records if (item := _trace_item(r))]
        norm_window, since, until, win_warnings = _window_bounds(window)
        if since is None:
            raw_ts = (
                [e.timestamp for e in snapshot.events]
                + [s.updated_at for s in snapshot.sessions]
                + [_parse_timestamp(i.get("timestamp")) for i in log_items]
                + [_trace_ts(i) for i in trace_spans]
            )
            until = max([until, *(v for v in raw_ts if v is not None)])

        sel_ev = [e for e in snapshot.events if _in_window(e.timestamp, since, until)]
        sel_sess = [
            s
            for s in snapshot.sessions
            if s.updated_at is None or _in_window(s.updated_at, since, until)
        ]
        sel_users = {s.user_id for s in sel_sess} | {e.user_id for e in sel_ev}
        stats = _event_stats(sel_ev)
        month_start = _month_start(datetime.now(tz=UTC).timestamp())
        ledger = await self._cost_ledger(selected_since=since, selected_until=until)
        if ledger.available:
            sel_c = _ledger_cost_summary(ledger.selected)
            cum_c = _ledger_cost_summary(ledger.cumulative)
            mon_c = _ledger_cost_summary(ledger.monthly)
            mon_u = {
                k: _ledger_cost_summary(v) for k, v in ledger.monthly_users.items()
            }
        else:
            sel_c = _event_cost_summary(sel_ev, since=since, until=until)
            cum_c = _event_cost_summary(snapshot.events, until=until)
            mon_c = _event_cost_summary(snapshot.events, since=month_start, until=until)
            by_u: dict[str, list[_EventRow]] = defaultdict(list)
            for ev in snapshot.events:
                by_u[ev.user_id].append(ev)
            mon_u = {
                u: _event_cost_summary(evs, since=month_start, until=until)
                for u, evs in by_u.items()
            }

        sel_logs = [
            i
            for i in log_items
            if _in_window(_parse_timestamp(i.get("timestamp")), since, until)
        ]
        sel_spans = [i for i in trace_spans if _in_window(_trace_ts(i), since, until)]
        t_groups = _trace_groups(sel_spans)
        t_lat = _trace_latency_stats(t_groups)
        cost_kind = (
            "reported"
            if sel_c["cost_usd"] is not None
            else "estimated"
            if sel_c["estimated_cost_usd"] is not None
            else "unavailable"
            if sel_c["usage_records"]
            else "none"
        )
        u_vals = [
            float(
                s["cost_usd"]
                if s.get("cost_usd") is not None
                else s["estimated_cost_usd"]
            )
            for s in mon_u.values()
            if s.get("cost_usd") is not None or s.get("estimated_cost_usd") is not None
        ]
        avg_mon = round(sum(u_vals) / len(u_vals), 9) if u_vals else None
        cov = _cost_coverage(sel_c)
        reqs = stats["invocations"]
        stats.update(
            {
                "cost_usd": sel_c["cost_usd"],
                "cumulative_cost_usd": cum_c["cost_usd"],
                "monthly_cost_usd": mon_c["cost_usd"],
                "provider_cost_usd": sel_c["upstream_cost_usd"],
                "cumulative_provider_cost_usd": cum_c["upstream_cost_usd"],
                "monthly_provider_cost_usd": mon_c["upstream_cost_usd"],
                "estimated_cost_usd": sel_c["estimated_cost_usd"],
                "cumulative_estimated_cost_usd": cum_c["estimated_cost_usd"],
                "monthly_estimated_cost_usd": mon_c["estimated_cost_usd"],
                "cost_records": sel_c["reported_records"],
                "cost_usage_records": sel_c["usage_records"],
                "cost_coverage": cov,
                "cost_kind": cost_kind,
                "monthly_cost_users": len(u_vals),
                "average_user_monthly_cost_usd": avg_mon,
                "cost_available": ledger.available or bool(sel_c["records"]),
                "cost": {
                    "window_usd": sel_c["cost_usd"],
                    "cumulative_usd": cum_c["cost_usd"],
                    "monthly_usd": mon_c["cost_usd"],
                    "estimated_window_usd": sel_c["estimated_cost_usd"],
                    "estimated_cumulative_usd": cum_c["estimated_cost_usd"],
                    "estimated_monthly_usd": mon_c["estimated_cost_usd"],
                    "average_user_monthly_usd": avg_mon,
                    "monthly_users": len(u_vals),
                    "coverage": cov,
                    "kind": cost_kind,
                    "source": "ledger" if ledger.available else "event_metadata",
                },
                "users": len(sel_users),
                "active_users": len(sel_users),
                "user_count": len(sel_users),
                "sessions": len(sel_sess),
                "session_count": len(sel_sess),
                "reset_sessions": sum(
                    1 for s in sel_sess if (_session_version(s.session_id)[1] or 0) > 1
                ),
                "requests": reqs,
                "request_count": reqs,
                "log_records": len(sel_logs),
                "trace_spans": len(sel_spans),
                "traces": len(t_groups),
                "trace_count": len(t_groups),
                "avg_latency_ms": t_lat["average"],
                "average_latency_ms": t_lat["average"],
                "p95_latency_ms": t_lat["p95"],
                "trace_latency_ms": t_lat,
                "log_errors": sum(
                    1
                    for i in sel_logs
                    if str(i.get("level", "")).upper() in {"ERROR", "CRITICAL"}
                ),
                "trace_errors": sum(
                    1
                    for s, _ in t_groups
                    if str(s.get("status", "")).upper() == "ERROR"
                ),
                "errors": stats["request_errors"],
                "error_rate": stats["request_errors"] / reqs if reqs else 0.0,
            }
        )
        warnings = list(
            dict.fromkeys(
                [
                    *snapshot.warnings,
                    *_scan_warning(log_scan, missing=m.MISSING_TELEMETRY_WARNING),
                    *_scan_warning(trace_scan, missing=m.MISSING_TRACES_WARNING),
                    *win_warnings,
                    *ledger.warnings,
                ]
            )
        )
        activity = _activity_series(
            sel_ev, since=since, until=until, window=norm_window
        )
        return {
            "window": norm_window,
            "from": _iso_timestamp(since),
            "to": _iso_timestamp(until),
            "stats": stats,
            "counts": stats,
            "metrics": stats,
            "activity": activity,
            "degraded": bool(warnings),
            "warnings": warnings,
            **{k: stats[k] for k in _OVERVIEW_ALIASES},
        }

    async def list_users(self, search: str, limit: int, offset: int) -> JsonObject:
        snapshot = await self._snapshot()
        now = datetime.now(tz=UTC).timestamp()
        month_start = _month_start(now)
        ledger = await self._cost_ledger(selected_since=None, selected_until=now)
        identities = (
            await asyncio.to_thread(
                _load_telegram_identities_sync, self.identity_db_path
            )
            if self.identity_db_path is not None
            else {}
        )
        query = m.bounded_search(search).lower()
        user_ids = sorted(
            {s.user_id for s in snapshot.sessions}
            | {e.user_id for e in snapshot.events}
            | (set(ledger.users) if ledger.available else set())
        )
        items: list[JsonObject] = []
        for uid in user_ids:
            match = _TELEGRAM_DIRECT_USER_ID_RE.match(uid)
            ident = identities.get(int(match["user_id"])) if match else None
            display, uname = ident if ident else (None, None)
            searchable = " ".join(i for i in (display, uname) if i).lower()
            if query and query not in uid.lower() and query not in searchable:
                continue
            sessions = sorted(
                (s for s in snapshot.sessions if s.user_id == uid),
                key=_session_sort_key,
                reverse=True,
            )
            evs = [e for e in snapshot.events if e.user_id == uid]
            stats = _event_stats(evs)
            latest = sessions[0] if sessions else None
            vers = [
                v
                for s in sessions
                if (v := _session_version(s.session_id)[1]) is not None
            ]
            costs = _resolve_costs(
                ledger, ledger.users, ledger.monthly_users, uid, evs, month_start, now
            )
            items.append(
                {
                    "user_id": uid,
                    "display_name": display,
                    "username": uname,
                    "session_count": len(sessions),
                    "reset_count": max(0, max(vers, default=1) - 1),
                    "retained_history": len(sessions) > 1,
                    "latest_session_id": latest.session_id if latest else None,
                    "latest_update_at": (
                        _iso_timestamp(latest.updated_at) if latest else None
                    ),
                    "message_count": stats["messages"],
                    "invocation_count": stats["invocations"],
                    "tokens": stats["tokens"],
                    "error_count": stats["errors"],
                    **costs,
                }
            )
        lim, off = m.clamp_limit(limit), m.clamp_offset(offset)
        return m.page_result(
            items[off : off + lim],
            total=len(items),
            limit=lim,
            offset=off,
            warnings=[*snapshot.warnings, *ledger.warnings],
        )

    async def list_sessions(self, user_id: str, limit: int, offset: int) -> JsonObject:
        snapshot = await self._snapshot()
        now = datetime.now(tz=UTC).timestamp()
        month_start = _month_start(now)
        ledger = await self._cost_ledger(selected_since=None, selected_until=now)
        selected = sorted(
            (s for s in snapshot.sessions if s.user_id == user_id),
            key=_session_sort_key,
            reverse=True,
        )
        grouped: dict[tuple[str, str], list[_EventRow]] = defaultdict(list)
        for ev in snapshot.events:
            grouped[(ev.user_id, ev.session_id)].append(ev)
        for evs in grouped.values():
            evs.sort(key=_event_sort_key)
        latest = selected[0].session_id if selected else None
        retained = [s.session_id for s in selected[1:]]
        items = [
            _session_item(
                s,
                evs := grouped.get((user_id, s.session_id), []),
                is_current=s.session_id == latest,
                retained_session_ids=retained,
                cost_fields=_resolve_costs(
                    ledger,
                    ledger.sessions,
                    ledger.monthly_sessions,
                    (user_id, s.session_id),
                    evs,
                    month_start,
                    now,
                ),
            )
            for s in selected
        ]
        lim, off = m.clamp_limit(limit), m.clamp_offset(offset)
        return m.page_result(
            items[off : off + lim],
            total=len(items),
            limit=lim,
            offset=off,
            warnings=[*snapshot.warnings, *ledger.warnings],
        )

    async def get_session(self, user_id: str, session_id: str) -> JsonObject | None:
        snapshot = await self._snapshot()
        user_sessions = sorted(
            (s for s in snapshot.sessions if s.user_id == user_id),
            key=_session_sort_key,
            reverse=True,
        )
        session = next((s for s in user_sessions if s.session_id == session_id), None)
        if session is None:
            return None
        evs = sorted(
            (
                e
                for e in snapshot.events
                if e.user_id == user_id and e.session_id == session_id
            ),
            key=_event_sort_key,
        )
        now = datetime.now(tz=UTC).timestamp()
        ledger = await self._cost_ledger(selected_since=None, selected_until=now)
        retained = [s.session_id for s in user_sessions if s.session_id != session_id]
        costs = _resolve_costs(
            ledger,
            ledger.sessions,
            ledger.monthly_sessions,
            (user_id, session_id),
            evs,
            _month_start(now),
            now,
        )
        item = _session_item(
            session,
            evs,
            is_current=session.session_id == user_sessions[0].session_id,
            retained_session_ids=retained,
            cost_fields=costs,
        )
        item["messages"] = [msg for e in evs for msg in _event_messages(e)]
        item["degraded"] = bool(snapshot.warnings)
        item["warnings"] = [*snapshot.warnings, *ledger.warnings]
        return item

    async def list_logs(self, level: str | None, search: str, limit: int) -> JsonObject:
        query = m.bounded_search(search).lower()
        wanted = str(level).upper() if level else ""
        log_path = self.log_dir / "blacki-telemetry.log"
        scan = await asyncio.to_thread(_scan_jsonl_sync, log_path)
        items = [
            item
            for item in (_log_item(r) for r in scan.records)
            if (not wanted or str(item.get("level", "")).upper() == wanted)
            and (
                not query
                or query in json.dumps(item, ensure_ascii=False, sort_keys=True).lower()
            )
        ]
        items.sort(
            key=lambda i: (
                ts
                if (ts := _parse_timestamp(i.get("timestamp"))) is not None
                else float("-inf")
            ),
            reverse=True,
        )
        lim = m.clamp_limit(limit, maximum=m.MAX_LOG_PAGE_SIZE)
        warns = _scan_warning(scan, missing=m.MISSING_TELEMETRY_WARNING)
        return m.page_result(
            items[:lim], total=len(items), limit=lim, offset=0, warnings=warns
        )

    async def list_traces(
        self, status: str | None, search: str, limit: int
    ) -> JsonObject:
        query = m.bounded_search(search)
        wanted = str(status).upper() if status else ""
        trace_path = self.log_dir / "blacki-traces.log"
        scan = await asyncio.to_thread(scan_traces_sync, trace_path)
        spans = (item for r in scan.records if (item := _trace_item(r)))
        items = [
            summary
            for summary, members in _trace_groups(spans)
            if (not wanted or str(summary.get("status", "")).upper() == wanted)
            and (
                not query
                or _trace_matches(summary, query)
                or any(_trace_matches(s, query) for s in members)
            )
        ]
        lim = m.clamp_limit(limit, maximum=m.MAX_TRACE_PAGE_SIZE)
        warns = _scan_warning(scan, missing=m.MISSING_TRACES_WARNING)
        return m.page_result(
            items[:lim], total=len(items), limit=lim, offset=0, warnings=warns
        )

    async def get_trace(self, trace_id: str) -> JsonObject | None:
        trace_path = self.log_dir / "blacki-traces.log"
        scan = await asyncio.to_thread(scan_traces_sync, trace_path)
        requested = str(trace_id)
        spans = (
            item
            for r in scan.records
            if (item := _trace_item(r)) and item.get("trace_id") == requested
        )
        groups = _trace_groups(spans)
        if not groups:
            return None
        summary, members = groups[0]
        ordered = sorted(members, key=_trace_sort_key, reverse=True)
        warnings = _scan_warning(scan, missing=m.MISSING_TRACES_WARNING)
        return {
            **summary,
            "spans": ordered,
            "span_count": len(ordered),
            "degraded": bool(warnings),
            "warnings": warnings,
        }
