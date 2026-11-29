"""Read-only data access for Blacki's local observability dashboard.

The ADK session database is an implementation detail and its schema has
changed over time.  This module therefore reads only the small set of stable
columns needed by the dashboard and adapts both the current JSON event shape
and the older column-based shape.  All database and JSONL work happens in
worker threads so FastAPI's event loop remains responsive.
"""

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

from ..observability.ledger import (
    LedgerSummary,
    UsageLedgerSnapshot,
    fixed_cost_to_usd,
    read_usage_ledger,
)
from .models import (
    DEGRADED_DATABASE_WARNING,
    MAX_ACCEPTED_JSONL_RECORDS,
    MAX_DATABASE_ROWS,
    MAX_JSONL_LINE_BYTES,
    MAX_JSONL_TAIL_BYTES,
    MAX_LOG_PAGE_SIZE,
    MAX_TRACE_JSONL_LINE_BYTES,
    MAX_TRACE_JSONL_TAIL_BYTES,
    MAX_TRACE_PAGE_SIZE,
    MISSING_EVENTS_WARNING,
    MISSING_TELEMETRY_WARNING,
    MISSING_TRACES_WARNING,
    JsonObject,
    bounded_search,
    clamp_limit,
    clamp_offset,
    page_result,
)

_SESSION_VERSION_RE = re.compile(r"^(?P<prefix>.+)-v(?P<version>[0-9]+)$")
_TELEGRAM_DIRECT_USER_ID_RE = re.compile(r"^telegram-chat-(?P<user_id>[0-9]+)$")
_WINDOW_RE = re.compile(r"^(?P<count>[0-9]{1,4})(?P<unit>[hdw])$")
_MIN_TIMESTAMP_SECONDS = -62_135_596_800.0  # datetime year 1
_MAX_TIMESTAMP_SECONDS = 253_402_300_799.999999  # datetime year 9999
COST_METADATA_KEY = "blacki.cost"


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


def _parse_timestamp(value: Any) -> float | None:
    """Parse ADK/SQLite timestamps without raising on damaged rows."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, str):
        text = value.strip()
        try:
            return _normalize_epoch_seconds(float(text))
        except ValueError:
            pass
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


def _normalize_epoch_seconds(value: float) -> float | None:
    """Normalize common epoch units and reject values outside datetime."""
    try:
        if not math.isfinite(value):
            return None
        magnitude = abs(value)
        if magnitude >= 1e18:
            value /= 1e9
        elif magnitude >= 1e15:
            value /= 1e6
        elif magnitude >= 1e12:
            value /= 1e3
    except (OverflowError, TypeError, ValueError):
        return None
    if not _MIN_TIMESTAMP_SECONDS <= value <= _MAX_TIMESTAMP_SECONDS:
        return None
    return value


def _iso_timestamp(timestamp: float | None) -> str | None:
    if timestamp is None:
        return None
    normalized = _normalize_epoch_seconds(timestamp)
    if normalized is None:
        return None
    try:
        return datetime.fromtimestamp(normalized, tz=UTC).isoformat()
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
    """Return an object and whether the stored value was malformed."""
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
    if not isinstance(decoded, dict):
        return {}, True
    return decoded, False


def _row_value(row: sqlite3.Row, name: str) -> Any:
    try:
        return row[name]
    except (IndexError, KeyError):
        return None


def _table_columns(connection: sqlite3.Connection, table: str) -> set[str]:
    rows = connection.execute(f"PRAGMA table_info({table})").fetchall()
    return {str(row[1]) for row in rows}


@contextmanager
def _readonly_connection(path: Path) -> Iterator[sqlite3.Connection]:
    # mode=ro and query_only keep the dashboard from creating tables, running
    # migrations, or mutating the bot's active databases.
    uri = f"file:{quote(path.resolve().as_posix(), safe='/')}?mode=ro"
    connection = sqlite3.connect(uri, uri=True, timeout=1.0, isolation_level=None)
    try:
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA query_only = ON")
        yield connection
    finally:
        connection.close()


def _select_table_rows(
    connection: sqlite3.Connection,
    *,
    table: str,
    columns: set[str],
    where: str,
    parameters: tuple[Any, ...],
    order_by: str | None = None,
) -> list[sqlite3.Row]:
    """Select only known columns; table/column names are internal constants."""
    requested = (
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
    )
    selected = [name for name in requested if name in columns]
    if not selected:
        return []
    query = f"SELECT {', '.join(selected)} FROM {table} WHERE {where}"  # noqa: S608
    if order_by and order_by in columns:
        query += f" ORDER BY {order_by} DESC"  # noqa: S608
    query += f" LIMIT {MAX_DATABASE_ROWS}"
    return list(connection.execute(query, parameters).fetchall())


_LEGACY_EVENT_COLUMNS = (
    "author",
    "content",
    "usage_metadata",
    "error_code",
    "error_message",
    "partial",
    "turn_complete",
)


def _load_snapshot_sync(path: Path, app_name: str) -> _Snapshot:
    warnings: list[str] = []
    sessions: list[_SessionRow] = []
    events: list[_EventRow] = []
    malformed_event_count = 0

    try:
        if not path.is_file():
            return _Snapshot((), (), (DEGRADED_DATABASE_WARNING,))
    except OSError:
        return _Snapshot((), (), (DEGRADED_DATABASE_WARNING,))

    try:
        with _readonly_connection(path) as connection:
            connection.execute("BEGIN")
            tables = {
                str(row[0])
                for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table'"
                ).fetchall()
            }
            session_columns = (
                _table_columns(connection, "sessions")
                if "sessions" in tables
                else set()
            )
            if not {"app_name", "user_id", "id"} <= session_columns:
                warnings.append(DEGRADED_DATABASE_WARNING)
            else:
                rows = _select_table_rows(
                    connection,
                    table="sessions",
                    columns=session_columns,
                    where="app_name = ?",
                    parameters=(app_name,),
                    order_by="update_time",
                )
                for row in rows:
                    user_id = _row_value(row, "user_id")
                    session_id = _row_value(row, "id")
                    if not isinstance(user_id, str) or not isinstance(session_id, str):
                        continue
                    sessions.append(
                        _SessionRow(
                            user_id=user_id,
                            session_id=session_id,
                            created_at=_parse_timestamp(_row_value(row, "create_time")),
                            updated_at=_parse_timestamp(_row_value(row, "update_time")),
                        )
                    )

            event_columns = (
                _table_columns(connection, "events") if "events" in tables else set()
            )
            if not {"app_name", "user_id", "session_id"} <= event_columns:
                warnings.append(MISSING_EVENTS_WARNING)
            else:
                rows = _select_table_rows(
                    connection,
                    table="events",
                    columns=event_columns,
                    where="app_name = ?",
                    parameters=(app_name,),
                    order_by="timestamp",
                )
                for row in rows:
                    user_id = _row_value(row, "user_id")
                    session_id = _row_value(row, "session_id")
                    if not isinstance(user_id, str) or not isinstance(session_id, str):
                        continue

                    data, malformed = _parse_json_object(_row_value(row, "event_data"))
                    malformed_event_count += int(malformed)
                    # v0 ADK databases stored these fields as columns rather
                    # than event_data.  Merge only scalar/object fields that
                    # the canonical adapter understands.
                    for key in _LEGACY_EVENT_COLUMNS:
                        value = _row_value(row, key)
                        if key in data or value is None:
                            continue
                        if key in {"content", "usage_metadata"}:
                            value, legacy_malformed = _parse_json_object(value)
                            malformed_event_count += int(legacy_malformed)
                        data[key] = value

                    event_id = _row_value(row, "id")
                    if not isinstance(event_id, str):
                        event_id = str(data.get("id") or "")
                    invocation_id = _row_value(row, "invocation_id")
                    if not isinstance(invocation_id, str) or not invocation_id:
                        invocation_id = str(data.get("invocation_id") or "")
                    event_timestamp = _parse_timestamp(data.get("timestamp"))
                    if event_timestamp is None:
                        event_timestamp = _parse_timestamp(_row_value(row, "timestamp"))
                    events.append(
                        _EventRow(
                            event_id=event_id,
                            user_id=user_id,
                            session_id=session_id,
                            invocation_id=invocation_id,
                            timestamp=event_timestamp,
                            data=data,
                        )
                    )
            connection.rollback()
    except (OSError, sqlite3.Error, ValueError):
        # The UI should remain usable when the bot is rotating or repairing a
        # database.  Do not include paths or driver exceptions in API output.
        sessions = []
        events = []
        warnings = [DEGRADED_DATABASE_WARNING]

    if malformed_event_count:
        warnings.append("Some session events could not be decoded.")
    return _Snapshot(
        tuple(sessions),
        tuple(events),
        tuple(dict.fromkeys(warnings)),
    )


def _load_telegram_identities_sync(path: Path) -> dict[int, tuple[str, str | None]]:
    """Read dashboard-only Telegram labels without modifying the tools database."""
    if not path.is_file():
        return {}
    try:
        with _readonly_connection(path) as connection:
            rows = connection.execute(
                """
                SELECT telegram_user_id, display_name, username
                FROM telegram_identities
                """
            ).fetchall()
    except (OSError, sqlite3.Error, ValueError):
        return {}
    return {
        int(row["telegram_user_id"]): (str(row["display_name"]), row["username"])
        for row in rows
        if isinstance(row["telegram_user_id"], int)
        and isinstance(row["display_name"], str)
        and (row["username"] is None or isinstance(row["username"], str))
    }


def _iter_raw_jsonl_lines(
    handle: BinaryIO,
    *,
    remaining_bytes: int,
    max_line_bytes: int = MAX_JSONL_LINE_BYTES,
) -> Iterator[tuple[bytes, bool]]:
    """Yield bounded lines and flag oversized lines without allocating them."""
    buffer = bytearray()
    oversized = False
    while remaining_bytes:
        chunk = handle.read(min(remaining_bytes, 64 * 1024))
        if not chunk:
            break
        remaining_bytes -= len(chunk)
        buffer.extend(chunk)
        while True:
            newline = buffer.find(b"\n")
            if newline < 0:
                break
            line = bytes(buffer[:newline])
            del buffer[: newline + 1]
            if oversized:
                oversized = False
                yield b"", True
            elif len(line.rstrip(b"\r")) > max_line_bytes:
                yield b"", True
            else:
                yield line.rstrip(b"\r"), False
        if oversized or len(buffer) > max_line_bytes:
            # Discard an oversized record in bounded chunks until its newline
            # arrives, so one malformed record cannot grow the buffer.
            buffer.clear()
            oversized = True
    if oversized:
        yield b"", True
    elif buffer:
        # A final line without a newline is a valid JSONL record when JSON is
        # complete, and malformed JSON is simply counted as invalid below.
        yield bytes(buffer).rstrip(b"\r"), False


def _discard_partial_jsonl_line(handle: BinaryIO, end: int) -> None:
    """Advance to the first complete line after a bounded tail seek."""
    while (chunk_start := handle.tell()) < end:
        chunk = handle.read(min(end - chunk_start, 64 * 1024))
        if not chunk:
            return
        newline = chunk.find(b"\n")
        if newline >= 0:
            handle.seek(chunk_start + newline + 1)
            return


def _scan_jsonl_sync(
    path: Path,
    *,
    max_line_bytes: int = MAX_JSONL_LINE_BYTES,
    max_tail_bytes: int = MAX_JSONL_TAIL_BYTES,
) -> _JsonlScan:
    records: deque[dict[str, Any]] = deque(maxlen=MAX_ACCEPTED_JSONL_RECORDS)
    invalid = 0
    oversized = 0
    accepted = 0
    truncated = False
    with ExitStack() as stack:
        segments: list[tuple[BinaryIO, int, int]] = []
        remaining = max_tail_bytes
        seen: set[tuple[int, int]] = set()
        handle: BinaryIO
        for segment in (path, path.with_suffix(path.suffix + ".1")):
            try:
                handle = stack.enter_context(segment.open("rb"))
                stat = os.fstat(handle.fileno())
            except (OSError, ValueError):
                continue
            identity = (stat.st_dev, stat.st_ino)
            if identity in seen:
                continue  # The active file rotated between the two opens.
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
                _discard_partial_jsonl_line(handle, end)
            for raw_line, was_oversized in _iter_raw_jsonl_lines(
                handle,
                max_line_bytes=max_line_bytes,
                remaining_bytes=max(0, end - handle.tell()),
            ):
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
                accepted = min(MAX_ACCEPTED_JSONL_RECORDS, accepted + 1)
                records.append(decoded)
    return _JsonlScan(tuple(records), accepted, invalid, oversized, truncated=truncated)


def _event_content(event: _EventRow) -> dict[str, Any]:
    return _as_dict(event.data.get("content"))


def _tool_status(response: Mapping[str, Any]) -> str:
    for candidate in (response, response.get("response")):
        if not isinstance(candidate, Mapping):
            continue
        status = candidate.get("status")
        if isinstance(status, str) and status.lower() in {"error", "failed", "failure"}:
            return "error"
        if any(key in candidate for key in ("error", "error_code", "errorCode")):
            return "error"
    return "completed"


def _attachment_item(
    part: Mapping[str, Any], *, event: _EventRow, index: int
) -> JsonObject | None:
    """Expose only a MIME marker for inline/file data parts."""
    attachment: Any = None
    for key in ("inline_data", "inlineData", "file_data", "fileData"):
        if key in part:
            attachment = part.get(key)
            break
    if attachment is None:
        return None
    mime_type: Any = None
    if isinstance(attachment, Mapping):
        mime_type = attachment.get("mime_type", attachment.get("mimeType"))
    safe_mime = mime_type if isinstance(mime_type, str) and mime_type else "unknown"
    return {
        "id": f"{event.event_id}:attachment:{index}",
        "timestamp": _iso_timestamp(event.timestamp),
        "type": "attachment",
        "mime_type": safe_mime,
    }


def _event_messages(event: _EventRow) -> list[JsonObject]:
    """Project an ADK event to safe human/model/tool replay items."""
    content = _event_content(event)
    parts = content.get("parts")
    if not isinstance(parts, list):
        return []
    role_value = content.get("role")
    author = str(event.data.get("author") or "").lower()
    role = "human" if role_value == "user" or author == "user" else "model"
    timestamp = _iso_timestamp(event.timestamp)
    result: list[JsonObject] = []
    for index, part in enumerate(parts):
        if not isinstance(part, Mapping) or part.get("thought"):
            continue
        text = part.get("text")
        if isinstance(text, str) and text:
            result.append(
                {
                    "id": event.event_id,
                    "timestamp": timestamp,
                    "role": role,
                    "text": text,
                }
            )
        attachment = _attachment_item(part, event=event, index=index)
        if attachment is not None:
            result.append(attachment)
        for key, camel_key in (
            ("function_call", "functionCall"),
            ("function_response", "functionResponse"),
        ):
            call = part.get(key) or part.get(camel_key)
            if not isinstance(call, Mapping):
                continue
            name = call.get("name")
            if isinstance(name, str) and name:
                result.append(
                    {
                        "id": f"{event.event_id}:tool:{index}",
                        "timestamp": timestamp,
                        "type": "tool",
                        "name": name,
                        "status": (
                            "requested"
                            if key == "function_call"
                            else _tool_status(call)
                        ),
                    }
                )
    return result


def _first_present(mapping: Mapping[str, Any], *keys: str) -> Any:
    """Return the first present key's value, even ``None``, or 0."""
    return next((mapping[key] for key in keys if key in mapping), 0)


def _event_usage(event: _EventRow) -> tuple[int, int, int]:
    usage = event.data.get("usage_metadata") or event.data.get("usageMetadata")
    if not isinstance(usage, Mapping):
        return 0, 0, 0
    input_tokens = _number(
        _first_present(
            usage,
            "prompt_token_count",
            "promptTokenCount",
            "input_tokens",
            "inputTokens",
        )
    )
    output_tokens = _number(
        _first_present(
            usage,
            "candidates_token_count",
            "candidatesTokenCount",
            "output_tokens",
            "outputTokens",
        )
    )
    total_tokens = _number(
        _first_present(
            usage, "total_token_count", "totalTokenCount", "total_tokens", "totalTokens"
        )
    )
    if not total_tokens:
        total_tokens = input_tokens + output_tokens
    return input_tokens, output_tokens, total_tokens


def _money_value(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(number) or number < 0:
        return None
    return round(number, 9)


def _sum_or_none(values: list[float]) -> float | None:
    return round(sum(values), 9) if values else None


def _event_cost(event: _EventRow) -> dict[str, Any] | None:
    metadata = event.data.get("custom_metadata") or event.data.get("customMetadata")
    if isinstance(metadata, str):
        metadata, malformed = _parse_json_object(metadata)
        if malformed:
            return None
    if not isinstance(metadata, Mapping):
        return None
    raw_cost = metadata.get(COST_METADATA_KEY) or metadata.get("blacki_cost")
    if raw_cost is None and any(
        key in metadata
        for key in (
            "cost_usd",
            "upstream_cost_usd",
            "estimated_cost_usd",
            "cost_kind",
        )
    ):
        raw_cost = metadata
    if isinstance(raw_cost, str):
        raw_cost, malformed = _parse_json_object(raw_cost)
        if malformed:
            return None
    if not isinstance(raw_cost, Mapping):
        return None
    cost = _money_value(raw_cost.get("cost_usd", raw_cost.get("cost")))
    upstream = _money_value(
        raw_cost.get(
            "upstream_cost_usd",
            raw_cost.get("upstream_inference_cost"),
        )
    )
    estimated = _money_value(
        raw_cost.get("estimated_cost_usd", raw_cost.get("estimate"))
    )
    if cost is None and upstream is None and estimated is None:
        cost_kind = str(raw_cost.get("cost_kind", "unknown"))
        if cost_kind != "unknown":
            return None
    return {
        "cost_usd": cost,
        "upstream_cost_usd": upstream,
        "estimated_cost_usd": estimated,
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
    records = usage_records = 0
    input_tokens = output_tokens = total_tokens = 0
    costs: list[float] = []
    upstream_costs: list[float] = []
    estimates: list[float] = []
    for event in events:
        if not _in_window(event.timestamp, since, until):
            continue
        input_count, output_count, total_count = _event_usage(event)
        usage_records += int(bool(input_count or output_count or total_count))
        input_tokens += input_count
        output_tokens += output_count
        total_tokens += total_count
        cost = _event_cost(event)
        if cost is None:
            continue
        records += 1
        if cost["cost_usd"] is not None:
            costs.append(cost["cost_usd"])
        if cost["estimated_cost_usd"] is not None:
            estimates.append(cost["estimated_cost_usd"])
        if cost["upstream_cost_usd"] is not None:
            upstream_costs.append(cost["upstream_cost_usd"])
    return {
        "records": records,
        "reported_records": len(costs),
        "estimated_records": len(estimates),
        "usage_records": usage_records,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
        "cost_usd": _sum_or_none(costs),
        "upstream_cost_usd": _sum_or_none(upstream_costs),
        "estimated_cost_usd": _sum_or_none(estimates),
    }


def _ledger_cost_summary(summary: LedgerSummary) -> dict[str, Any]:
    return {
        "records": summary.records,
        "reported_records": summary.reported_records,
        "estimated_records": summary.estimated_records,
        "usage_records": summary.records,
        "input_tokens": summary.input_tokens,
        "output_tokens": summary.output_tokens,
        "total_tokens": summary.total_tokens,
        "cost_usd": fixed_cost_to_usd(summary.cost_nano_usd),
        "upstream_cost_usd": fixed_cost_to_usd(summary.upstream_cost_nano_usd),
        "estimated_cost_usd": fixed_cost_to_usd(summary.estimated_cost_nano_usd),
    }


def _cost_coverage(summary: Mapping[str, Any]) -> float | None:
    denominator = max(
        int(summary.get("records", 0)),
        int(summary.get("usage_records", 0)),
    )
    if denominator <= 0:
        return None
    return round(int(summary.get("reported_records", 0)) / denominator, 4)


def _cost_fields(
    cumulative: Mapping[str, Any],
    monthly: Mapping[str, Any],
) -> JsonObject:
    cost = cumulative.get("cost_usd")
    estimated = cumulative.get("estimated_cost_usd")
    if cost is not None:
        source = "reported"
    elif estimated is not None:
        source = "estimated"
    elif cumulative.get("upstream_cost_usd") is not None:
        source = "upstream_only"
    elif cumulative.get("usage_records", 0):
        source = "unavailable"
    else:
        source = "none"
    return {
        "cost_usd": cost,
        "cumulative_cost_usd": cost,
        "monthly_cost_usd": monthly.get("cost_usd"),
        "provider_cost_usd": cumulative.get("upstream_cost_usd"),
        "monthly_provider_cost_usd": monthly.get("upstream_cost_usd"),
        "estimated_cost_usd": estimated,
        "monthly_estimated_cost_usd": monthly.get("estimated_cost_usd"),
        "cost_records": cumulative.get("reported_records", 0),
        "usage_records": cumulative.get("usage_records", 0),
        "cost_coverage": _cost_coverage(cumulative),
        "cost_source": source,
    }


def _average_monthly_cost(groups: Mapping[str, Mapping[str, Any]]) -> float | None:
    values = [
        float(summary["cost_usd"])
        if summary.get("cost_usd") is not None
        else float(summary["estimated_cost_usd"])
        for summary in groups.values()
        if summary.get("cost_usd") is not None
        or summary.get("estimated_cost_usd") is not None
    ]
    return round(sum(values) / len(values), 9) if values else None


def _month_start_timestamp(now: float) -> float:
    current = datetime.fromtimestamp(now, tz=UTC)
    return datetime(current.year, current.month, 1, tzinfo=UTC).timestamp()


def _group_event_costs(
    events: Iterable[_EventRow],
    *,
    group_key: str,
    month_start: float,
    now: float,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    grouped: dict[str, list[_EventRow]] = defaultdict(list)
    for event in events:
        key = (
            event.user_id
            if group_key == "user_id"
            else f"{event.user_id}\x00{event.session_id}"
        )
        grouped[key].append(event)
    cumulative = {
        key: _event_cost_summary(items, until=now) for key, items in grouped.items()
    }
    monthly = {
        key: _event_cost_summary(items, since=month_start, until=now)
        for key, items in grouped.items()
    }
    return cumulative, monthly


def _event_is_error(event: _EventRow) -> bool:
    return any(
        event.data.get(key)
        for key in ("error_code", "errorCode", "error_message", "errorMessage", "error")
    )


def _latency_summary(values: Iterable[float]) -> dict[str, float]:
    ordered = sorted(values)
    if not ordered:
        return {"average": 0.0, "p95": 0.0, "max": 0.0}
    p95_index = min(len(ordered) - 1, math.ceil(len(ordered) * 0.95) - 1)
    return {
        "average": round(sum(ordered) / len(ordered), 2),
        "p95": round(ordered[p95_index], 2),
        "max": round(ordered[-1], 2),
    }


def _event_stats(events: Iterable[_EventRow]) -> dict[str, Any]:
    event_list = list(events)
    message_count = sum(
        sum(1 for item in _event_messages(event) if item.get("role"))
        for event in event_list
    )
    invocation_timestamps: dict[str, list[float]] = defaultdict(list)
    input_tokens = output_tokens = total_tokens = event_errors = 0
    error_invocations: set[str] = set()
    for event in event_list:
        if event.invocation_id and event.timestamp is not None:
            invocation_timestamps[event.invocation_id].append(event.timestamp)
        current_input, current_output, current_total = _event_usage(event)
        input_tokens += current_input
        output_tokens += current_output
        total_tokens += current_total
        if _event_is_error(event):
            event_errors += 1
            if event.invocation_id:
                error_invocations.add(event.invocation_id)
    latencies = [
        (max(timestamps) - min(timestamps)) * 1000
        for timestamps in invocation_timestamps.values()
        if len(timestamps) > 1
    ]
    return {
        "messages": message_count,
        "invocations": len(invocation_timestamps),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "tokens": total_tokens,
        "errors": event_errors,
        "request_errors": len(error_invocations),
        "latency_ms": _latency_summary(latencies),
    }


def _session_version(session_id: str) -> tuple[str, int | None]:
    match = _SESSION_VERSION_RE.match(session_id)
    if match is None:
        return session_id, None
    try:
        return match.group("prefix"), int(match.group("version"))
    except ValueError:  # suffix longer than Python's int digit limit
        return session_id, None


def _session_sort_key(session: _SessionRow) -> tuple[int, float, str]:
    _, version = _session_version(session.session_id)
    return (
        version if version is not None else -1,
        session.updated_at if session.updated_at is not None else 0.0,
        session.session_id,
    )


def _event_sort_key(event: _EventRow) -> tuple[float, str]:
    return (event.timestamp if event.timestamp is not None else 0.0, event.event_id)


def _session_events(
    events: Iterable[_EventRow], *, user_id: str, session_id: str
) -> list[_EventRow]:
    return sorted(
        (
            event
            for event in events
            if event.user_id == user_id and event.session_id == session_id
        ),
        key=_event_sort_key,
    )


def _session_item(
    session: _SessionRow,
    events: Iterable[_EventRow],
    *,
    is_current: bool,
    retained_session_ids: list[str],
    cost_fields: Mapping[str, Any] | None = None,
) -> JsonObject:
    event_list = list(events)
    _, version = _session_version(session.session_id)
    stats = _event_stats(event_list)
    if cost_fields is None:
        now = datetime.now(tz=UTC).timestamp()
        cumulative_cost = _event_cost_summary(event_list, until=now)
        monthly_cost = _event_cost_summary(
            event_list,
            since=_month_start_timestamp(now),
            until=now,
        )
        cost_fields = _cost_fields(cumulative_cost, monthly_cost)
    reset_generation = max(0, version - 1) if version is not None else None
    return {
        "id": session.session_id,
        "session_id": session.session_id,
        "user_id": session.user_id,
        "version": version,
        "generation": version,
        "reset_generation": reset_generation,
        "is_current": is_current,
        "retained_history": bool(retained_session_ids),
        "retained_session_ids": retained_session_ids,
        "created_at": _iso_timestamp(session.created_at),
        "updated_at": _iso_timestamp(session.updated_at),
        "event_count": len(event_list),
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
    value = str(window or "24h").strip().lower()
    if value == "all":
        return value, None, now, []
    match = _WINDOW_RE.match(value)
    if match is None:
        return "24h", now - 24 * 3600, now, ["Unknown window; using 24h."]
    count = int(match.group("count"))
    unit = match.group("unit")
    seconds = count * {"h": 3600, "d": 86400, "w": 7 * 86400}[unit]
    seconds = min(seconds, 365 * 86400)
    return value, now - seconds, now, []


def _in_window(timestamp: float | None, since: float | None, until: float) -> bool:
    return (
        timestamp is not None
        and (since is None or timestamp >= since)
        and timestamp <= until
    )


def _activity_series(
    events: Iterable[_EventRow], *, since: float | None, until: float, window: str
) -> list[JsonObject]:
    event_list = list(events)
    if since is None:
        timestamps = [
            event.timestamp for event in event_list if event.timestamp is not None
        ]
        start = min(timestamps) if timestamps else until - 24 * 3600
        end = max(until, start + 3600)
        bucket_count = min(24, max(1, math.ceil((end - start) / 3600)))
    else:
        start = since
        if (window.endswith("h") and int(window[:-1] or "0") <= 24) or (
            window.endswith("d") and int(window[:-1] or "0") <= 30
        ):
            bucket_count = max(1, int(window[:-1]))
        else:
            bucket_count = 24
        end = until
    width = max((end - start) / bucket_count, 1.0)
    buckets: list[dict[str, Any]] = [
        {
            "timestamp": _iso_timestamp(start + index * width),
            "messages": 0,
            "invocations": set(),
            "tokens": 0,
            "errors": 0,
        }
        for index in range(bucket_count)
    ]
    for event in event_list:
        if not _in_window(event.timestamp, since, until) or event.timestamp is None:
            continue
        index = min(bucket_count - 1, max(0, int((event.timestamp - start) / width)))
        bucket = buckets[index]
        bucket["messages"] += sum(
            1 for item in _event_messages(event) if item.get("role")
        )
        if event.invocation_id:
            bucket["invocations"].add(event.invocation_id)
        bucket["tokens"] += _event_usage(event)[2]
        bucket["errors"] += int(_event_is_error(event))
    return [
        {
            "timestamp": bucket["timestamp"],
            "messages": bucket["messages"],
            "invocations": len(bucket["invocations"]),
            "tokens": bucket["tokens"],
            "errors": bucket["errors"],
        }
        for bucket in buckets
    ]


def _scan_warning(scan: _JsonlScan, *, missing: str) -> list[str]:
    warnings: list[str] = []
    if scan.unavailable:
        warnings.append(missing)
    if scan.invalid:
        warnings.append("Some log records were malformed and were skipped.")
    if scan.oversized:
        warnings.append("Some log records exceeded the 1 MiB line limit.")
    if scan.truncated:
        warnings.append("Only the most recent log tail was scanned.")
    if scan.accepted >= MAX_ACCEPTED_JSONL_RECORDS:
        warnings.append("The log scan reached its safety limit.")
    return warnings


def _otel_id(value: Any) -> Any:
    """Return an OpenTelemetry hex ID without the SDK's ``0x`` prefix."""
    if isinstance(value, str) and value.startswith("0x"):
        return value[2:]
    return value


def _log_item(record: dict[str, Any]) -> JsonObject:
    """Return a log record with the fields the dashboard lists.

    OpenTelemetry records keep every field and gain ``level``, ``message``, and
    ``logger`` from ``severity_text``, ``body`` or ``event_name``, and the
    instrumentation scope.  Lines written before the OpenTelemetry exporter
    already carry those three fields.
    """
    item: JsonObject = dict(record)
    timestamp = _parse_timestamp(record.get("timestamp"))
    if timestamp is not None:
        item["timestamp"] = _iso_timestamp(timestamp)
    level = record.get("severity_text", record.get("level"))
    if isinstance(level, str) and level:
        item["level"] = level.upper()
    if "body" in record or "event_name" in record:
        body = record.get("body")
        event_name = record.get("event_name")
        if body is None and isinstance(event_name, str) and event_name:
            item["message"] = event_name
        else:
            item["message"] = (
                body if isinstance(body, str) else json.dumps(body, ensure_ascii=False)
            )
    scope = record.get("instrumentation_scope")
    if isinstance(scope, Mapping) and isinstance(scope.get("name"), str):
        item["logger"] = scope["name"]
    elif isinstance(record.get("name"), str):
        item["logger"] = record["name"]
    for key in ("trace_id", "span_id"):
        if key in item:
            value = _otel_id(item[key])
            # The SDK writes all-zero IDs for records outside any span.
            item[key] = (
                None if isinstance(value, str) and not value.strip("0") else value
            )
    return item


def _log_sort_key(item: Mapping[str, Any]) -> float:
    timestamp = _parse_timestamp(item.get("timestamp"))
    return timestamp if timestamp is not None else float("-inf")


def _trace_status(record: Mapping[str, Any]) -> str:
    status = record.get("status")
    if isinstance(status, Mapping):
        code = status.get("status_code", status.get("statusCode"))
    else:
        code = status
    return str(code or "UNSET").upper()


def _trace_time(record: Mapping[str, Any], key: str) -> float | None:
    value = record.get(key)
    if value is None:
        value = record.get("startTime" if key == "start_time" else "endTime")
    return _parse_timestamp(value)


def _attributes(value: Any) -> JsonObject:
    """Return span or event attributes unchanged."""
    return (
        {str(key): item for key, item in value.items()}
        if isinstance(value, Mapping)
        else {}
    )


def _span_id_field(record: Mapping[str, Any], key: str, camel_key: str) -> Any:
    context = _as_dict(record.get("context"))
    return _otel_id(
        record.get(key)
        or record.get(camel_key)
        or context.get(key)
        or context.get(camel_key)
    )


def _trace_item(record: dict[str, Any]) -> JsonObject | None:
    trace_id = _span_id_field(record, "trace_id", "traceId")
    if not isinstance(trace_id, str) or not trace_id:
        return None
    span_id = _span_id_field(record, "span_id", "spanId")
    parent_id = _span_id_field(record, "parent_id", "parentId")
    start = _trace_time(record, "start_time")
    end = _trace_time(record, "end_time")
    duration = (
        (end - start) * 1000
        if start is not None and end is not None and end >= start
        else 0.0
    )
    raw_name = record.get("name")
    name = raw_name if isinstance(raw_name, str) else "span"
    kind = record.get("kind")
    if kind is not None:
        kind = str(kind).removeprefix("SpanKind.")
    raw_events = record.get("events")
    events: list[JsonObject] = [
        {
            "name": raw_event["name"],
            "timestamp": _iso_timestamp(_parse_timestamp(raw_event.get("timestamp"))),
            "attributes": _attributes(raw_event.get("attributes")),
        }
        for raw_event in (raw_events[:100] if isinstance(raw_events, list) else [])
        if isinstance(raw_event, Mapping) and isinstance(raw_event.get("name"), str)
    ]
    attributes = _attributes(record.get("attributes"))
    return {
        "trace_id": trace_id,
        "span_id": span_id if isinstance(span_id, str) else None,
        "parent_span_id": parent_id if isinstance(parent_id, str) else None,
        "name": name,
        "kind": kind,
        "start_time": _iso_timestamp(start),
        "end_time": _iso_timestamp(end),
        "duration_ms": round(duration, 2),
        "status": _trace_status(record),
        "span_count": 1,
        "spans": 1,
        "attributes": attributes,
        "cost_usd": _money_value(attributes.get("gen_ai.usage.cost")),
        "estimated_cost_usd": _money_value(
            attributes.get("gen_ai.usage.cost_estimate")
        ),
        "upstream_cost_usd": _money_value(
            attributes.get("gen_ai.cost.upstream_inference_cost")
        ),
        "cost_source": attributes.get("gen_ai.cost.source"),
        "events": events,
    }


def _trace_matches(item: JsonObject, search: str) -> bool:
    if not search:
        return True
    serialized = json.dumps(item, ensure_ascii=False, sort_keys=True).lower()
    return search.lower() in serialized


def _trace_item_timestamp(item: Mapping[str, Any]) -> float | None:
    """Use a span start time for overview windows, then its end time."""
    start = _parse_timestamp(item.get("start_time"))
    if start is not None:
        return start
    return _parse_timestamp(item.get("end_time"))


def _trace_sort_key(item: Mapping[str, Any]) -> float:
    timestamp = _trace_item_timestamp(item)
    return timestamp if timestamp is not None else float("-inf")


def _trace_status_for_spans(spans: list[JsonObject]) -> str:
    statuses = [str(span.get("status", "UNSET")).upper() for span in spans]
    if any(status in {"ERROR", "FAILED", "FAILURE"} for status in statuses):
        return "ERROR"
    return statuses[0] if statuses else "UNSET"


def _trace_summary(spans: list[JsonObject]) -> JsonObject:
    """Collapse spans for one trace into a safe operator-facing summary."""
    ordered = sorted(spans, key=_trace_sort_key, reverse=True)
    latest = ordered[0]

    def values(key: str, parse: Callable[[Any], float | None]) -> list[float]:
        return [value for span in spans if (value := parse(span.get(key))) is not None]

    start = min(values("start_time", _parse_timestamp), default=None)
    end = max(values("end_time", _parse_timestamp), default=None)
    duration = (end - start) * 1000 if start is not None and end is not None else 0.0
    attributes: JsonObject = {}
    for span in reversed(ordered):
        raw_attributes = span.get("attributes")
        if isinstance(raw_attributes, Mapping):
            attributes.update(raw_attributes)
    return {
        "trace_id": latest.get("trace_id"),
        "span_id": latest.get("span_id"),
        "parent_span_id": latest.get("parent_span_id"),
        "name": latest.get("name", "span"),
        "kind": latest.get("kind"),
        "start_time": _iso_timestamp(start),
        "end_time": _iso_timestamp(end),
        "duration_ms": round(max(0.0, duration), 2),
        "status": _trace_status_for_spans(ordered),
        "span_count": len(spans),
        "spans": len(spans),
        "attributes": attributes,
        "cost_usd": _sum_or_none(values("cost_usd", _money_value)),
        "estimated_cost_usd": _sum_or_none(values("estimated_cost_usd", _money_value)),
        "upstream_cost_usd": _sum_or_none(values("upstream_cost_usd", _money_value)),
        "events": [],
    }


def _trace_groups(
    spans: Iterable[JsonObject],
) -> list[tuple[JsonObject, list[JsonObject]]]:
    grouped: dict[str, list[JsonObject]] = defaultdict(list)
    for span in spans:
        trace_id = span.get("trace_id")
        if isinstance(trace_id, str) and trace_id:
            grouped[trace_id].append(span)
    groups = [(_trace_summary(members), members) for members in grouped.values()]
    groups.sort(key=lambda group: _trace_sort_key(group[0]), reverse=True)
    return groups


def _trace_latency_stats(
    groups: Iterable[tuple[JsonObject, list[JsonObject]]],
) -> dict[str, float]:
    return _latency_summary(
        float(summary.get("duration_ms", 0.0))
        for summary, _spans in groups
        if isinstance(summary.get("duration_ms"), (int, float))
        and float(summary.get("duration_ms", 0.0)) >= 0
    )


def _ledger_costs(
    cumulative: Mapping[Any, LedgerSummary],
    monthly: Mapping[Any, LedgerSummary],
    key: Any,
) -> tuple[dict[str, Any], dict[str, Any]]:
    return (
        _ledger_cost_summary(cumulative.get(key, LedgerSummary())),
        _ledger_cost_summary(monthly.get(key, LedgerSummary())),
    )


def _paged(
    items: list[JsonObject], limit: int, offset: int, warnings: list[str]
) -> JsonObject:
    return page_result(
        items[offset : offset + limit],
        total=len(items),
        limit=limit,
        offset=offset,
        warnings=warnings,
    )


def _trace_spans(scan: _JsonlScan) -> Iterator[JsonObject]:
    return (item for record in scan.records if (item := _trace_item(record)))


def scan_traces_sync(path: Path) -> _JsonlScan:
    """Scan the newest spans in the trace file.

    Model-call spans hold the whole conversation, so the trace file gets larger
    line and tail limits than the log file.
    """
    return _scan_jsonl_sync(
        path,
        max_line_bytes=MAX_TRACE_JSONL_LINE_BYTES,
        max_tail_bytes=MAX_TRACE_JSONL_TAIL_BYTES,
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
            _load_snapshot_sync,
            self.session_db_path,
            self.app_name,
        )

    def _events_by_session(
        self, snapshot: _Snapshot
    ) -> dict[tuple[str, str], list[_EventRow]]:
        grouped: dict[tuple[str, str], list[_EventRow]] = defaultdict(list)
        for event in snapshot.events:
            grouped[(event.user_id, event.session_id)].append(event)
        for selected in grouped.values():
            selected.sort(key=_event_sort_key)
        return grouped

    async def _cost_ledger(
        self,
        *,
        selected_since: float | None,
        selected_until: float,
    ) -> UsageLedgerSnapshot:
        now = datetime.now(tz=UTC).timestamp()
        return await asyncio.to_thread(
            read_usage_ledger,
            self.cost_ledger_path,
            selected_since=selected_since,
            selected_until=selected_until,
            month_start=_month_start_timestamp(now),
            now=now,
        )

    async def get_overview(self, window: str) -> JsonObject:
        snapshot, log_scan, trace_scan = await asyncio.gather(
            self._snapshot(),
            asyncio.to_thread(_scan_jsonl_sync, self.log_dir / "blacki-telemetry.log"),
            asyncio.to_thread(scan_traces_sync, self.log_dir / "blacki-traces.log"),
        )
        log_items = [_log_item(record) for record in log_scan.records]
        trace_span_items = list(_trace_spans(trace_scan))
        normalized_window, since, until, window_warnings = _window_bounds(window)
        if since is None:
            known_times = [
                value
                for value in (
                    [event.timestamp for event in snapshot.events]
                    + [session.updated_at for session in snapshot.sessions]
                    + [_parse_timestamp(item.get("timestamp")) for item in log_items]
                    + [_trace_item_timestamp(item) for item in trace_span_items]
                )
                if value is not None
            ]
            until = max([until, *known_times])
        selected_events = [
            event
            for event in snapshot.events
            if _in_window(event.timestamp, since, until)
        ]
        selected_sessions = [
            session
            for session in snapshot.sessions
            if session.updated_at is None
            or _in_window(session.updated_at, since, until)
        ]
        selected_users = {session.user_id for session in selected_sessions}
        selected_users.update(event.user_id for event in selected_events)
        stats = _event_stats(selected_events)
        now = datetime.now(tz=UTC).timestamp()
        month_start = _month_start_timestamp(now)
        cost_ledger = await self._cost_ledger(
            selected_since=since,
            selected_until=until,
        )
        if cost_ledger.available:
            selected_cost = _ledger_cost_summary(cost_ledger.selected)
            cumulative_cost = _ledger_cost_summary(cost_ledger.cumulative)
            monthly_cost = _ledger_cost_summary(cost_ledger.monthly)
            monthly_user_costs = {
                key: _ledger_cost_summary(value)
                for key, value in cost_ledger.monthly_users.items()
            }
        else:
            selected_cost = _event_cost_summary(
                selected_events, since=since, until=until
            )
            cumulative_cost = _event_cost_summary(snapshot.events, until=until)
            monthly_cost = _event_cost_summary(
                snapshot.events, since=month_start, until=until
            )
            _, monthly_user_costs = _group_event_costs(
                snapshot.events,
                group_key="user_id",
                month_start=month_start,
                now=until,
            )
        stats["cost_usd"] = selected_cost["cost_usd"]
        stats["cumulative_cost_usd"] = cumulative_cost["cost_usd"]
        stats["monthly_cost_usd"] = monthly_cost["cost_usd"]
        stats["provider_cost_usd"] = selected_cost["upstream_cost_usd"]
        stats["cumulative_provider_cost_usd"] = cumulative_cost["upstream_cost_usd"]
        stats["monthly_provider_cost_usd"] = monthly_cost["upstream_cost_usd"]
        stats["estimated_cost_usd"] = selected_cost["estimated_cost_usd"]
        stats["cumulative_estimated_cost_usd"] = cumulative_cost["estimated_cost_usd"]
        stats["monthly_estimated_cost_usd"] = monthly_cost["estimated_cost_usd"]
        stats["cost_records"] = selected_cost["reported_records"]
        stats["cost_usage_records"] = selected_cost["usage_records"]
        stats["cost_coverage"] = _cost_coverage(selected_cost)
        stats["cost_kind"] = (
            "reported"
            if selected_cost["cost_usd"] is not None
            else "estimated"
            if selected_cost["estimated_cost_usd"] is not None
            else "unavailable"
            if selected_cost["usage_records"]
            else "none"
        )
        stats["monthly_cost_users"] = sum(
            1
            for summary in monthly_user_costs.values()
            if summary.get("cost_usd") is not None
            or summary.get("estimated_cost_usd") is not None
        )
        stats["average_user_monthly_cost_usd"] = _average_monthly_cost(
            monthly_user_costs
        )
        stats["cost_available"] = cost_ledger.available or bool(
            selected_cost["records"]
        )
        stats["cost"] = {
            "window_usd": selected_cost["cost_usd"],
            "cumulative_usd": cumulative_cost["cost_usd"],
            "monthly_usd": monthly_cost["cost_usd"],
            "estimated_window_usd": selected_cost["estimated_cost_usd"],
            "estimated_cumulative_usd": cumulative_cost["estimated_cost_usd"],
            "estimated_monthly_usd": monthly_cost["estimated_cost_usd"],
            "average_user_monthly_usd": stats["average_user_monthly_cost_usd"],
            "monthly_users": stats["monthly_cost_users"],
            "coverage": stats["cost_coverage"],
            "kind": stats["cost_kind"],
            "source": "ledger" if cost_ledger.available else "event_metadata",
        }
        selected_log_items = [
            item
            for item in log_items
            if _in_window(_parse_timestamp(item.get("timestamp")), since, until)
        ]
        selected_trace_spans = [
            item
            for item in trace_span_items
            if _in_window(_trace_item_timestamp(item), since, until)
        ]
        trace_groups = _trace_groups(selected_trace_spans)
        log_errors = sum(
            1
            for item in selected_log_items
            if str(item.get("level", "")).upper() in {"ERROR", "CRITICAL"}
        )
        trace_errors = sum(
            1
            for summary, _spans in trace_groups
            if str(summary.get("status", "")).upper() == "ERROR"
        )
        trace_latency = _trace_latency_stats(trace_groups)
        stats["users"] = len(selected_users)
        stats["active_users"] = len(selected_users)
        stats["user_count"] = len(selected_users)
        stats["sessions"] = len(selected_sessions)
        stats["session_count"] = len(selected_sessions)
        stats["reset_sessions"] = sum(
            1
            for session in selected_sessions
            if (_session_version(session.session_id)[1] or 0) > 1
        )
        stats["requests"] = stats["invocations"]
        stats["request_count"] = stats["invocations"]
        stats["log_records"] = len(selected_log_items)
        stats["trace_spans"] = len(selected_trace_spans)
        stats["traces"] = len(trace_groups)
        stats["trace_count"] = len(trace_groups)
        stats["avg_latency_ms"] = trace_latency["average"]
        stats["average_latency_ms"] = trace_latency["average"]
        stats["p95_latency_ms"] = trace_latency["p95"]
        stats["trace_latency_ms"] = trace_latency
        stats["log_errors"] = log_errors
        stats["trace_errors"] = trace_errors
        stats["errors"] = stats["request_errors"]
        stats["error_rate"] = (
            stats["errors"] / stats["requests"] if stats["requests"] else 0.0
        )
        warnings = list(
            dict.fromkeys(
                [
                    *snapshot.warnings,
                    *_scan_warning(log_scan, missing=MISSING_TELEMETRY_WARNING),
                    *_scan_warning(trace_scan, missing=MISSING_TRACES_WARNING),
                    *window_warnings,
                    *cost_ledger.warnings,
                ]
            )
        )
        result: JsonObject = {
            "window": normalized_window,
            "from": _iso_timestamp(since),
            "to": _iso_timestamp(until),
            "stats": stats,
            "counts": stats,
            "activity": _activity_series(
                selected_events,
                since=since,
                until=until,
                window=normalized_window,
            ),
            "degraded": bool(warnings),
            "warnings": warnings,
        }
        # These top-level aliases keep the response convenient for tiny UIs
        # while the grouped stats/counts object remains the stable contract.
        for key in (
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
        ):
            result[key] = stats[key]
        result["error_rate"] = stats["error_rate"]
        result["metrics"] = stats
        return result

    async def list_users(self, search: str, limit: int, offset: int) -> JsonObject:
        snapshot = await self._snapshot()
        now = datetime.now(tz=UTC).timestamp()
        month_start = _month_start_timestamp(now)
        cost_ledger = await self._cost_ledger(
            selected_since=None,
            selected_until=now,
        )
        identities = (
            await asyncio.to_thread(
                _load_telegram_identities_sync, self.identity_db_path
            )
            if self.identity_db_path is not None
            else {}
        )
        query = bounded_search(search).lower()
        page_limit = clamp_limit(limit)
        page_offset = clamp_offset(offset)
        user_ids = sorted(
            {session.user_id for session in snapshot.sessions}
            | {event.user_id for event in snapshot.events}
            | (set(cost_ledger.users) if cost_ledger.available else set())
        )
        items: list[JsonObject] = []
        for user_id in user_ids:
            identity_match = _TELEGRAM_DIRECT_USER_ID_RE.match(user_id)
            identity = (
                identities.get(int(identity_match.group("user_id")))
                if identity_match is not None
                else None
            )
            display_name = identity[0] if identity else None
            username = identity[1] if identity else None
            searchable_identity = " ".join(
                item for item in (display_name, username) if item
            ).lower()
            if (
                query
                and query not in user_id.lower()
                and query not in searchable_identity
            ):
                continue
            sessions = [
                session for session in snapshot.sessions if session.user_id == user_id
            ]
            sessions.sort(key=_session_sort_key, reverse=True)
            events = [event for event in snapshot.events if event.user_id == user_id]
            stats = _event_stats(events)
            if cost_ledger.available:
                cumulative_cost, monthly_cost = _ledger_costs(
                    cost_ledger.users, cost_ledger.monthly_users, user_id
                )
            else:
                cumulative_cost = _event_cost_summary(events, until=now)
                monthly_cost = _event_cost_summary(events, since=month_start, until=now)
            latest = sessions[0] if sessions else None
            versions = [
                version
                for _, version in (
                    _session_version(item.session_id) for item in sessions
                )
                if version is not None
            ]
            items.append(
                {
                    "user_id": user_id,
                    "display_name": display_name,
                    "username": username,
                    "session_count": len(sessions),
                    "reset_count": max(0, max(versions, default=1) - 1),
                    "retained_history": len(sessions) > 1,
                    "latest_session_id": latest.session_id if latest else None,
                    "latest_update_at": (
                        _iso_timestamp(latest.updated_at) if latest else None
                    ),
                    "message_count": stats["messages"],
                    "invocation_count": stats["invocations"],
                    "tokens": stats["tokens"],
                    "error_count": stats["errors"],
                    **_cost_fields(cumulative_cost, monthly_cost),
                }
            )
        return _paged(
            items, page_limit, page_offset, [*snapshot.warnings, *cost_ledger.warnings]
        )

    async def list_sessions(self, user_id: str, limit: int, offset: int) -> JsonObject:
        snapshot = await self._snapshot()
        now = datetime.now(tz=UTC).timestamp()
        month_start = _month_start_timestamp(now)
        cost_ledger = await self._cost_ledger(
            selected_since=None,
            selected_until=now,
        )
        page_limit = clamp_limit(limit)
        page_offset = clamp_offset(offset)
        selected = [
            session for session in snapshot.sessions if session.user_id == user_id
        ]
        selected.sort(key=_session_sort_key, reverse=True)
        grouped = self._events_by_session(snapshot)
        latest = selected[0].session_id if selected else None
        retained_ids = [session.session_id for session in selected[1:]]
        # Fallback costs sum each session's events in database order.
        session_costs, monthly_session_costs = (
            ({}, {})
            if cost_ledger.available
            else _group_event_costs(
                snapshot.events,
                group_key="session_id",
                month_start=month_start,
                now=now,
            )
        )
        items: list[JsonObject] = []
        for session in selected:
            key = (user_id, session.session_id)
            events = grouped.get(key, [])
            if cost_ledger.available:
                cumulative_cost, monthly_cost = _ledger_costs(
                    cost_ledger.sessions, cost_ledger.monthly_sessions, key
                )
            else:
                group_key = f"{user_id}\x00{session.session_id}"
                cumulative_cost = session_costs.get(
                    group_key, _event_cost_summary(events, until=now)
                )
                monthly_cost = monthly_session_costs.get(
                    group_key,
                    _event_cost_summary(events, since=month_start, until=now),
                )
            items.append(
                _session_item(
                    session,
                    events,
                    is_current=session.session_id == latest,
                    retained_session_ids=retained_ids,
                    cost_fields=_cost_fields(cumulative_cost, monthly_cost),
                )
            )
        return _paged(
            items, page_limit, page_offset, [*snapshot.warnings, *cost_ledger.warnings]
        )

    async def get_session(self, user_id: str, session_id: str) -> JsonObject | None:
        snapshot = await self._snapshot()
        session = next(
            (
                item
                for item in snapshot.sessions
                if item.user_id == user_id and item.session_id == session_id
            ),
            None,
        )
        if session is None:
            return None
        all_user_sessions = [
            item for item in snapshot.sessions if item.user_id == user_id
        ]
        all_user_sessions.sort(key=_session_sort_key, reverse=True)
        latest = all_user_sessions[0].session_id if all_user_sessions else None
        retained_ids = [
            item.session_id
            for item in all_user_sessions
            if item.session_id != session_id
        ]
        selected_events = _session_events(
            snapshot.events, user_id=user_id, session_id=session_id
        )
        now = datetime.now(tz=UTC).timestamp()
        month_start = _month_start_timestamp(now)
        cost_ledger = await self._cost_ledger(
            selected_since=None,
            selected_until=now,
        )
        if cost_ledger.available:
            cumulative_cost, monthly_cost = _ledger_costs(
                cost_ledger.sessions,
                cost_ledger.monthly_sessions,
                (user_id, session_id),
            )
        else:
            cumulative_cost = _event_cost_summary(selected_events, until=now)
            monthly_cost = _event_cost_summary(
                selected_events,
                since=month_start,
                until=now,
            )
        item = _session_item(
            session,
            selected_events,
            is_current=session.session_id == latest,
            retained_session_ids=retained_ids,
            cost_fields=_cost_fields(cumulative_cost, monthly_cost),
        )
        item["messages"] = [
            message for event in selected_events for message in _event_messages(event)
        ]
        item["degraded"] = bool(snapshot.warnings)
        item["warnings"] = [*snapshot.warnings, *cost_ledger.warnings]
        return item

    async def list_logs(self, level: str | None, search: str, limit: int) -> JsonObject:
        page_limit = clamp_limit(limit, maximum=MAX_LOG_PAGE_SIZE)
        query = bounded_search(search).lower()
        scan = await asyncio.to_thread(
            _scan_jsonl_sync, self.log_dir / "blacki-telemetry.log"
        )
        items: list[JsonObject] = []
        wanted_level = str(level).upper() if level else ""
        for record in scan.records:
            item = _log_item(record)
            item_level = str(item.get("level", "")).upper()
            if wanted_level and item_level != wanted_level:
                continue
            if (
                query
                and query
                not in json.dumps(item, ensure_ascii=False, sort_keys=True).lower()
            ):
                continue
            items.append(item)
        items.sort(key=_log_sort_key, reverse=True)
        return _paged(
            items, page_limit, 0, _scan_warning(scan, missing=MISSING_TELEMETRY_WARNING)
        )

    async def list_traces(
        self, status: str | None, search: str, limit: int
    ) -> JsonObject:
        page_limit = clamp_limit(limit, maximum=MAX_TRACE_PAGE_SIZE)
        query = bounded_search(search)
        wanted_status = str(status).upper() if status else ""
        scan = await asyncio.to_thread(
            scan_traces_sync, self.log_dir / "blacki-traces.log"
        )
        items: list[JsonObject] = []
        for summary, spans in _trace_groups(_trace_spans(scan)):
            if (
                wanted_status
                and str(summary.get("status", "")).upper() != wanted_status
            ):
                continue
            if query and not (
                _trace_matches(summary, query)
                or any(_trace_matches(span, query) for span in spans)
            ):
                continue
            items.append(summary)
        return _paged(
            items, page_limit, 0, _scan_warning(scan, missing=MISSING_TRACES_WARNING)
        )

    async def get_trace(self, trace_id: str) -> JsonObject | None:
        scan = await asyncio.to_thread(
            scan_traces_sync, self.log_dir / "blacki-traces.log"
        )
        requested = str(trace_id)
        groups = _trace_groups(
            item for item in _trace_spans(scan) if item.get("trace_id") == requested
        )
        if not groups:
            return None
        summary, spans = groups[0]
        ordered_spans = sorted(spans, key=_trace_sort_key, reverse=True)
        result = dict(summary)
        result["spans"] = ordered_spans
        result["span_count"] = len(ordered_spans)
        warnings = _scan_warning(scan, missing=MISSING_TRACES_WARNING)
        result["degraded"] = bool(warnings)
        result["warnings"] = warnings
        return result
