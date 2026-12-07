"""Small, JSON-friendly types and limits used by the local dashboard."""

from __future__ import annotations

from typing import Any, TypeAlias

JsonValue: TypeAlias = Any
JsonObject: TypeAlias = dict[str, JsonValue]

DEFAULT_PAGE_SIZE = 50
MAX_PAGE_SIZE = 200
MAX_LOG_PAGE_SIZE = 200
MAX_TRACE_PAGE_SIZE = 200
MAX_SEARCH_LENGTH = 128
MAX_JSONL_LINE_BYTES = 1 * 1024 * 1024
MAX_TRACE_JSONL_LINE_BYTES = 8 * 1024 * 1024
MAX_TRACE_JSONL_TAIL_BYTES = 128 * 1024 * 1024
MAX_JSONL_TAIL_BYTES = 16 * 1024 * 1024
MAX_ACCEPTED_JSONL_RECORDS = 10_000
MAX_DATABASE_ROWS = 100_000

DEGRADED_DATABASE_WARNING = "Session data is temporarily unavailable."
MISSING_EVENTS_WARNING = "Session event history is unavailable."
MISSING_TELEMETRY_WARNING = "Telemetry log is unavailable."
MISSING_TRACES_WARNING = "Trace log is unavailable."


def page_result(
    items: list[JsonObject],
    *,
    total: int,
    limit: int,
    offset: int,
    warnings: list[str] | None = None,
) -> JsonObject:
    """Build a consistent paginated response without leaking internals."""
    safe_warnings = list(warnings or [])
    return {
        "items": items,
        "total": max(0, int(total)),
        "limit": max(0, int(limit)),
        "offset": max(0, int(offset)),
        "degraded": bool(safe_warnings),
        "warnings": safe_warnings,
    }


def _clamp_int(value: int, *, default: int, minimum: int, maximum: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        parsed = default
    return min(max(minimum, parsed), maximum)


def clamp_limit(value: int, *, maximum: int = MAX_PAGE_SIZE) -> int:
    """Clamp a caller-supplied page size to a safe positive range."""
    return _clamp_int(value, default=DEFAULT_PAGE_SIZE, minimum=1, maximum=maximum)


def clamp_offset(value: int) -> int:
    """Clamp an offset and prevent pathological integer values."""
    return _clamp_int(value, default=0, minimum=0, maximum=MAX_DATABASE_ROWS)


def bounded_search(value: str | None) -> str:
    """Normalize a plain substring search to its documented maximum length."""
    return str(value)[:MAX_SEARCH_LENGTH] if value else ""
