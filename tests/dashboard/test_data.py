"""Focused contract and security tests for the local dashboard store."""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import closing
from datetime import UTC, datetime, tzinfo
from io import BytesIO
from pathlib import Path
from typing import Any, cast

import pytest

from blacki.core.observability.ledger import UsageRecord, write_usage_record
from blacki.models.costs import observe_openai_usage
from blacki.runtime.lifecycle import begin_cost_capture
from blacki.surfaces.dashboard import DashboardStore
from blacki.surfaces.dashboard.data import (
    _activity_series,
    _attachment_item,
    _attributes,
    _cost_fields,
    _event_cost,
    _event_cost_summary,
    _event_is_error,
    _event_messages,
    _event_stats,
    _event_usage,
    _EventRow,
    _in_window,
    _iso_timestamp,
    _iter_raw_jsonl_lines,
    _JsonlScan,
    _load_snapshot_sync,
    _load_telegram_identities_sync,
    _log_item,
    _money_value,
    _normalize_epoch_seconds,
    _number,
    _otel_id,
    _parse_json_object,
    _parse_timestamp,
    _scan_jsonl_sync,
    _scan_warning,
    _select_table_rows,
    _session_item,
    _session_version,
    _SessionRow,
    _tool_status,
    _trace_groups,
    _trace_item,
    _trace_latency_stats,
    _trace_matches,
    _trace_summary,
    _window_bounds,
)
from blacki.surfaces.dashboard.models import clamp_limit, clamp_offset


def _make_db(path: Path) -> None:
    with closing(sqlite3.connect(path)) as db, db:
        db.executescript(
            "PRAGMA journal_mode=WAL;"
            "CREATE TABLE sessions (app_name TEXT NOT NULL, user_id TEXT NOT NULL,"
            " id TEXT NOT NULL, state TEXT, create_time TEXT, update_time TEXT,"
            " PRIMARY KEY (app_name, user_id, id));"
            "CREATE TABLE events (id TEXT NOT NULL, app_name TEXT NOT NULL,"
            " user_id TEXT NOT NULL, session_id TEXT NOT NULL, invocation_id TEXT,"
            " timestamp REAL, event_data TEXT);"
        )


def _insert_session(
    path: Path,
    user_id: str,
    session_id: str,
    *,
    created: str = "2026-08-15T10:00:00+00:00",
    updated: str = "2026-08-15T10:01:00+00:00",
) -> None:
    with closing(sqlite3.connect(path)) as db, db:
        db.execute(
            "INSERT INTO sessions VALUES (?,?,?,?,?,?)",
            ("blacki", user_id, session_id, "{}", created, updated),
        )


def _insert_event(
    path: Path,
    event_id: str,
    user_id: str,
    session_id: str,
    timestamp: float,
    data: dict[str, object],
) -> None:
    with closing(sqlite3.connect(path)) as db, db:
        db.execute(
            "INSERT INTO events VALUES (?,?,?,?,?,?,?)",
            (
                event_id,
                "blacki",
                user_id,
                session_id,
                str(data.get("invocation_id", "")),
                timestamp,
                json.dumps(data),
            ),
        )


def _text_event(
    event_id: str,
    role: str,
    text: str,
    timestamp: float,
    *,
    invocation_id: str = "inv-1",
) -> dict[str, object]:
    return {
        "id": event_id,
        "timestamp": timestamp,
        "invocation_id": invocation_id,
        "author": "user" if role == "user" else "root_agent",
        "content": {"role": role, "parts": [{"text": text}]},
    }


def _usage_record(**overrides: Any) -> UsageRecord:
    base: dict[str, Any] = {
        "dedupe_key": "k",
        "observed_at": 0.0,
        "user_id": "user-1",
        "session_id": "session-1",
        "invocation_id": "inv-1",
        "model": "openai/test",
        "provider_response_id": "gen-1",
        "input_tokens": 10,
        "output_tokens": 5,
        "total_tokens": 15,
        "cost_usd": 0.25,
        "upstream_cost_usd": 0.2,
        "estimated_cost_usd": None,
        "cost_kind": "reported",
        "cost_source": "provider_usage",
    }
    return UsageRecord(**(base | overrides))


async def test_sessions_users_replay_versions_and_overview(tmp_path: Path) -> None:
    db = tmp_path / "sessions.db"
    _make_db(db)
    for uid, sid in (
        ("user-1", "telegram-chat-1-v1"),
        ("user-1", "telegram-chat-1-v2"),
        ("user-2", "other-session"),
    ):
        _insert_session(db, uid, sid)
    human = _text_event("human", "user", "<script>alert(1)</script>", 1_781_000_000.0)
    human["content"] = {
        "role": "user",
        "parts": [
            {"text": "<script>alert(1)</script>"},
            {"inlineData": {"mimeType": "image/png", "data": "binary-secret"}},
            {"file_data": {"mime_type": "application/pdf", "file_uri": "secret"}},
        ],
    }
    _insert_event(db, "human", "user-1", "telegram-chat-1-v1", 1_781_000_000.0, human)
    _insert_event(
        db,
        "model",
        "user-1",
        "telegram-chat-1-v1",
        1_781_000_001.0,
        {
            **_text_event("model", "model", "A safe answer", 1_781_000_001.0),
            "usage_metadata": {
                "promptTokenCount": 4,
                "candidatesTokenCount": 7,
                "totalTokenCount": 11,
            },
        },
    )
    _insert_event(
        db,
        "thought-tools",
        "user-1",
        "telegram-chat-1-v1",
        1_781_000_002.0,
        {
            "id": "thought-tools",
            "timestamp": 1_781_000_002.0,
            "invocation_id": "inv-1",
            "author": "root_agent",
            "content": {
                "role": "model",
                "parts": [
                    {"text": "private thought", "thought": True},
                    {
                        "function_call": {
                            "name": "dangerous_tool",
                            "args": {"secret": "do-not-return"},
                        }
                    },
                    {
                        "function_response": {
                            "name": "dangerous_tool",
                            "response": {"result": "do-not-return"},
                        }
                    },
                    {"inlineData": {"data": "binary"}},
                ],
            },
        },
    )
    _insert_event(
        db,
        "reset-human",
        "user-1",
        "telegram-chat-1-v2",
        1_781_000_003.0,
        _text_event("reset-human", "user", "new generation", 1_781_000_003.0),
    )

    store = DashboardStore(db, tmp_path)
    users = await store.list_users("user-1", 10, 0)
    assert (users["total"], users["items"][0]["session_count"]) == (1, 2)
    assert users["items"][0]["reset_count"] == 1
    assert users["items"][0]["retained_history"] is True

    sessions = await store.list_sessions("user-1", 10, 0)
    assert [i["version"] for i in sessions["items"]] == [2, 1]
    assert sessions["items"][0]["is_current"] is True
    assert sessions["items"][0]["retained_session_ids"] == ["telegram-chat-1-v1"]

    replay = await store.get_session("user-1", "telegram-chat-1-v1")
    assert replay is not None
    assert [m["role"] for m in replay["messages"] if "role" in m] == ["human", "model"]
    assert replay["messages"][0]["text"] == "<script>alert(1)</script>"
    assert [
        m["mime_type"] for m in replay["messages"] if m.get("type") == "attachment"
    ] == ["image/png", "application/pdf", "unknown"]
    blob = json.dumps(replay)
    assert all(
        s not in blob
        for s in ("private thought", "do-not-return", "binary-secret", "file_uri")
    )
    assert any(m.get("name") == "dangerous_tool" for m in replay["messages"])
    assert replay["reset_generation"] == 0

    ov = await store.get_overview("all")
    s = ov["stats"]
    assert (s["users"], s["sessions"], s["messages"], s["tokens"]) == (2, 3, 3, 11)
    assert s["cumulative_cost_usd"] is None and ov["activity"]


async def test_cost_ledger_and_estimates_projection(tmp_path: Path) -> None:
    db, ledger = tmp_path / "sessions.db", tmp_path / "costs.db"
    _make_db(db)
    _insert_session(db, "user-1", "session-1")
    _insert_session(db, "user-2", "session-2")
    now = datetime.now(tz=UTC).timestamp()
    ev = _text_event("model-current", "model", "current", now - 20)
    ev["usage_metadata"] = {
        "promptTokenCount": 10,
        "candidatesTokenCount": 5,
        "totalTokenCount": 15,
    }
    _insert_event(db, "model-current", "user-1", "session-1", now - 20, ev)
    for rec in (
        _usage_record(dedupe_key="cur-1", observed_at=now - 20),
        _usage_record(
            dedupe_key="old-1",
            observed_at=now - 40 * 86400,
            invocation_id="inv-old",
            provider_response_id="gen-old",
            input_tokens=20,
            output_tokens=10,
            total_tokens=30,
            cost_usd=0.75,
            upstream_cost_usd=0.7,
        ),
        _usage_record(
            dedupe_key="cur-2",
            observed_at=now - 10,
            user_id="user-2",
            session_id="session-2",
            invocation_id="inv-2",
            provider_response_id="gen-2",
            cost_usd=0.5,
            upstream_cost_usd=0.45,
        ),
    ):
        write_usage_record(ledger, rec)

    store = DashboardStore(db, tmp_path, cost_ledger_path=ledger)
    ov = (await store.get_overview("all"))["stats"]
    assert (
        ov["cumulative_cost_usd"],
        ov["monthly_cost_usd"],
        ov["average_user_monthly_cost_usd"],
        ov["monthly_cost_users"],
        ov["cost_coverage"],
    ) == (1.5, 0.75, 0.375, 2, 1.0)
    u1 = next(
        i
        for i in (await store.list_users("", 50, 0))["items"]
        if i["user_id"] == "user-1"
    )
    assert (u1["cumulative_cost_usd"], u1["monthly_cost_usd"]) == (1.0, 0.25)
    s1 = (await store.list_sessions("user-1", 50, 0))["items"][0]
    assert (s1["cost_usd"], s1["monthly_cost_usd"]) == (1.0, 0.25)
    detail = await store.get_session("user-1", "session-1")
    assert detail is not None
    assert (detail["cumulative_cost_usd"], detail["monthly_cost_usd"]) == (1.0, 0.25)

    # Estimated-only ledger + OpenAI catalog estimate.
    est_ledger = tmp_path / "est.db"
    write_usage_record(
        est_ledger,
        _usage_record(
            dedupe_key="est-only",
            observed_at=now - 10,
            user_id="user-est",
            session_id="session-est",
            cost_usd=None,
            upstream_cost_usd=None,
            estimated_cost_usd=0.125,
            cost_kind="estimated",
            cost_source="litellm_response_cost",
        ),
    )
    _insert_session(db, "user-est", "session-est")
    est_store = DashboardStore(db, tmp_path, cost_ledger_path=est_ledger)
    est_ov = (await est_store.get_overview("all"))["stats"]
    assert (est_ov["cost_kind"], est_ov["monthly_estimated_cost_usd"]) == (
        "estimated",
        0.125,
    )
    assert est_ov["average_user_monthly_cost_usd"] == 0.125
    assert (await est_store.list_sessions("user-est", 50, 0))["items"][0][
        "monthly_estimated_cost_usd"
    ] == 0.125

    oai_ledger = tmp_path / "oai.db"
    _insert_session(db, "user-openai", "session-openai")
    begin_cost_capture(
        user_id="user-openai", session_id="session-openai", invocation_id="inv-oai"
    )
    await observe_openai_usage(
        {
            "input_tokens": 10_000,
            "input_tokens_details": {"cached_tokens": 4_000},
            "output_tokens": 1_000,
            "total_tokens": 11_000,
        },
        "gpt-6.1-terra",
        oai_ledger,
    )
    oai_store = DashboardStore(db, tmp_path, cost_ledger_path=oai_ledger)
    oai_ov = (await oai_store.get_overview("all"))["stats"]
    assert (oai_ov["cost_kind"], oai_ov["cost"]["source"]) == ("estimated", "ledger")
    assert oai_ov["cumulative_estimated_cost_usd"] == pytest.approx(0.0112)
    assert (await oai_store.list_sessions("user-openai", 50, 0))["items"][0][
        "monthly_estimated_cost_usd"
    ] == pytest.approx(0.0112)


@pytest.mark.parametrize(
    ("meta", "kind", "expected_field", "expected_val"),
    [
        (
            {"cost_usd": 0.003, "upstream_cost_usd": 0.002, "cost_kind": "reported"},
            "reported",
            "cumulative_cost_usd",
            0.003,
        ),
        (
            {
                "estimated_cost_usd": 0.0112,
                "cost_kind": "estimate",
                "cost_source": "catalog_price",
            },
            "estimated",
            "cumulative_estimated_cost_usd",
            0.0112,
        ),
    ],
)
async def test_event_metadata_cost_without_ledger(
    tmp_path: Path,
    meta: dict[str, Any],
    kind: str,
    expected_field: str,
    expected_val: float,
) -> None:
    db = tmp_path / "sessions.db"
    _make_db(db)
    _insert_session(db, "user-1", "session-1")
    ts = datetime.now(tz=UTC).timestamp() - 10
    ev = _text_event("cost-event", "model", "answer", ts)
    ev["usage_metadata"] = {"totalTokenCount": 11_000}
    ev["custom_metadata"] = {"blacki.cost": meta}
    _insert_event(db, "cost-event", "user-1", "session-1", ts, ev)

    store = DashboardStore(db, tmp_path)
    ov = (await store.get_overview("all"))["stats"]
    assert (ov["cost_kind"], ov["cost"]["source"]) == (kind, "event_metadata")
    assert ov[expected_field] == pytest.approx(expected_val)
    sessions = await store.list_sessions("user-1", 50, 0)
    assert sessions["items"][0]["cost_source"] == kind


async def test_identities_wal_degradation_and_error_rates(tmp_path: Path) -> None:
    db, id_db = tmp_path / "sessions.db", tmp_path / "tools.db"
    _make_db(db)
    _insert_session(db, "telegram-chat-42", "telegram-chat-42-v1")
    with closing(sqlite3.connect(id_db)) as conn, conn:
        conn.execute(
            "CREATE TABLE telegram_identities (telegram_user_id INTEGER PRIMARY KEY,"
            " display_name TEXT NOT NULL, username TEXT, updated_at TEXT NOT NULL)"
        )
        conn.execute(
            "INSERT INTO telegram_identities VALUES "
            "(42,'Ada Lovelace','ada','2026-08-20T00:00:00+00:00')"
        )
    users = await DashboardStore(db, tmp_path, identity_db_path=id_db).list_users(
        "ada", 50, 0
    )
    assert (
        users["total"],
        users["items"][0]["display_name"],
        users["items"][0]["username"],
    ) == (1, "Ada Lovelace", "ada")
    assert _load_telegram_identities_sync(tmp_path / "missing.db") == {}
    corrupt = tmp_path / "corrupt.db"
    corrupt.write_bytes(b"not a sqlite database")
    assert _load_telegram_identities_sync(corrupt) == {}

    # WAL concurrent read.
    writer = sqlite3.connect(db, isolation_level=None)
    writer.execute("BEGIN IMMEDIATE")
    writer.execute("UPDATE sessions SET state = '{\"pending\":true}'")
    try:
        res = await DashboardStore(db, tmp_path).list_users("", 50, 0)
        assert not res["degraded"] and res["items"][0]["user_id"] == "telegram-chat-42"
    finally:
        writer.rollback()
        writer.close()

    # Missing/corrupt DB degradation.
    missing = await DashboardStore(tmp_path / "missing.db", tmp_path).list_users(
        "", 50, 0
    )
    assert missing["degraded"] and all(
        "missing.db" not in w for w in missing["warnings"]
    )
    bad = await DashboardStore(corrupt, tmp_path).list_sessions("u", 50, 0)
    assert bad["degraded"] and all("not a sqlite" not in w for w in bad["warnings"])
    assert await DashboardStore(corrupt, tmp_path).get_session("u", "s") is None

    # Error rate counts failed invocations once.
    for eid in ("failed-start", "failed-end"):
        _insert_event(
            db,
            eid,
            "telegram-chat-42",
            "telegram-chat-42-v1",
            1_781_000_000.0,
            {
                **_text_event(
                    eid, "model", "failed", 1_781_000_000.0, invocation_id="failed-inv"
                ),
                "error": "provider failure",
            },
        )
    (tmp_path / "blacki-telemetry.log").write_text(
        json.dumps(
            {"timestamp": 1_781_000_000.0, "level": "ERROR", "message": "failed"}
        )
        + "\n",
        encoding="utf-8",
    )
    (tmp_path / "blacki-traces.log").write_text(
        json.dumps(
            {
                "name": "failed-request",
                "context": {"trace_id": "t-1", "span_id": "s-1"},
                "start_time": 1_781_000_000.0,
                "end_time": 1_781_000_001.0,
                "status": "ERROR",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    ov = (await DashboardStore(db, tmp_path).get_overview("all"))["stats"]
    assert (
        ov["requests"],
        ov["errors"],
        ov["request_errors"],
        ov["log_errors"],
        ov["trace_errors"],
        ov["error_rate"],
    ) == (1, 1, 1, 1, 1, 1.0)


async def test_logs_traces_windowing_and_limits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = DashboardStore(tmp_path / "missing.db", tmp_path)
    # Missing files & unknown window.
    assert (await store.list_logs(None, "x" * 500, 9999))["limit"] == 200
    assert (await store.list_traces(None, "x" * 500, 9999))["degraded"] is True
    bad_win = await store.get_overview("bad-window")
    assert bad_win["window"] == "24h" and any(
        "Unknown window" in w for w in bad_win["warnings"]
    )

    secret_msg = "Bearer abc.def and api_key=super-secret at /Users/me/file.py"  # noqa: S105
    rows = [
        {
            "body": secret_msg,
            "severity_text": "ERROR",
            "attributes": {"exception.stacktrace": "ValueError: /private/path"},
            "timestamp": "2026-08-15T10:00:00.000000Z",
            "trace_id": "0x" + "a" * 32,
            "span_id": "0x" + "b" * 16,
            "event_name": "",
            "instrumentation_scope": {"name": "blacki.test", "version": None},
        },
        {
            "body": None,
            "severity_text": None,
            "timestamp": "2026-08-15T10:01:00.000000Z",
            "trace_id": "0x" + "0" * 32,
            "event_name": "gen_ai.client.inference.operation.details",
            "instrumentation_scope": {"name": "gcp.vertex.agent"},
        },
        {"body": {"structured": "needle"}, "severity_text": "INFO", "timestamp": 150},
        {"level": "INFO", "name": "legacy", "message": "final line", "timestamp": 50},
    ]
    (tmp_path / "blacki-telemetry.log").write_bytes(
        b"\xff\xfe malformed\n"
        + json.dumps(rows[0]).encode()
        + b"\n{"
        + b"x" * (1024 * 1024 + 10)
        + b"}\n"
        + b"\n".join(json.dumps(r).encode() for r in rows[1:])
    )
    logs = await store.list_logs("ERROR", "", 10)
    err = logs["items"][0]
    assert (err["message"], err["logger"], err["trace_id"], err["span_id"]) == (
        secret_msg,
        "blacki.test",
        "a" * 32,
        "b" * 16,
    )
    assert any("malformed" in w for w in logs["warnings"])
    assert any("1 MiB" in w for w in logs["warnings"])
    ev = (await store.list_logs(None, "operation.details", 10))["items"][0]
    assert ev["trace_id"] is None and "level" not in ev
    assert (await store.list_logs(None, "needle", 10))["items"][0][
        "message"
    ] == '{"structured": "needle"}'
    assert (await store.list_logs(None, "final", 10))["items"][0]["logger"] == "legacy"

    attrs = {
        "gen_ai.request.model": "model-x",
        "gen_ai.input.messages": '[{"role":"user","parts":[]}]',
        "gen_ai.usage.input_tokens": 3,
        "nested": [1, 2],
    }
    spans = [
        {
            "name": "root",
            "context": {"trace_id": "0x" + "1" * 32, "span_id": "0x" + "2" * 16},
            "kind": "SpanKind.INTERNAL",
            "parent_id": "0x" + "3" * 16,
            "start_time": 100,
            "end_time": 105,
            "status": {"status_code": "OK"},
            "attributes": attrs,
            "events": [
                {
                    "name": "exception",
                    "timestamp": 101,
                    "attributes": {"exception.message": "boom"},
                },
                None,
                {"name": 3},
            ],
        },
        {
            "name": "child",
            "context": {"trace_id": "0x" + "1" * 32, "span_id": "a2"},
            "start_time": 102,
            "end_time": 110,
            "status": "ERROR",
        },
        {
            "name": "newer",
            "context": {"trace_id": "trace-b", "span_id": "b1"},
            "start_time": 200,
            "end_time": 202,
            "status": "OK",
        },
        {
            "name": "damaged",
            "context": {"trace_id": "damaged-trace"},
            "start_time": 10**100,
            "end_time": -(10**100),
            "status": "OK",
        },
        {"name": "no-context"},
    ]
    (tmp_path / "blacki-traces.log").write_text(
        "\n".join(map(json.dumps, spans)) + "\n", encoding="utf-8"
    )
    traces = await store.list_traces("error", "model-x", 10)
    assert (traces["total"], traces["items"][0]["duration_ms"]) == (1, 10_000.0)
    assert traces["items"][0]["attributes"] == attrs
    assert (await store.list_traces(None, "child", 10))["total"] == 1
    assert (await store.list_traces("FATAL", "", 10))["items"] == []
    assert (await store.list_traces(None, "nonexistent-needle", 10))["items"] == []
    found = await store.get_trace("1" * 32)
    assert found is not None and found["span_count"] == 2
    assert found["spans"][0]["span_id"] == "a2"
    assert found["spans"][1]["events"][0]["attributes"] == {"exception.message": "boom"}
    assert await store.get_trace("not-present") is None

    damaged = next(
        i
        for i in (await store.list_traces(None, "", 10))["items"]
        if i["trace_id"] == "damaged-trace"
    )
    assert damaged["start_time"] is None and damaged["end_time"] is None

    monkeypatch.setattr(
        "blacki.surfaces.dashboard.data._window_bounds",
        lambda _w: ("1h", 90.0, 150.0, []),
    )
    win_ov = (await store.get_overview("1h"))["stats"]
    assert (
        win_ov["log_records"],
        win_ov["trace_spans"],
        win_ov["traces"],
        win_ov["avg_latency_ms"],
        win_ov["p95_latency_ms"],
    ) == (1, 2, 1, 10_000.0, 10_000.0)


async def test_old_adk_columns_and_malformed_events_are_adapted(tmp_path: Path) -> None:
    db = tmp_path / "old.db"
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.executescript(
            "CREATE TABLE sessions (app_name TEXT, user_id TEXT, id TEXT, state TEXT);"
            "CREATE TABLE events (id TEXT, app_name TEXT, user_id TEXT,"
            " session_id TEXT, invocation_id TEXT, timestamp REAL, author TEXT,"
            " content TEXT, usage_metadata TEXT, error_code TEXT, error_message TEXT,"
            " partial INTEGER, turn_complete INTEGER);"
        )
        conn.execute("INSERT INTO sessions VALUES ('blacki','legacy','legacy-v1','{}')")
        conn.execute(
            "INSERT INTO events VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                "legacy-ev",
                "blacki",
                "legacy",
                "legacy-v1",
                "",
                1_781_000_100,
                "user",
                json.dumps({"role": "user", "parts": [{"text": "legacy"}]}),
                json.dumps({"promptTokenCount": "2"}),
                "E_TEST",
                "failed",
                0,
                1,
            ),
        )
        conn.execute(
            "INSERT INTO events VALUES ('bad','blacki','legacy','legacy-v1','inv',"
            "NULL,'agent','not-json','not-json',NULL,NULL,NULL,NULL)"
        )
    sess = await DashboardStore(db, tmp_path).get_session("legacy", "legacy-v1")
    assert sess is not None
    assert (sess["messages"][0]["text"], sess["input_tokens"], sess["error_count"]) == (
        "legacy",
        2,
        1,
    )
    assert any("decoded" in w for w in sess["warnings"])


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (True, None),
        (object(), None),
        ("   ", None),
        ("not-a-date", None),
        (float("nan"), None),
        ("5.5", 5.5),
        (1_781_000_000_000, 1_781_000_000),
        (1_781_000_000_000_000, 1_781_000_000),
        (1_781_000_000_000_000_000, 1_781_000_000),
        (10**100, None),
        (10**1000, None),
        ("1e100", None),
    ],
)
def test_parse_timestamp_cases(raw: Any, expected: float | None) -> None:
    assert _parse_timestamp(raw) == expected


def test_defensive_adapters_and_cost_helpers() -> None:
    for v in (True, -2, "bad", object()):
        assert _number(v) == 0
    assert _parse_json_object({"x": 1}) == ({"x": 1}, False)
    assert _parse_json_object(b'{"x": 1}') == ({"x": 1}, False)
    assert _parse_json_object(None) == ({}, False)
    assert _parse_json_object("[]")[1] is True and _parse_json_object(3)[1] is True
    assert _iso_timestamp(10**100) is None
    assert _parse_timestamp(datetime(2026, 1, 1)) is not None
    assert _parse_timestamp("2026-01-01T00:00:00") is not None
    assert _window_bounds(None)[0] == "24h"
    assert (
        _window_bounds("1w")[1] is not None and _window_bounds("9999d")[1] is not None
    )
    assert (
        _in_window(None, None, 10),
        _in_window(5, 10, 20),
        _in_window(15, 10, 20),
    ) == (
        False,
        False,
        True,
    )
    big = "chat-v" + "9" * 5000
    assert (
        _session_version("plain"),
        _session_version("chat-v2"),
        _session_version(big),
    ) == (("plain", None), ("chat", 2), (big, None))
    assert _tool_status({"status": "failed"}) == "error"
    assert _tool_status({"error": "x"}) == "error"
    assert _tool_status({"response": {"error": "x"}}) == "error"
    assert _tool_status({}) == "completed"
    assert _attributes(None) == {} and _attributes({"k": "v"}) == {"k": "v"}
    assert _otel_id("0xabc") == "abc" and _otel_id(None) is None
    assert _trace_item({"name": "no-id"}) is None
    ct = _trace_item(
        {
            "context": {"trace_id": "cost"},
            "kind": 1,
            "startTime": "2026-01-01T00:00:00Z",
            "endTime": "2025-01-01T00:00:00Z",
            "attributes": {
                "gen_ai.usage.cost": 0.004,
                "gen_ai.usage.cost_estimate": 0.005,
                "gen_ai.cost.upstream_inference_cost": 0.003,
                "gen_ai.cost.source": "catalog_price",
            },
        }
    )
    assert ct is not None and (ct["cost_usd"], ct["kind"], ct["cost_source"]) == (
        0.004,
        "1",
        "catalog_price",
    )
    assert _trace_summary([ct])["upstream_cost_usd"] == 0.003
    none_k = _trace_item({"context": {"trace_id": "nk"}, "kind": None})
    str_k = _trace_item({"context": {"trace_id": "sk"}, "kind": "internal"})
    assert none_k is not None and none_k["kind"] is None
    assert str_k is not None and str_k["kind"] == "internal"

    ts = datetime.now(tz=UTC).timestamp() - 1
    ev = lambda data: _EventRow("e", "u", "s", "i", ts, data)  # noqa: E731
    bad_values: tuple[Any, ...] = (
        "not-json",
        [],
        {"blacki.cost": "not-json"},
        {"blacki.cost": []},
        {"blacki.cost": {"cost_kind": "invalid"}},
    )
    for bad in bad_values:
        assert _event_cost(ev({"custom_metadata": bad})) is None
    for val in ("not-a-number", float("nan"), -1):
        assert _money_value(val) is None
    assert _event_cost(
        ev({"custom_metadata": json.dumps({"blacki.cost": {"cost_usd": 0.1}})})
    )
    assert _event_cost(
        ev({"custom_metadata": {"blacki.cost": {"cost_kind": "unknown"}}})
    )
    direct = _event_cost(ev({"custom_metadata": {"cost_usd": 0.2}}))
    assert direct is not None and direct["cost_usd"] == 0.2
    str_est = _event_cost(
        ev(
            {
                "custom_metadata": {
                    "blacki.cost": json.dumps({"estimated_cost_usd": 0.3})
                }
            }
        )
    )
    assert str_est is not None and str_est["estimated_cost_usd"] == 0.3

    est_ev = ev(
        {
            "usage_metadata": {"totalTokenCount": 2},
            "custom_metadata": {"blacki.cost": {"estimated_cost_usd": 0.3}},
        }
    )
    summ = _event_cost_summary([est_ev])
    assert (summ["estimated_records"], summ["usage_records"]) == (1, 1)
    for cum, src in (
        (
            {"cost_usd": None, "estimated_cost_usd": 0.3, "usage_records": 1},
            "estimated",
        ),
        (
            {"cost_usd": None, "estimated_cost_usd": None, "upstream_cost_usd": 0.2},
            "upstream_only",
        ),
        (
            {"cost_usd": None, "estimated_cost_usd": None, "usage_records": 1},
            "unavailable",
        ),
        ({"cost_usd": None, "estimated_cost_usd": None, "usage_records": 0}, "none"),
    ):
        assert _cost_fields(cum, {"cost_usd": None})["cost_source"] == src

    sess = _session_item(
        _SessionRow("u", "s", ts, ts),
        [est_ev],
        is_current=True,
        retained_session_ids=[],
    )
    assert sess["estimated_cost_usd"] == 0.3
    assert _trace_matches({"trace_id": "t"}, "") is True
    assert _trace_groups([{"trace_id": ""}]) == []
    assert _trace_summary([{"trace_id": "m", "attributes": None}])["duration_ms"] == 0.0
    assert _trace_latency_stats([]) == {"average": 0.0, "p95": 0.0, "max": 0.0}
    assert _log_item({"level": 10, "message": "numeric"})["message"] == "numeric"


def test_stats_warnings_timestamp_failures_and_message_edges(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    err_ev = _EventRow("e", "u", "s", "", 3.0, {"error": "x"})
    assert _event_is_error(err_ev) and _event_usage(err_ev) == (0, 0, 0)
    assert _event_stats([err_ev])["latency_ms"]["max"] == 0.0
    assert _scan_warning(_JsonlScan((), 0, 1, 1), missing="m")
    assert _scan_warning(_JsonlScan((), 10_000, 0, 0), missing="m")
    assert _scan_warning(_JsonlScan((), 1, 0, 0, truncated=True), missing="m")
    assert (clamp_limit(cast(Any, "bad")), clamp_offset(cast(Any, "bad"))) == (50, 0)
    assert _activity_series(
        [_EventRow("a", "u", "s", "", 3.0, {}), _EventRow("b", "u", "s", "", 5.0, {})],
        since=4.0,
        until=6.0,
        window="1w",
    )
    assert _activity_series([], since=None, until=2.0, window="all")

    class BrokenDT(datetime):
        def timestamp(self) -> float:
            raise OSError("damaged")

        @classmethod
        def fromisoformat(cls, _v: str) -> BrokenDT:
            return cls(2026, 1, 1)

        @classmethod
        def fromtimestamp(cls, _t: float, tz: tzinfo | None = None) -> BrokenDT:
            raise OSError("damaged")

    assert _parse_timestamp(BrokenDT(2026, 1, 1)) is None
    assert _normalize_epoch_seconds(cast(Any, object())) is None
    monkeypatch.setattr("blacki.surfaces.dashboard.data.datetime", BrokenDT)
    assert _parse_timestamp("2026-01-01T00:00:00Z") is None
    assert _iso_timestamp(0) is None
    monkeypatch.undo()

    edge = _EventRow(
        "e",
        "u",
        "s",
        "i",
        4.0,
        {
            "content": {
                "parts": [
                    4,
                    {"unknown": True},
                    {"function_call": {}},
                    {"function_response": {}},
                    {"function_call": {"name": 1}},
                    {"function_response": {"name": 1}},
                    {
                        "function_response": {
                            "name": "f",
                            "response": {"status": "failed"},
                        }
                    },
                    {"function_response": {"name": "t", "response": {"error": 1}}},
                ]
            }
        },
    )
    assert _event_messages(edge)[-1]["status"] == "error"
    att = _attachment_item({"inlineData": "opaque"}, event=edge, index=0)
    assert att is not None and att["mime_type"] == "unknown"
    assert (
        _event_stats(
            [
                _EventRow("1", "u", "s", "r", 1.0, {}),
                _EventRow("2", "u", "s", "r", 2.0, {}),
            ]
        )["latency_ms"]["max"]
        == 1000.0
    )


def test_bounded_jsonl_iterator_rotation_and_snapshot_edges(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    over = b"x" * (1024 * 1024 + 1)
    payload = over + b"y" * (128 * 1024) + b'\n{"ok": true}\n'
    assert list(
        _iter_raw_jsonl_lines(BytesIO(payload), remaining_bytes=len(payload))
    ) == [
        (b"", True),
        (b'{"ok": true}', False),
    ]
    assert list(_iter_raw_jsonl_lines(BytesIO(over), remaining_bytes=len(over))) == [
        (b"", True)
    ]
    assert list(_iter_raw_jsonl_lines(BytesIO(b'{"x": 1}'), remaining_bytes=8)) == [
        (b'{"x": 1}', False)
    ]

    p = tmp_path / "scalar.jsonl"
    p.write_text("[]\n{}\n", encoding="utf-8")
    assert (_scan_jsonl_sync(p).accepted, _scan_jsonl_sync(p).invalid) == (1, 1)

    capped = tmp_path / "capped.jsonl"
    capped.write_text(
        "".join(json.dumps({"index": i}) + "\n" for i in range(10_001)),
        encoding="utf-8",
    )
    cscan = _scan_jsonl_sync(capped)
    assert (cscan.accepted, cscan.records[0]["index"], cscan.records[-1]["index"]) == (
        10_000,
        1,
        10_000,
    )

    tail = tmp_path / "tail.jsonl"
    tail.write_text(
        "".join(json.dumps({"i": i}) + "\n" for i in range(5)), encoding="utf-8"
    )
    assert _scan_jsonl_sync(tail).truncated is False
    tscan = _scan_jsonl_sync(tail, max_tail_bytes=25)
    assert tscan.truncated is True and tscan.records[-1]["i"] == 4
    no_nl = tmp_path / "no-nl.jsonl"
    no_nl.write_bytes(b"x" * 40)
    assert _scan_jsonl_sync(no_nl, max_tail_bytes=25).truncated is True

    # Rotation race dedup.
    active, backup = tmp_path / "telemetry.log", tmp_path / "telemetry.log.1"
    active.write_text('{"message": "once"}\n')
    orig_open = Path.open

    def rotate_on_backup(self: Path, *args: Any, **kwargs: Any) -> Any:
        if self == backup:
            active.replace(backup)
        return orig_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", rotate_on_backup)
    assert _scan_jsonl_sync(active).records == ({"message": "once"},)
    monkeypatch.undo()

    # Snapshot schema/row/OS edges.
    empty = tmp_path / "empty.db"
    sqlite3.connect(empty).close()
    assert _load_snapshot_sync(empty, "blacki").warnings

    mal = tmp_path / "mal.db"
    with closing(sqlite3.connect(mal)) as conn, conn:
        conn.executescript(
            "CREATE TABLE sessions (user_id TEXT); CREATE TABLE events (app_name TEXT);"
        )
    assert _load_snapshot_sync(mal, "blacki").warnings

    rows_db = tmp_path / "rows.db"
    with closing(sqlite3.connect(rows_db)) as conn, conn:
        conn.executescript(
            "CREATE TABLE sessions"
            " (app_name TEXT, user_id, id, create_time, update_time);"
            "CREATE TABLE events (app_name TEXT, user_id, session_id, id, timestamp);"
            "INSERT INTO sessions VALUES"
            " ('blacki',4,5,NULL,NULL),('blacki','u','s-v1',NULL,NULL);"
            "INSERT INTO events VALUES"
            " ('blacki',4,5,NULL,NULL),('blacki','u','s-v1',NULL,4.0);"
        )
    snap = _load_snapshot_sync(rows_db, "blacki")
    assert len(snap.sessions) == 1 and snap.events[0].event_id == ""

    with closing(sqlite3.connect(":memory:")) as mem:
        assert (
            _select_table_rows(
                mem, table="sessions", columns=set(), where="1=1", parameters=()
            )
            == []
        )

    monkeypatch.setattr(
        "blacki.surfaces.dashboard.data.sqlite3.connect",
        lambda *_a, **_kw: (_ for _ in ()).throw(sqlite3.OperationalError("hidden")),
    )
    assert _load_snapshot_sync(rows_db, "blacki").warnings
    monkeypatch.undo()

    monkeypatch.setattr(
        Path, "is_file", lambda _p: (_ for _ in ()).throw(OSError("hidden"))
    )
    assert _load_snapshot_sync(tmp_path / "broken.db", "blacki").warnings


@pytest.mark.parametrize("tail_bytes", [4, 32])
def test_jsonl_scan_handles_truncation_during_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tail_bytes: int
) -> None:
    path = tmp_path / "telemetry.log"
    path.write_text('{"message": "old"}\n')
    orig_fstat = os.fstat

    def truncate_after_stat(fd: int) -> os.stat_result:
        snap = orig_fstat(fd)
        path.write_text("")
        return snap

    monkeypatch.setattr("blacki.surfaces.dashboard.data.os.fstat", truncate_after_stat)
    scan = _scan_jsonl_sync(path, max_tail_bytes=tail_bytes)
    assert not scan.unavailable and scan.records == ()
    assert scan.truncated is (tail_bytes == 4)
