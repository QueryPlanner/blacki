"""Contract tests for the private dashboard FastAPI routes."""

from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from blacki.core.config import ServerEnv
from blacki.core.observability.ledger import (
    UsageRecord,
    default_usage_ledger_path,
    read_usage_ledger,
    write_usage_record,
)
from blacki.surfaces.dashboard.routes import create_dashboard_router


class FakeDashboardStore:
    """Small async store boundary used by the route tests."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[Any, ...]]] = []
        self.fail_method: str | None = None

    async def _call(self, name: str, *args: Any) -> dict[str, Any] | None:
        self.calls.append((name, args))
        if name == self.fail_method:
            raise RuntimeError("backend path must not reach the client")
        if name in {"get_session", "get_trace"} and args[-1] == "missing":
            return None
        return {"method": name, "args": list(args)}

    async def get_overview(self, window: str) -> dict[str, Any] | None:
        return await self._call("get_overview", window)

    async def list_users(
        self, search: str, limit: int, offset: int
    ) -> dict[str, Any] | None:
        return await self._call("list_users", search, limit, offset)

    async def list_sessions(
        self, user_id: str | None, limit: int, offset: int
    ) -> dict[str, Any] | None:
        return await self._call("list_sessions", user_id, limit, offset)

    async def get_session(self, user_id: str, session_id: str) -> dict[str, Any] | None:
        return await self._call("get_session", user_id, session_id)

    async def list_logs(
        self, level: str | None, search: str, limit: int
    ) -> dict[str, Any] | None:
        return await self._call("list_logs", level, search, limit)

    async def list_traces(
        self, status: str | None, search: str, limit: int
    ) -> dict[str, Any] | None:
        return await self._call("list_traces", status, search, limit)

    async def get_trace(self, trace_id: str) -> dict[str, Any] | None:
        return await self._call("get_trace", trace_id)


def _env(tmp_path: Path) -> ServerEnv:
    return ServerEnv.model_validate(
        {"AGENT_NAME": "route-test", "AGENT_DIR": str(tmp_path)}
    )


def _client(
    tmp_path: Path,
    store: FakeDashboardStore | None = None,
    *,
    use_default_store: bool = False,
) -> tuple[TestClient, FakeDashboardStore]:
    selected = store or FakeDashboardStore()
    app = FastAPI()
    router = (
        create_dashboard_router(_env(tmp_path))
        if use_default_store
        else create_dashboard_router(_env(tmp_path), selected)
    )
    app.include_router(router)
    return TestClient(app, base_url="http://localhost:8080"), selected


def _assert_headers(response: Any) -> None:
    csp = response.headers["content-security-policy"]
    assert response.headers["cache-control"] == "no-store"
    assert all(
        part in csp
        for part in (
            "script-src 'self'",
            "style-src 'self'",
            "frame-src 'none'",
            "frame-ancestors 'none'",
        )
    )
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["referrer-policy"] == "no-referrer"
    assert response.headers["x-frame-options"] == "DENY"


@pytest.mark.parametrize(
    ("path", "status", "content_type", "snippet"),
    [
        ("/dashboard", 200, "text/html", "Blacki observability"),
        ("/dashboard/", 200, "text/html", "Blacki observability"),
        ("/dashboard/static/dashboard.js", 200, "javascript", ""),
        ("/dashboard/assets/dashboard.css", 200, "text/css", ""),
        ("/dashboard/static/miniapp.css", 200, "text/css", "[data-theme=blacki]"),
        ("/dashboard/static/missing.js", 404, "", ""),
        ("/dashboard/static/", 404, "", ""),
        ("/dashboard/api/not-a-route", 404, "", ""),
    ],
)
def test_page_assets_and_unknown_paths_are_protected(
    tmp_path: Path, path: str, status: int, content_type: str, snippet: str
) -> None:
    client, _ = _client(tmp_path)
    response = client.get(path)
    assert response.status_code == status
    if content_type:
        assert content_type in response.headers["content-type"]
    if snippet:
        assert snippet in response.text
    if status == 404:
        assert "path" not in response.text.lower()
    _assert_headers(response)


def test_resource_and_serialization_failures_are_generic(tmp_path: Path) -> None:
    client, _ = _client(tmp_path, FakeDashboardStore())
    with patch(
        "blacki.surfaces.dashboard.routes._asset_path",
        side_effect=RuntimeError("resource implementation detail"),
    ):
        res = client.get("/dashboard/static/dashboard.js")
    assert (res.status_code, res.json()) == (
        503,
        {"error": "Dashboard resources are unavailable."},
    )
    _assert_headers(res)

    with patch(
        "blacki.surfaces.dashboard.routes.jsonable_encoder",
        side_effect=[
            RuntimeError("serialization detail"),
            {"error": "Dashboard data is temporarily unavailable."},
        ],
    ):
        ser = client.get("/dashboard/api/overview")
    assert (ser.status_code, ser.json()) == (
        503,
        {"error": "Dashboard data is temporarily unavailable."},
    )
    _assert_headers(ser)


def test_api_routes_validate_and_forward_bounded_queries(tmp_path: Path) -> None:
    client, store = _client(tmp_path)
    expected = [
        ("/dashboard/api/overview?window=7d", "get_overview", ("7d",)),
        (
            "/dashboard/api/users?search=alice&limit=12&offset=3",
            "list_users",
            ("alice", 12, 3),
        ),
        (
            "/dashboard/api/sessions?user_id=alice&limit=12&offset=3",
            "list_sessions",
            ("alice", 12, 3),
        ),
        (
            "/dashboard/api/session?user_id=alice&session_id=session-v2",
            "get_session",
            ("alice", "session-v2"),
        ),
        (
            "/dashboard/api/logs?level=error&search=timeout&limit=12",
            "list_logs",
            ("error", "timeout", 12),
        ),
        (
            "/dashboard/api/traces?status=error&search=llm&limit=12",
            "list_traces",
            ("error", "llm", 12),
        ),
        ("/dashboard/api/trace?trace_id=trace-1", "get_trace", ("trace-1",)),
    ]
    for url, method, _args in expected:
        resp = client.get(url)
        assert (resp.status_code, resp.json()["method"]) == (200, method)
        _assert_headers(resp)
    assert store.calls == [(m, a) for _, m, a in expected]

    empty = client.get("/dashboard/api/users?limit=")
    assert (empty.status_code, empty.json()["args"]) == (200, [None, 50, 0])

    for bad_url in (
        "/dashboard/api/users?limit=not-an-integer",
        "/dashboard/api/users?limit=201",
        "/dashboard/api/users?offset=-1",
        "/dashboard/api/overview?window=not-a-window",
        "/dashboard/api/session?user_id=alice",
        "/dashboard/api/sessions?user_id=alice&limit=not-an-integer",
        "/dashboard/api/trace",
        "/dashboard/api/traces?limit=not-an-integer",
        "/dashboard/api/logs?search=" + "x" * 129,
    ):
        resp = client.get(bad_url)
        assert (resp.status_code, resp.json()) == (
            422,
            {"error": "Invalid dashboard query parameters."},
        )
        _assert_headers(resp)


def test_api_routes_shield_store_errors_and_missing_records(tmp_path: Path) -> None:
    store = FakeDashboardStore()
    store.fail_method = "list_logs"
    client, _ = _client(tmp_path, store)

    failed = client.get("/dashboard/api/logs")
    assert (failed.status_code, failed.json()) == (
        503,
        {"error": "Dashboard data is temporarily unavailable."},
    )
    assert "backend path" not in failed.text
    _assert_headers(failed)

    missing = client.get("/dashboard/api/session?user_id=alice&session_id=missing")
    assert (missing.status_code, missing.json()) == (
        404,
        {"error": "Dashboard record not found."},
    )
    _assert_headers(missing)


def test_default_store_wiring_degradation_and_init_failure(tmp_path: Path) -> None:
    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    with (
        patch(
            "blacki.surfaces.dashboard.routes.DashboardStore",
            return_value=FakeDashboardStore(),
        ) as ctor,
        patch("blacki.surfaces.dashboard.routes.get_log_dir", return_value=log_dir),
    ):
        client, _ = _client(tmp_path, use_default_store=True)
    assert client.get("/dashboard/api/overview").status_code == 200
    ctor.assert_called_once_with(
        tmp_path / ".adk" / "sessions.db",
        log_dir,
        "blacki",
        tmp_path / ".adk" / "tools.db",
        tmp_path / ".adk" / "costs.db",
    )

    with patch("blacki.surfaces.dashboard.routes.get_log_dir", return_value=log_dir):
        real_client, _ = _client(tmp_path, use_default_store=True)
    resp = real_client.get("/dashboard/api/overview")
    assert resp.status_code == 200 and resp.json()["degraded"] is True
    assert "temporarily unavailable" in " ".join(resp.json()["warnings"])
    assert str(tmp_path) not in resp.text
    _assert_headers(resp)

    with patch(
        "blacki.surfaces.dashboard.routes.DashboardStore",
        side_effect=OSError("private path"),
    ):
        broken_client, _ = _client(tmp_path, use_default_store=True)
    assert broken_client.get("/dashboard").status_code == 200
    unavail = broken_client.get("/dashboard/api/overview")
    assert unavail.status_code == 503 and "private path" not in unavail.text
    _assert_headers(unavail)


@pytest.mark.parametrize("configured_override", [None, "override.db"])
def test_dashboard_reads_the_writer_ledger_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    configured_override: str | None,
) -> None:
    agent_dir = tmp_path / "agent"
    monkeypatch.setenv("AGENT_DIR", str(agent_dir))
    if configured_override is None:
        monkeypatch.delenv("BLACKI_COST_LEDGER_PATH", raising=False)
    else:
        monkeypatch.setenv(
            "BLACKI_COST_LEDGER_PATH", str(tmp_path / configured_override)
        )
    writer_path = default_usage_ledger_path()
    dashboard_path = default_usage_ledger_path(_env(agent_dir).agent_dir)
    write_usage_record(
        writer_path,
        UsageRecord(
            dedupe_key="dashboard-path",
            observed_at=100.0,
            user_id="user-1",
            session_id="session-1",
            invocation_id="invocation-1",
            model="test-model",
            provider_response_id="response-1",
            input_tokens=2,
            output_tokens=3,
            total_tokens=5,
            cost_usd=0.01,
            upstream_cost_usd=None,
            estimated_cost_usd=None,
            cost_kind="reported",
            cost_source="provider_usage",
        ),
    )
    snap = read_usage_ledger(
        dashboard_path,
        selected_since=0.0,
        selected_until=200.0,
        month_start=0.0,
        now=200.0,
    )
    assert writer_path == dashboard_path
    assert snap.available is True and snap.cumulative.records == 1


def test_dashboard_aliases_preserve_openapi_operation_ids(tmp_path: Path) -> None:
    app = FastAPI()
    app.include_router(create_dashboard_router(_env(tmp_path)))
    paths = app.openapi()["paths"]
    assert (
        paths["/dashboard/"]["get"]["operationId"]
        == "dashboard_page_with_slash_dashboard__get"
    )
    assert (
        paths["/dashboard/static/{asset_name}"]["get"]["operationId"]
        == "dashboard_static_asset_dashboard_static__asset_name__get"
    )
