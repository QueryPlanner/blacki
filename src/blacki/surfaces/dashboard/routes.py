"""FastAPI routes for the private, local observability dashboard."""

from __future__ import annotations

import logging
import mimetypes
import re
from collections.abc import Callable, Mapping
from importlib import resources
from ipaddress import ip_address, ip_network
from pathlib import Path, PurePosixPath
from typing import Any, Protocol, TypeVar
from urllib.parse import urlsplit

from fastapi import APIRouter, Request
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse, Response

from blacki.core.config import ServerEnv
from blacki.core.observability.ledger import default_usage_ledger_path
from blacki.core.observability.setup import TRACE_FILE_NAME, get_log_dir

from .data import DashboardStore
from .models import (
    DEFAULT_PAGE_SIZE,
    MAX_DATABASE_ROWS,
    MAX_PAGE_SIZE,
    MAX_SEARCH_LENGTH,
    JsonObject,
)
from .private_data import DashboardPrivateStore, valid_capture_id

logger = logging.getLogger(__name__)

_DEFAULT_WINDOW = "24h"
_WINDOW_RE = re.compile(r"^(?:all|[1-9][0-9]{0,3}[hdw])$")
_SERVE_HOST_RE = re.compile(r"(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.){2}ts\.net")
_TAILSCALE_NETWORKS = (ip_network("100.64.0.0/10"), ip_network("fd7a:115c:a1e0::/48"))
_ResponseT = TypeVar("_ResponseT", bound=Response)

_SECURITY_HEADERS: Mapping[str, str] = {
    "Cache-Control": "no-store",
    "Content-Security-Policy": (
        "default-src 'self'; script-src 'self'; style-src 'self'; "
        "img-src 'self' data:; font-src 'self'; connect-src 'self'; "
        "frame-src 'none'; frame-ancestors 'none'; object-src 'none'; "
        "base-uri 'self'; form-action 'self'"
    ),
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "X-Frame-Options": "DENY",
}


class _InvalidDashboardQueryError(ValueError):
    """Internal marker for a safe, generic query-validation response."""


class DashboardStoreProtocol(Protocol):
    """Async store surface required by the HTTP route layer."""

    async def get_overview(self, window: str) -> JsonObject | None: ...
    async def list_users(
        self, search: str, limit: int, offset: int
    ) -> JsonObject | None: ...
    async def list_sessions(
        self, user_id: str, limit: int, offset: int
    ) -> JsonObject | None: ...
    async def get_session(self, user_id: str, session_id: str) -> JsonObject | None: ...
    async def list_logs(
        self, level: str | None, search: str, limit: int
    ) -> JsonObject | None: ...
    async def list_traces(
        self, status: str | None, search: str, limit: int
    ) -> JsonObject | None: ...
    async def get_trace(self, trace_id: str) -> JsonObject | None: ...


def _with_security_headers(response: _ResponseT) -> _ResponseT:
    response.headers.update(_SECURITY_HEADERS)
    return response


def _json_response(content: Any, status_code: int = 200) -> JSONResponse:
    return _with_security_headers(
        JSONResponse(content=jsonable_encoder(content), status_code=status_code)
    )


def _error_response(status_code: int, message: str) -> JSONResponse:
    return _json_response({"error": message}, status_code=status_code)


def _invalid_query() -> JSONResponse:
    return _error_response(422, "Invalid dashboard query parameters.")


def _parse_int(raw: str, *, default: int, minimum: int, maximum: int) -> int:
    value = raw.strip() if isinstance(raw, str) else ""
    if not value:
        return default
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise _InvalidDashboardQueryError from exc
    if not minimum <= parsed <= maximum:
        raise _InvalidDashboardQueryError
    return parsed


def _parse_limit(raw: str) -> int:
    return _parse_int(raw, default=DEFAULT_PAGE_SIZE, minimum=1, maximum=MAX_PAGE_SIZE)


def _parse_offset(raw: str) -> int:
    return _parse_int(raw, default=0, minimum=0, maximum=MAX_DATABASE_ROWS)


def _parse_text(
    raw: str | None, *, required: bool = False, max_length: int = MAX_SEARCH_LENGTH
) -> str | None:
    value = raw.strip() if raw is not None else ""
    if not value:
        if required:
            raise _InvalidDashboardQueryError
        return None
    if len(value) > max_length:
        raise _InvalidDashboardQueryError
    return value


def _asset_path(asset_name: str) -> Any:
    """Resolve a dashboard package resource after rejecting traversal."""
    relative = PurePosixPath(asset_name)
    if (
        not asset_name
        or relative.is_absolute()
        or any(part in {"", ".", ".."} for part in relative.parts)
    ):
        raise FileNotFoundError
    if asset_name == "miniapp.css":
        return resources.files("blacki.surfaces.miniapp").joinpath(
            "static", "styles.css"
        )
    pkg = resources.files("blacki.surfaces.dashboard")
    roots = (
        (pkg.joinpath("templates"),)
        if asset_name == "index.html"
        else (pkg.joinpath("static"), pkg)
    )
    for root in roots:
        if (asset := root.joinpath(*relative.parts)).is_file():
            return asset
    raise FileNotFoundError


def _asset_response(asset_name: str) -> Response:
    try:
        body = _asset_path(asset_name).read_bytes()
    except (FileNotFoundError, ModuleNotFoundError, OSError):
        return _error_response(404, "Dashboard resource not found.")
    except Exception:
        logger.exception("Dashboard resource read failed")
        return _error_response(503, "Dashboard resources are unavailable.")
    media_type = mimetypes.guess_type(asset_name)[0] or "application/octet-stream"
    return _with_security_headers(Response(content=body, media_type=media_type))


async def _store_response(
    store: DashboardStoreProtocol | DashboardPrivateStore | None,
    method_name: str,
    *args: object,
) -> JSONResponse:
    if store is None:
        return _error_response(503, "Dashboard data is temporarily unavailable.")
    try:
        result = await getattr(store, method_name)(*args)
    except Exception:
        logger.exception("Dashboard data query failed: %s", method_name)
        return _error_response(503, "Dashboard data is temporarily unavailable.")
    if result is None and method_name in {"get_session", "get_trace"}:
        return _error_response(404, "Dashboard record not found.")
    try:
        return _json_response(result)
    except Exception:
        logger.exception("Dashboard data serialization failed: %s", method_name)
        return _error_response(503, "Dashboard data is temporarily unavailable.")


def _private_dashboard_host(hostname: str) -> bool:
    hostname = hostname.removesuffix(".")
    if hostname == "localhost" or _SERVE_HOST_RE.fullmatch(hostname):
        return True
    try:
        address = ip_address(hostname)
    except ValueError:
        return False
    return address.is_loopback or any(address in net for net in _TAILSCALE_NETWORKS)


def _private_access(request: Request) -> JSONResponse | None:
    if request.headers.get("origin") is not None or request.headers.get(
        "sec-fetch-site"
    ) in {"cross-site", "same-site"}:
        return _error_response(403, "Open this view from the dashboard directly.")
    hosts = request.headers.getlist("host")
    try:
        authority = urlsplit(f"//{hosts[0]}") if len(hosts) == 1 else None
        valid_host = (
            authority is not None
            and authority.username is None
            and not (authority.path or authority.query or authority.fragment)
            and authority.port != 0
            and _private_dashboard_host(authority.hostname or "")
        )
    except ValueError:
        valid_host = False
    if not valid_host:
        return _error_response(
            403, "Open private views from a loopback or Tailscale dashboard URL."
        )
    return None


async def _dispatch(
    store: DashboardStoreProtocol | DashboardPrivateStore | None,
    method_name: str,
    build_args: Callable[[], tuple[object, ...]],
    *,
    request: Request | None = None,
) -> JSONResponse:
    if request is not None and (denial := _private_access(request)) is not None:
        return denial
    try:
        args = build_args()
    except _InvalidDashboardQueryError:
        return _invalid_query()
    return await _store_response(store, method_name, *args)


def create_dashboard_router(
    env: ServerEnv,
    store: DashboardStoreProtocol | None = None,
) -> APIRouter:
    """Create routes backed by the local ADK session and observability files."""
    session_db = Path(env.agent_dir) / ".adk" / "sessions.db"
    tools_db = (
        Path(env.sqlite_path)
        if env.sqlite_path
        else Path(env.agent_dir) / ".adk" / "tools.db"
    )
    dashboard_store: DashboardStoreProtocol | None
    if store is not None:
        dashboard_store = store
    else:
        try:
            dashboard_store = DashboardStore(
                session_db,
                get_log_dir(),
                "blacki",
                tools_db,
                default_usage_ledger_path(env.agent_dir),
            )
        except Exception:
            logger.exception("Dashboard store initialization failed")
            dashboard_store = None

    private_store = DashboardPrivateStore(
        session_db, get_log_dir() / TRACE_FILE_NAME, tools_db.with_name("wiki.db")
    )
    router = APIRouter(prefix="/dashboard", tags=["dashboard"])

    @router.get("")
    @router.get("/", operation_id="dashboard_page_with_slash_dashboard__get")
    async def dashboard_page() -> Response:
        return _asset_response("index.html")

    @router.get("/assets/{asset_name:path}")
    @router.get(
        "/static/{asset_name:path}",
        operation_id="dashboard_static_asset_dashboard_static__asset_name__get",
    )
    async def dashboard_asset(asset_name: str) -> Response:
        return _asset_response(asset_name)

    @router.get("/api/overview")
    async def dashboard_overview(window: str = _DEFAULT_WINDOW) -> JSONResponse:
        def _args() -> tuple[object, ...]:
            value = _parse_text(window, required=True, max_length=16)
            if value is None or _WINDOW_RE.fullmatch(value) is None:
                raise _InvalidDashboardQueryError
            return (value,)

        return await _dispatch(dashboard_store, "get_overview", _args)

    @router.get("/api/users")
    async def dashboard_users(
        search: str | None = None,
        limit: str = str(DEFAULT_PAGE_SIZE),
        offset: str = "0",
    ) -> JSONResponse:
        return await _dispatch(
            dashboard_store,
            "list_users",
            lambda: (_parse_text(search), _parse_limit(limit), _parse_offset(offset)),
        )

    @router.get("/api/sessions")
    async def dashboard_sessions(
        user_id: str | None = None,
        limit: str = str(DEFAULT_PAGE_SIZE),
        offset: str = "0",
    ) -> JSONResponse:
        return await _dispatch(
            dashboard_store,
            "list_sessions",
            lambda: (
                _parse_text(user_id, required=True),
                _parse_limit(limit),
                _parse_offset(offset),
            ),
        )

    @router.get("/api/session")
    async def dashboard_session(
        user_id: str | None = None, session_id: str | None = None
    ) -> JSONResponse:
        return await _dispatch(
            dashboard_store,
            "get_session",
            lambda: (
                _parse_text(user_id, required=True),
                _parse_text(session_id, required=True),
            ),
        )

    @router.get("/api/context")
    async def dashboard_context(
        request: Request,
        user_id: str = "",
        session_id: str = "",
        trace_id: str = "",
        span_id: str = "",
        offset: str = "0",
    ) -> JSONResponse:
        def _args() -> tuple[object, ...]:
            key = None
            if trace_id or span_id:
                if not valid_capture_id(trace_id, span_id):
                    raise _InvalidDashboardQueryError
                key = (trace_id, span_id)
            return (
                _parse_text(user_id, required=True),
                _parse_text(session_id, required=True),
                DEFAULT_PAGE_SIZE,
                _parse_offset(offset),
                key,
            )

        return await _dispatch(private_store, "get_context", _args, request=request)

    @router.get("/api/wiki")
    async def dashboard_wiki(
        request: Request,
        user_id: str = "",
        page: str = "",
        revision: str = "",
        offset: str = "0",
    ) -> JSONResponse:
        def _args() -> tuple[object, ...]:
            selected = (
                _parse_int(page, default=0, minimum=0, maximum=MAX_DATABASE_ROWS)
                if page
                else None
            )
            known_rev = (
                _parse_int(revision, default=0, minimum=0, maximum=2**63 - 1)
                if revision
                else None
            )
            if selected is not None and known_rev is None:
                raise _InvalidDashboardQueryError
            return (
                _parse_text(user_id, required=True),
                selected,
                known_rev,
                _parse_offset(offset),
            )

        return await _dispatch(private_store, "get_wiki", _args, request=request)

    @router.get("/api/logs")
    async def dashboard_logs(
        request: Request,
        level: str | None = None,
        search: str | None = None,
        limit: str = str(DEFAULT_PAGE_SIZE),
    ) -> JSONResponse:
        return await _dispatch(
            dashboard_store,
            "list_logs",
            lambda: (
                _parse_text(level, max_length=32),
                _parse_text(search),
                _parse_limit(limit),
            ),
            request=request,
        )

    @router.get("/api/traces")
    async def dashboard_traces(
        request: Request,
        status: str | None = None,
        search: str | None = None,
        limit: str = str(DEFAULT_PAGE_SIZE),
    ) -> JSONResponse:
        return await _dispatch(
            dashboard_store,
            "list_traces",
            lambda: (
                _parse_text(status, max_length=32),
                _parse_text(search),
                _parse_limit(limit),
            ),
            request=request,
        )

    @router.get("/api/trace")
    async def dashboard_trace(
        request: Request, trace_id: str | None = None
    ) -> JSONResponse:
        return await _dispatch(
            dashboard_store,
            "get_trace",
            lambda: (_parse_text(trace_id, required=True),),
            request=request,
        )

    @router.api_route(
        "/{unknown_path:path}",
        methods=["GET", "HEAD", "OPTIONS"],
        include_in_schema=False,
    )
    async def dashboard_unknown_path(unknown_path: str) -> JSONResponse:
        del unknown_path
        return _error_response(404, "Dashboard resource not found.")

    return router


__all__ = ["create_dashboard_router"]
