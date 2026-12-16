"""HTTP surface of the Mini App, served as its own small FastAPI app.

It runs on ``MINIAPP_PORT`` (default 8090), separate from the main server, so
exposing it to Telegram through a tunnel exposes only ``/miniapp``.
"""

from __future__ import annotations

import gzip
import hashlib
import logging
import mimetypes
import sqlite3
from collections.abc import Mapping
from importlib import resources
from pathlib import PurePosixPath
from typing import Any

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, RedirectResponse, Response
from pydantic import BaseModel, Field

from .auth import InitDataError, SessionStore, verify_init_data
from .config import LOOPBACK_HOSTS, MiniAppConfig
from .control import ControlChange, change_control, control_snapshot
from .freshness import data_sources
from .service import ActionError, get_miniapp_service, hooks
from .sources import MiniAppUser

logger = logging.getLogger(__name__)

_CSP = (
    "default-src 'none'; base-uri 'none'; form-action 'none'; object-src 'none'; "
    "script-src 'self' https://telegram.org; style-src 'self'; img-src 'self' data:; "
    "font-src 'self'; connect-src 'self'; manifest-src 'self'; "
    "frame-ancestors 'self' https://web.telegram.org https://*.telegram.org"
)
_HEADERS: Mapping[str, str] = {
    "Content-Security-Policy": _CSP,
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-store",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
    "Cross-Origin-Resource-Policy": "same-origin",
}
_PROXY_HEADERS = frozenset(
    [
        "x-forwarded-for",
        "x-forwarded-host",
        "x-forwarded-proto",
        "forwarded",
        "x-real-ip",
        "cf-connecting-ip",
        "true-client-ip",
        "tailscale-user-login",
        "tailscale-user-name",
    ]
)
_ASSETS = (
    "app.js",
    "control.js",
    "render.js",
    "expr.js",
    "theme.js",
    "styles.css",
    "themes.css",
)


class SessionRequest(BaseModel):
    init_data: str = Field(default="", max_length=4096)
    dev: bool = False
    initial: str | None = Field(
        default=None,
        pattern=r"^(control|page/[a-z][a-z0-9-]{1,31}|card/[A-Za-z0-9_-]{1,40})$",
    )


class ActionRequest(BaseModel):
    action: str = Field(max_length=40)
    page: str = Field(default="", max_length=40)
    card: str = Field(default="", max_length=40)
    args: dict[str, Any] = Field(default_factory=dict)


def _secure(response: Response) -> Response:
    response.headers.update(_HEADERS)
    return response


def _json(payload: Any, status: int = 200) -> Response:
    return _secure(JSONResponse(payload, status_code=status))


def _bundle() -> tuple[str, dict[str, tuple[bytes, bytes]]]:
    """One version directory keeps all relative module imports in lockstep."""
    folder = resources.files("blacki.surfaces.miniapp").joinpath("static")
    digest = hashlib.sha256()
    assets = {}
    for name in _ASSETS:
        body = folder.joinpath(name).read_bytes()
        digest.update(name.encode() + hashlib.sha256(body).digest())
        assets[name] = (body, gzip.compress(body, compresslevel=6, mtime=0))
    version = digest.hexdigest()[:24]
    return version, {f"{version}/{name}": data for name, data in assets.items()}


def _asset(name: str, version: str = "") -> Response:
    path = PurePosixPath(name)
    if not name or path.is_absolute() or any(p in {"", ".", ".."} for p in path.parts):
        return _json({"error": "not found"}, 404)
    file = resources.files("blacki.surfaces.miniapp").joinpath("static", *path.parts)
    try:
        if not file.is_file():
            return _json({"error": "not found"}, 404)
        body = file.read_bytes()
    except OSError:
        return _json({"error": "not found"}, 404)
    if version:
        body = body.replace(b"/miniapp/static/", f"/miniapp/static/{version}/".encode())
    return _file_response(name, body)


def _file_response(name: str, body: bytes) -> Response:
    media = mimetypes.guess_type(name)[0] or "application/octet-stream"
    if media.startswith("text/") or media == "application/javascript":
        media += "; charset=utf-8"
    return _secure(Response(body, media_type=media))


async def _authorized(user_id: int) -> bool:
    return hooks.authorize is not None and await hooks.authorize(user_id)


def _is_strict_loopback(request: Request) -> bool:
    """True only for a direct local request that no proxy or tunnel touched."""
    client = request.scope.get("client")
    host = (request.headers.get("host") or "").rsplit(":", 1)[0].strip("[]")
    return bool(
        client
        and client[0] in LOOPBACK_HOSTS
        and host in LOOPBACK_HOSTS
        and not any(h in request.headers for h in _PROXY_HEADERS)
    )


def create_miniapp_app(config: MiniAppConfig, bot_token: str | None) -> FastAPI:
    """Build the standalone Mini App web app."""
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    sessions = SessionStore(config.session_ttl_seconds)
    version, bundle = _bundle()

    async def current_user(authorization: str | None) -> MiniAppUser:
        token = (authorization or "").removeprefix("Bearer ").strip()
        if (user_id := sessions.resolve(token)) is None:
            raise HTTPException(401, "sign in again")
        if not await _authorized(user_id):
            raise HTTPException(403, "no access")
        return MiniAppUser(user_id)

    async def load_item(
        user: MiniAppUser, kind: str, ident: str, *, initial: bool = False
    ) -> dict[str, Any]:
        if kind == "control":
            if not hooks.control_bot_id:
                raise HTTPException(503, "Agent controls are unavailable")
            try:
                return await control_snapshot(
                    get_miniapp_service().container, user, hooks.control_bot_id
                )
            except sqlite3.Error as exc:
                raise HTTPException(503, "Could not load agent activity") from exc
        missing_msg = (
            "page not found" if kind == "page" else "card not found or expired"
        )
        if len(ident) > 40:
            raise HTTPException(404, missing_msg)
        svc = get_miniapp_service()
        try:
            if kind == "card":
                return await svc.load_card(user, ident)
            if initial:
                return await svc.load_initial(user, ident)
            return await svc.load(user, ident)
        except LookupError as exc:
            raise HTTPException(404, missing_msg) from exc

    async def navigation(user: MiniAppUser) -> dict[str, Any]:
        svc = get_miniapp_service()
        prefs = {
            "theme": await svc.store.get_pref(user.chat_user_id, "theme"),
            "targets": await svc.store.get_pref(user.chat_user_id, "targets") or {},
        }
        return {"pages": await svc.nav(user), "prefs": prefs}

    @app.exception_handler(HTTPException)
    async def _http_error(_: Request, exc: HTTPException) -> Response:
        return _json({"error": exc.detail}, exc.status_code)

    @app.get("/", include_in_schema=False)
    async def root() -> Response:
        return RedirectResponse("/miniapp/", status_code=307)

    @app.get("/miniapp", include_in_schema=False)
    @app.get("/miniapp/", include_in_schema=False)
    async def page() -> Response:
        return _asset("index.html", version)

    @app.get("/miniapp/static/{name:path}", include_in_schema=False)
    async def static(name: str, request: Request) -> Response:
        # Only exact, versioned public asset paths are cacheable. The shell,
        # legacy URLs, launch data, access tokens and user data stay no-store.
        if name not in bundle:
            return _asset(name, version if name == "index.html" else "")
        body, packed = bundle[name]
        encodings = request.headers.get("accept-encoding", "").lower().split(",")
        compress = any(value.strip() == "gzip" for value in encodings)
        response = _file_response(name, packed if compress else body)
        response.headers["Cache-Control"] = "public, max-age=31536000, immutable"
        response.headers["Vary"] = "Accept-Encoding"
        if compress:
            response.headers["Content-Encoding"] = "gzip"
        return response

    @app.post("/miniapp/api/session")
    async def session(body: SessionRequest, request: Request) -> Response:
        if body.dev:
            if not config.dev_shortcut_enabled or not _is_strict_loopback(request):
                raise HTTPException(403, "the local test sign-in is off")
            user_id, denied = int(config.dev_telegram_user_id or 0), "no access"
        else:
            if not bot_token:
                raise HTTPException(503, "Telegram isn't configured")
            try:
                user_id = verify_init_data(
                    body.init_data,
                    bot_token,
                    max_age_seconds=config.init_data_max_age_seconds,
                )
            except InitDataError as exc:
                raise HTTPException(401, str(exc)) from exc
            denied = "this Telegram account doesn't have access to Blacki"
        if not await _authorized(user_id):
            raise HTTPException(403, denied)
        if body.dev:
            logger.warning("Mini App local test sign-in used for a configured user")
        result: dict[str, Any] = {"token": sessions.issue(user_id), "dev": body.dev}
        if body.initial:
            # Telegram's signed identity is the only source of the owner.
            user = MiniAppUser(user_id)
            result["nav"] = await navigation(user)
            kind, _, ident = body.initial.partition("/")
            try:
                result["item"] = await load_item(user, kind, ident, initial=True)
            except HTTPException as exc:
                # A stale link should still leave the user able to navigate.
                result["error"] = exc.detail
            # An archive read can outlast the session or an access grant.
            await current_user(result["token"])
        return _json(result)

    @app.get("/miniapp/api/nav")
    async def nav(authorization: str | None = Header(default=None)) -> Response:
        return _json(await navigation(await current_user(authorization)))

    @app.get("/miniapp/api/control")
    async def control(authorization: str | None = Header(default=None)) -> Response:
        item = await load_item(await current_user(authorization), "control", "")
        await current_user(authorization)
        return _json(item)

    @app.post("/miniapp/api/control")
    async def change(
        body: ControlChange, authorization: str | None = Header(default=None)
    ) -> Response:
        user = await current_user(authorization)
        if not hooks.control_bot_id:
            raise HTTPException(503, "Agent controls are unavailable")
        try:
            changed = await change_control(
                get_miniapp_service().container, user, hooks.control_bot_id, body
            )
        except sqlite3.Error as exc:
            raise HTTPException(503, "Refresh activity to check the change") from exc
        if not changed:
            raise HTTPException(
                409,
                "Could not safely apply the change. Refresh activity and try again.",
            )
        return _json({"status": "ok"})

    @app.get("/miniapp/api/page/{page_id}")
    async def load_page(
        page_id: str, authorization: str | None = Header(default=None)
    ) -> Response:
        item = await load_item(await current_user(authorization), "page", page_id)
        await current_user(authorization)
        return _json(item)

    @app.get("/miniapp/api/card/{card_id}")
    async def load_card(
        card_id: str, authorization: str | None = Header(default=None)
    ) -> Response:
        item = await load_item(await current_user(authorization), "card", card_id)
        await current_user(authorization)
        return _json(item)

    @app.get("/miniapp/api/sources")
    async def sources(authorization: str | None = Header(default=None)) -> Response:
        user = await current_user(authorization)
        result = await data_sources(
            get_miniapp_service().container, user, hooks.source_settings
        )
        await current_user(authorization)
        return _json(result)

    @app.post("/miniapp/api/action")
    async def action(
        body: ActionRequest, authorization: str | None = Header(default=None)
    ) -> Response:
        user = await current_user(authorization)
        try:
            return _json(
                await get_miniapp_service().run_action(user, body.model_dump())
            )  # noqa: E501
        except ActionError as exc:
            return _json({"status": "error", "message": str(exc)}, 400)
        except Exception:
            logger.exception("Mini App action %s failed", body.action)
            msg = "that didn't work; reload the page to see what was saved"
            return _json({"status": "error", "message": msg}, 500)

    return app
