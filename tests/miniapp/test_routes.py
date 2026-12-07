from __future__ import annotations

from collections.abc import Iterator
from typing import Any
from unittest.mock import create_autospec, patch

import pytest
from httpx import ASGITransport, AsyncClient

from blacki.surfaces.miniapp.config import MiniAppConfig
from blacki.surfaces.miniapp.routes import (
    _CSP,
    _asset,
    _is_strict_loopback,
    create_miniapp_app,
)
from blacki.surfaces.miniapp.service import MiniAppService, hooks
from blacki.surfaces.miniapp.sources import MiniAppUser

from .conftest import make_init_data


async def _allow_user(user_id: int) -> bool:
    return True


def _auth(allowed: bool) -> Any:
    return create_autospec(_allow_user, spec_set=True, return_value=allowed)


@pytest.fixture(autouse=True)
def restore_authorizer() -> Iterator[None]:
    original = hooks.authorize
    yield
    hooks.authorize = original


def _client(
    config: MiniAppConfig,
    *,
    with_bot: bool = True,
    client_ip: str = "127.0.0.1",
    base_url: str = "http://localhost:8090",
) -> AsyncClient:
    app = create_miniapp_app(config, bot_token="123456:ABC-DEF" if with_bot else None)
    return AsyncClient(
        transport=ASGITransport(app=app, client=(client_ip, 12345)), base_url=base_url
    )


@pytest.fixture
def config() -> MiniAppConfig:
    return MiniAppConfig(
        dev_telegram_user_id=12345,
        allow_dev_sign_in=True,
        session_ttl_seconds=3600,
        init_data_max_age_seconds=86400,
    )


@pytest.mark.parametrize(
    "name", ["", "/etc/passwd", "static/../secret", "a//b", "nonexistent_abc.txt"]
)
def test_asset_missing_and_traversal(name: str) -> None:
    assert _asset(name).status_code == 404


def test_asset_loading_variants() -> None:
    res_index = _asset("index.html")
    assert res_index.status_code == 200
    assert res_index.media_type and "text/html" in res_index.media_type
    assert res_index.headers["Content-Security-Policy"] == _CSP

    with patch("importlib.resources.files") as mf:
        f = mf.return_value.joinpath.return_value
        f.is_file.side_effect = OSError("Read failed")
        assert _asset("index.html").status_code == 404

        f.is_file.side_effect = None
        f.is_file.return_value = True
        f.read_bytes.return_value = b"console.log('hi')"
        res_js = _asset("app.js")
        assert res_js.status_code == 200 and res_js.media_type
        assert (
            "javascript" in res_js.media_type and "charset=utf-8" in res_js.media_type
        )

        f.read_bytes.return_value = b"\x89PNG\r\n\x1a\n"
        res_png = _asset("icon.png")
        assert (res_png.status_code, res_png.media_type) == (200, "image/png")


@pytest.mark.parametrize(
    ("client", "headers", "expected"),
    [
        (None, {"host": "localhost:8090"}, False),
        (("192.168.1.1", 1), {"host": "localhost"}, False),
        (("127.0.0.1", 1), {"host": "example.com"}, False),
        (("127.0.0.1", 1), {"host": "localhost", "x-forwarded-for": "1.2.3.4"}, False),
        (("127.0.0.1", 1), {"host": "localhost:8090"}, True),
        (("::1", 1), {"host": "[::1]:8090"}, True),
    ],
)
def test_is_strict_loopback(
    client: tuple[str, int] | None, headers: dict[str, str], expected: bool
) -> None:
    req: Any = type(
        "Req", (), {"scope": {"client": client} if client else {}, "headers": headers}
    )()  # noqa: E501
    assert _is_strict_loopback(req) is expected


async def test_routes_static_and_root(config: MiniAppConfig) -> None:
    async with _client(config) as client:
        r_root = await client.get("/", follow_redirects=False)
        assert (r_root.status_code, r_root.headers["location"]) == (307, "/miniapp/")
        for path in ("/miniapp", "/miniapp/", "/miniapp/static/index.html"):
            assert (await client.get(path)).status_code == 200


async def test_session_dev_and_telegram(config: MiniAppConfig) -> None:
    async with _client(config) as client:
        hooks.authorize = _auth(True)
        r_dev = await client.post("/miniapp/api/session", json={"dev": True})
        assert r_dev.status_code == 200 and r_dev.json()["dev"] is True

        async with _client(MiniAppConfig(dev_telegram_user_id=None)) as c_off:
            assert (
                await c_off.post("/miniapp/api/session", json={"dev": True})
            ).status_code == 403  # noqa: E501
        async with _client(config, with_bot=False) as c_nobot:
            assert (
                await c_nobot.post("/miniapp/api/session", json={"init_data": "x"})
            ).status_code == 503  # noqa: E501

        assert (
            await client.post("/miniapp/api/session", json={"init_data": "bad"})
        ).status_code == 401  # noqa: E501
        valid = make_init_data(999, "123456:ABC-DEF")
        hooks.authorize = _auth(False)
        assert (
            await client.post("/miniapp/api/session", json={"init_data": valid})
        ).status_code == 403  # noqa: E501
        hooks.authorize = _auth(True)
        r_ok = await client.post("/miniapp/api/session", json={"init_data": valid})
        assert r_ok.status_code == 200 and r_ok.json()["dev"] is False


@pytest.mark.parametrize(
    ("client_ip", "host", "extra_headers"),
    [
        ("203.0.113.9", "localhost:8090", {}),
        ("127.0.0.1", "miniapp.example.com", {}),
        ("127.0.0.1", "localhost:8090", {"x-forwarded-for": "203.0.113.9"}),
    ],
)
async def test_dev_sign_in_refused_for_remote_or_proxied(
    config: MiniAppConfig, client_ip: str, host: str, extra_headers: dict[str, str]
) -> None:
    hooks.authorize = _auth(True)
    async with _client(config, client_ip=client_ip, base_url=f"http://{host}") as c:
        r = await c.post(
            "/miniapp/api/session", json={"dev": True}, headers=extra_headers
        )  # noqa: E501
    assert r.status_code == 403


@pytest.mark.parametrize("authorizer", [None, False], ids=["no-hook", "denied"])
async def test_dev_sign_in_requires_opt_in_and_access(
    config: MiniAppConfig, authorizer: bool | None
) -> None:
    hooks.authorize = None if authorizer is None else _auth(authorizer)
    async with _client(config) as c:
        r = await c.post("/miniapp/api/session", json={"dev": True})
    assert (r.status_code, r.json()) == (403, {"error": "no access"})

    hooks.authorize = _auth(True)
    off = MiniAppConfig(dev_telegram_user_id=12345, allow_dev_sign_in=False)
    async with _client(off) as c_off:
        assert (
            await c_off.post("/miniapp/api/session", json={"dev": True})
        ).status_code == 403  # noqa: E501


async def test_auth_headers_and_revocation(
    config: MiniAppConfig, wired_service: MiniAppService
) -> None:
    async with _client(config) as client:
        assert (await client.get("/miniapp/api/nav")).status_code == 401
        assert (
            await client.get(
                "/miniapp/api/nav", headers={"Authorization": "Bearer bad"}
            )
        ).status_code == 401  # noqa: E501

        hooks.authorize = _auth(True)
        tok = (
            await client.post(
                "/miniapp/api/session",
                json={"init_data": make_init_data(777, "123456:ABC-DEF")},
            )
        ).json()["token"]  # noqa: E501
        hdrs = {"Authorization": f"Bearer {tok}"}
        r_nav = await client.get("/miniapp/api/nav", headers=hdrs)
        assert r_nav.status_code == 200 and "pages" in r_nav.json()

        for hook in (_auth(False), None):
            hooks.authorize = hook
            assert (
                await client.get("/miniapp/api/nav", headers=hdrs)
            ).status_code == 403  # noqa: E501

        hooks.authorize = _auth(True)
        dev_tok = (
            await client.post("/miniapp/api/session", json={"dev": True})
        ).json()["token"]  # noqa: E501
        hooks.authorize = _auth(False)
        assert (
            await client.get(
                "/miniapp/api/nav", headers={"Authorization": f"Bearer {dev_tok}"}
            )
        ).status_code == 403  # noqa: E501


async def test_pages_cards_and_action_endpoints(
    config: MiniAppConfig, wired_service: MiniAppService
) -> None:
    hooks.authorize = _auth(True)
    async with _client(config) as client:
        tok = (await client.post("/miniapp/api/session", json={"dev": True})).json()[
            "token"
        ]  # noqa: E501
        hdrs = {"Authorization": f"Bearer {tok}"}

        for path in (
            f"/miniapp/api/page/{'a' * 41}",
            "/miniapp/api/page/notfound",
            f"/miniapp/api/card/{'a' * 41}",
            "/miniapp/api/card/c_missing",
        ):
            assert (await client.get(path, headers=hdrs)).status_code == 404

        r_today = await client.get("/miniapp/api/page/today", headers=hdrs)
        assert r_today.status_code == 200 and r_today.json()["id"] == "today"

        card_id = (
            await wired_service.tool_write(
                MiniAppUser(12345),
                'card "Sleep Card"\nroot = Page("Sleep Card", [])',
                None,  # noqa: E501
            )
        )["results"][0]["card_id"]
        r_card = await client.get(f"/miniapp/api/card/{card_id}", headers=hdrs)
        assert r_card.status_code == 200 and r_card.json()["title"] == "Sleep Card"

        r_ok = await client.post(
            "/miniapp/api/action",
            headers=hdrs,
            json={"action": "prefs.theme", "args": {"theme": {"mode": "dark"}}},
        )
        assert r_ok.status_code == 200 and r_ok.json()["status"] == "ok"

        r_400 = await client.post(
            "/miniapp/api/action",
            headers=hdrs,
            json={"action": "SaveTarget", "args": {"kind": "bad", "value": 100}},
        )
        assert r_400.status_code == 400 and r_400.json()["status"] == "error"

        with patch.object(
            wired_service,
            "run_action",
            autospec=True,
            side_effect=RuntimeError("Crash"),
        ):
            r_500 = await client.post(
                "/miniapp/api/action",
                headers=hdrs,
                json={"action": "theme.set", "args": {"theme": "light"}},
            )
        assert r_500.status_code == 500 and "reload the page" in r_500.json()["message"]

        with patch(
            "blacki.surfaces.miniapp.routes.get_miniapp_service",
            side_effect=RuntimeError("container unavailable"),
        ):
            for path in ("/miniapp/api/page/today", "/miniapp/api/card/c1"):
                r_unauth = await client.get(path)
                assert r_unauth.status_code == 401
