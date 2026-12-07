"""Tests for the private takeover page and WebSocket proxy."""

import asyncio
import json
from collections.abc import Sequence
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect
from websockets.exceptions import ConnectionClosed

from blacki.features.browser_takeover.config import BrowserTakeoverConfig
from blacki.features.browser_takeover.routes import (
    COOKIE_NAME,
    _safe_server_message,
    _valid_client_message,
    create_browser_takeover_router,
)

_ORIGIN = {"origin": "http://127.0.0.1"}


def _client(*, cookie: str | None = None) -> TestClient:
    app = FastAPI()
    app.include_router(create_browser_takeover_router())
    client = TestClient(app)
    if cookie is not None:
        client.cookies.set(COOKIE_NAME, cookie)
    return client


def _service(*, authorized: bool = False) -> SimpleNamespace:
    session = (
        SimpleNamespace(
            upstream_url="wss://sandbox.internal/private",
            upstream_headers={"X-Route": "secret"},
            expected_origin="https://accounts.example.test",
        )
        if authorized
        else None
    )
    return SimpleNamespace(
        config=BrowserTakeoverConfig(
            "http://127.0.0.1/browser-takeover", ttl_seconds=60
        ),
        redeem=AsyncMock(return_value="browser-cookie"),
        complete=AsyncMock(return_value=True),
        authorize=AsyncMock(return_value=session),
    )


class _FakeUpstream:
    def __init__(
        self, messages: Sequence[str | bytes], *, wait_for_send: bool = False
    ) -> None:
        self._messages = list(messages)
        self._wait_for_send = wait_for_send
        self._received = asyncio.Event()
        self.sent: list[str] = []

    async def __aenter__(self) -> "_FakeUpstream":
        return self

    async def __aexit__(self, *_args: object) -> None:
        return None

    def __aiter__(self) -> "_FakeUpstream":
        return self

    async def __anext__(self) -> str | bytes:
        if self._wait_for_send:
            await self._received.wait()
        if not self._messages:
            raise StopAsyncIteration
        return self._messages.pop(0)

    async def send(self, message: str) -> None:
        self.sent.append(message)
        self._received.set()


def test_page_is_hidden_when_disabled_and_serves_controls_when_enabled() -> None:
    with patch(
        "blacki.features.browser_takeover.routes.get_browser_takeover_service",
        return_value=None,
    ):
        assert _client().get("/browser-takeover").status_code == 404

    with patch(
        "blacki.features.browser_takeover.routes._service", return_value=_service()
    ):
        response = _client().get("/browser-takeover")
    assert response.status_code == 200
    for snippet in (
        "Private browser control",
        "Expected site: verifying...",
        "verify this site before typing sensitive data",
        "input_touch",
        "mouseWheel",
    ):
        assert snippet in response.text
    assert response.headers["cache-control"] == "no-store, max-age=0"
    assert response.headers["referrer-policy"] == "no-referrer"
    assert response.headers["x-frame-options"] == "DENY"


def test_redeem_and_complete_enforce_origin_and_cookies() -> None:
    service = _service()
    client = _client(cookie="browser-cookie")
    with patch(
        "blacki.features.browser_takeover.routes._service", return_value=service
    ):
        assert (
            client.post(
                "/browser-takeover/redeem",
                json={"token": "one-time"},
                headers={"origin": "https://attacker.test"},
            ).status_code
            == 404
        )
        redeemed = client.post(
            "/browser-takeover/redeem", json={"token": "one-time"}, headers=_ORIGIN
        )
        assert (
            client.post(
                "/browser-takeover/complete",
                headers={"origin": "https://attacker.test"},
            ).status_code
            == 404
        )
        completed = client.post("/browser-takeover/complete", headers=_ORIGIN)

    assert (redeemed.status_code, redeemed.json()) == (200, {"status": "ready"})
    assert all(
        part in redeemed.headers["set-cookie"]
        for part in (COOKIE_NAME, "HttpOnly", "SameSite=strict")
    )
    service.redeem.assert_awaited_once_with("one-time")
    assert (completed.status_code, completed.json()) == (200, {"status": "complete"})
    assert "Max-Age=0" in completed.headers["set-cookie"]
    service.complete.assert_awaited_once_with("browser-cookie")


@pytest.mark.parametrize(
    ("kwargs", "expect_redeem_called"),
    [
        (
            {
                "content": "not-json",
                "headers": {"content-type": "application/json", **_ORIGIN},
            },
            True,
        ),
        ({"content": "x" * 4097, "headers": _ORIGIN}, False),
        ({"json": {"token": 123}, "headers": _ORIGIN}, True),
    ],
)
def test_redeem_rejects_invalid_payloads(
    kwargs: dict[str, object], expect_redeem_called: bool
) -> None:
    service = _service()
    service.redeem.return_value = None
    with patch(
        "blacki.features.browser_takeover.routes._service", return_value=service
    ):
        response = _client().post("/browser-takeover/redeem", **kwargs)  # type: ignore[arg-type]
    assert response.status_code == 404
    if expect_redeem_called:
        service.redeem.assert_awaited_once_with("")
    else:
        service.redeem.assert_not_awaited()


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (
            '{"type":"input_keyboard","eventType":"keyDown","key":"x","code":"KeyX"}',
            True,
        ),
        ('{"type":"input_keyboard","eventType":"char","text":"a"}', True),
        (
            '{"type":"input_mouse","eventType":"mouseWheel","x":10,"y":20,"deltaY":100}',
            True,
        ),
        ('{"type":"input_mouse","eventType":"mousePressed","x":10,"y":20}', True),
        (
            '{"type":"input_touch","eventType":"touchStart","touchPoints":[{"x":10,"y":20,"id":1}]}',
            True,
        ),
        ('{"type":"input_touch","eventType":"touchEnd","touchPoints":[]}', True),
        ('{"type":"ack","seq":3}', True),
        ('{"type":"config","maxFps":12,"pacing":"ack"}', True),
        ('{"type":"status","connected":true}', False),
        ('{"type":"run_command"}', False),
        (
            '{"type":"input_keyboard","eventType":"keyDown","key":"x","code":"KeyX","command":"rm"}',
            False,
        ),
        ('{"type":"config","maxFps":121}', False),
        ("not-json", False),
        ("x" * (16 * 1024 + 1), False),
    ],
)
def test_client_protocol_allowlist(raw: str, expected: bool) -> None:
    assert _valid_client_message(raw) is expected


@pytest.mark.parametrize(
    "payload",
    [
        {"type": "ack", "seq": 3, "extra": True},
        {"type": "config"},
        {"type": "config", "extra": True},
        {"type": "input_keyboard", "eventType": "unsupported", "key": "x"},
        {"type": "input_keyboard", "eventType": "keyDown", "key": "x", "modifiers": 16},
        {"type": "input_keyboard", "eventType": "char", "text": ""},
        {"type": "input_mouse", "eventType": "unsupported", "x": 1, "y": 1},
        {
            "type": "input_mouse",
            "eventType": "mousePressed",
            "x": 1,
            "y": 1,
            "extra": True,
        },
        {"type": "input_mouse", "eventType": "mousePressed", "x": "bad", "y": 1},
        {
            "type": "input_mouse",
            "eventType": "mousePressed",
            "x": 1,
            "y": 1,
            "modifiers": 16,
        },
        {
            "type": "input_mouse",
            "eventType": "mousePressed",
            "x": 1,
            "y": 1,
            "button": "bad",
        },
        {
            "type": "input_mouse",
            "eventType": "mousePressed",
            "x": 1,
            "y": 1,
            "clickCount": 4,
        },
        {"type": "input_mouse", "eventType": "mouseWheel", "x": 1, "y": 1},
        {"type": "input_touch", "eventType": "touchStart", "touchPoints": [1]},
        {
            "type": "input_touch",
            "eventType": "touchStart",
            "touchPoints": [{"x": 1, "y": 1, "id": 1, "extra": True}],
        },
        {
            "type": "input_touch",
            "eventType": "touchStart",
            "touchPoints": [{"x": "bad", "y": 1}],
        },
        {"type": "input_touch", "eventType": "unsupported", "touchPoints": []},
        {"type": "input_touch", "eventType": "touchStart", "touchPoints": []},
        {"type": "input_touch", "eventType": "touchStart", "touchPoints": "bad"},
        {
            "type": "input_touch",
            "eventType": "touchStart",
            "touchPoints": [{"x": 0, "y": 0}] * 11,
        },
        {"type": "input_touch", "eventType": "touchMove", "touchPoints": []},
        {
            "type": "input_touch",
            "eventType": "touchStart",
            "touchPoints": [],
            "extra": True,
        },
        [],
    ],
)
def test_client_protocol_rejects_malformed_shapes(payload: object) -> None:
    assert _valid_client_message(json.dumps(payload)) is False


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (
            '{"type":"url","url":"https://EXAMPLE.test:443/login?token=secret#step"}',
            {"type": "navigation", "origin": "https://example.test"},
        ),
        (
            '{"type":"url","url":"https://[::1]:443/login"}',
            {"type": "navigation", "origin": "https://[::1]"},
        ),
        (
            '{"type":"frame","seq":7,"data":"abc","metadata":{"deviceWidth":1280,"deviceHeight":720,"evil":"secret"}}',
            {
                "type": "frame",
                "seq": 7,
                "data": "abc",
                "metadata": {"deviceWidth": 1280, "deviceHeight": 720},
            },
        ),
        ('{"type":"frame","seq":-1,"data":"abc"}', {"type": "frame", "data": "abc"}),
        (
            '{"type":"frame","data":"abc","metadata":{"evil":"secret"}}',
            {"type": "frame", "data": "abc"},
        ),
        ('{"type":"status","connected":true}', {"type": "status", "connected": True}),
        ('{"type":"console","text":"password"}', None),
        ('{"type":"tabs","tabs":[]}', None),
        ("[]", None),
        ('{"type":"frame","data":123}', None),
        ('{"type":"status","connected":"yes"}', None),
        ('{"type":"url","url":123}', None),
        ('{"type":"url","url":"https://example.test:bad"}', None),
        ('{"type":"url","url":"ftp://example.test"}', None),
        ("not-json", None),
    ],
)
def test_server_protocol_sanitization(
    raw: str, expected: dict[str, object] | None
) -> None:
    result = _safe_server_message(raw)
    if expected is None:
        assert result is None
    else:
        assert result is not None
        assert "secret" not in result
        assert json.loads(result) == expected


@pytest.mark.parametrize(
    ("enabled", "headers", "expect_authorize"),
    [(True, {}, False), (True, _ORIGIN, True), (False, {}, False)],
)
def test_websocket_rejects_unauthorized_requests(
    enabled: bool, headers: dict[str, str], expect_authorize: bool
) -> None:
    service = _service() if enabled else None
    with (
        patch("blacki.features.browser_takeover.routes._service", return_value=service),
        pytest.raises(WebSocketDisconnect) as caught,
        _client().websocket_connect("/browser-takeover/ws", headers=headers),
    ):
        pass
    assert caught.value.code == 4401
    if expect_authorize and service is not None:
        service.authorize.assert_awaited_once_with(None)


def test_websocket_proxies_sanitized_stream_and_valid_input() -> None:
    service = _service(authorized=True)
    upstream = _FakeUpstream(
        ['{"type":"console","text":"secret"}', '{"type":"status","connected":true}']
    )
    with (
        patch("blacki.features.browser_takeover.routes._service", return_value=service),
        patch(
            "blacki.features.browser_takeover.routes.connect", return_value=upstream
        ) as dial,
        _client(cookie="browser-cookie").websocket_connect(
            "/browser-takeover/ws", headers=_ORIGIN
        ) as ws,
    ):
        assert ws.receive_json() == {
            "type": "takeover_meta",
            "expectedOrigin": "https://accounts.example.test",
        }
        assert ws.receive_text() == '{"type":"status","connected":true}'
    dial.assert_called_once_with(
        "wss://sandbox.internal/private",
        additional_headers={"X-Route": "secret"},
        max_size=8 * 1024 * 1024,
    )
    service.authorize.assert_awaited_once_with("browser-cookie")
    service.complete.assert_not_awaited()

    interactive = _FakeUpstream([b"frame"], wait_for_send=True)
    valid_msg = (
        '{"type":"input_keyboard","eventType":"keyDown","key":"x","code":"KeyX"}'
    )
    with (
        patch("blacki.features.browser_takeover.routes._service", return_value=service),
        patch(
            "blacki.features.browser_takeover.routes.connect", return_value=interactive
        ),
        _client(cookie="browser-cookie").websocket_connect(
            "/browser-takeover/ws", headers=_ORIGIN
        ) as ws,
    ):
        assert ws.receive_json()["type"] == "takeover_meta"
        ws.send_text('{"type":"run_command"}')
        ws.send_text(valid_msg)
        assert ws.receive_bytes() == b"frame"
    assert interactive.sent == [valid_msg]
    service.complete.assert_not_awaited()


@pytest.mark.parametrize(
    ("error", "expect_code"),
    [
        (ConnectionClosed(None, None), None),
        (RuntimeError("upstream unavailable"), 1011),
    ],
)
def test_websocket_handles_upstream_errors(
    error: Exception, expect_code: int | None
) -> None:
    service = _service(authorized=True)
    with (
        patch("blacki.features.browser_takeover.routes._service", return_value=service),
        patch("blacki.features.browser_takeover.routes.connect", side_effect=error),
        _client(cookie="browser-cookie").websocket_connect(
            "/browser-takeover/ws", headers=_ORIGIN
        ) as ws,
    ):
        if expect_code is not None:
            assert ws.receive_json()["type"] == "takeover_meta"
            with pytest.raises(WebSocketDisconnect) as caught:
                ws.receive_text()
            assert caught.value.code == expect_code
    service.complete.assert_not_awaited()
