"""Tests for one-time browser takeover leases."""

import asyncio
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, patch

import pytest
from opensandbox.models.execd import RunCommandOpts

from blacki.features.browser_takeover.config import BrowserTakeoverConfig
from blacki.features.browser_takeover.service import (
    BrowserTakeoverError,
    BrowserTakeoverLease,
    BrowserTakeoverService,
    _origin,
    _websocket_url,
    get_browser_takeover_service,
    reset_browser_takeover_service,
)


class FakeCommands:
    def __init__(
        self, error: object | None = None, raise_on: str | None = None
    ) -> None:
        self.error, self.raise_on = error, raise_on
        self.calls: list[tuple[str, RunCommandOpts]] = []

    async def run(self, command: str, *, opts: RunCommandOpts) -> SimpleNamespace:
        self.calls.append((command, opts))
        if command == self.raise_on:
            raise RuntimeError("sandbox stop failed")
        return SimpleNamespace(error=self.error)


class FakeSandbox:
    def __init__(
        self,
        error: object | None = None,
        raise_on: str | None = None,
        fail_endpoint: bool = False,
    ) -> None:
        self.commands = FakeCommands(error, raise_on=raise_on)
        self._fail_endpoint = fail_endpoint

    async def get_endpoint(self, port: int) -> SimpleNamespace:
        assert port == 9223
        if self._fail_endpoint:
            raise RuntimeError("endpoint lookup failed")
        return SimpleNamespace(
            endpoint="https://sandbox-proxy.test/route",
            headers={"X-Sandbox-Route": "private"},
        )


@pytest.fixture
def config() -> BrowserTakeoverConfig:
    return BrowserTakeoverConfig(
        "https://blacki.example.ts.net/browser-takeover", ttl_seconds=60
    )


@pytest.fixture
def state() -> dict[str, str]:
    return {
        "telegram_chat_type": "private",
        "telegram_chat_id": "42",
        "temp:telegram_sender_user_id": "42",
    }


async def _create(
    service: BrowserTakeoverService,
    state: dict[str, str],
    sandbox: FakeSandbox | None = None,
) -> tuple[BrowserTakeoverLease, FakeSandbox]:
    sandbox = sandbox or FakeSandbox()
    manager = SimpleNamespace(
        get_or_create_sandbox=AsyncMock(
            return_value={"sandbox": sandbox, "error": None}
        )
    )
    with patch(
        "blacki.features.browser_takeover.service.get_sandbox_manager",
        return_value=manager,
    ):
        lease = await service.create(
            login_url="https://accounts.example.test/login", state=state
        )
    return lease, sandbox


async def test_create_redeem_complete_wait_and_close(
    config: BrowserTakeoverConfig, state: dict[str, str]
) -> None:
    service = BrowserTakeoverService(config)
    lease, sandbox = await _create(service, state)
    link_token = lease.takeover_url.rsplit("#", 1)[1]

    command, opts = sandbox.commands.calls[0]
    assert "accounts.example.test" not in command and opts.envs is not None
    assert opts.envs["BLACKI_BROWSER_TAKEOVER_URL"].endswith("/login")
    assert lease.takeover_url.startswith(config.public_url + "#")

    browser_token = await service.redeem(link_token)
    assert browser_token is not None
    assert await service.redeem("") is None
    assert await service.redeem(link_token) is None
    assert await service.redeem(cast(str, 123)) is None
    assert await service.redeem("x" * 257) is None
    assert await service.authorize(None) is None
    session = await service.authorize(browser_token)
    assert session is not None
    assert (
        session.upstream_url,
        session.upstream_headers,
        session.expected_origin,
    ) == (
        "wss://sandbox-proxy.test/route",
        {"X-Sandbox-Route": "private"},
        "https://accounts.example.test",
    )
    assert await service.complete(browser_token) is True
    assert await service.wait(lease) is True

    await service.close(lease)
    await service.close(lease)
    assert sandbox.commands.calls[-1][0] == "agent-browser stream disable"
    assert await service.authorize(browser_token) is None
    assert await service.complete(browser_token) is False
    assert await service.wait(lease) is False


@pytest.mark.parametrize("trigger", ["redeem", "authorize", "replace"])
async def test_expired_session_cleanup_wakes_waiter_and_stops_stream(
    config: BrowserTakeoverConfig,
    state: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    trigger: str,
) -> None:
    now = [100.0]
    monkeypatch.setattr(
        "blacki.features.browser_takeover.service.time.monotonic", lambda: now[0]
    )
    service = BrowserTakeoverService(config)
    lease, sandbox = await _create(service, state)
    browser_token = (
        await service.redeem(lease.takeover_url.rsplit("#", 1)[1])
        if trigger == "authorize"
        else None
    )
    waiter = asyncio.create_task(service.wait(lease))
    await asyncio.sleep(0)

    now[0] = 10e9
    if trigger == "redeem":
        assert await service.redeem(lease.takeover_url.rsplit("#", 1)[1]) is None
    elif trigger == "authorize":
        assert await service.authorize(browser_token) is None
    else:
        replacement, _ = await _create(service, state)
        await service.close(replacement)
    assert await waiter is False
    assert [c for c, _ in sandbox.commands.calls].count(
        "agent-browser stream disable"
    ) == 1


async def test_wait_timeout_and_close_all_wake_waiter(
    config: BrowserTakeoverConfig,
    state: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = BrowserTakeoverService(config)
    lease, _ = await _create(service, state)
    with monkeypatch.context() as ctx:
        ctx.setattr(
            "blacki.features.browser_takeover.service.time.monotonic", lambda: 10e9
        )
        assert await service.wait(lease) is False
        lease2, _ = await _create(service, state)
    waiter = asyncio.create_task(service.wait(lease2))
    await asyncio.sleep(0)
    await service.close_all()
    assert await waiter is False


@pytest.mark.parametrize(
    "bad_state",
    [
        {},
        {
            "telegram_chat_type": "group",
            "telegram_chat_id": "42",
            "temp:telegram_sender_user_id": "42",
        },
        {
            "telegram_chat_type": "private",
            "telegram_chat_id": "42",
            "temp:telegram_sender_user_id": "7",
        },
    ],
)
async def test_create_requires_matching_private_telegram_identity(
    config: BrowserTakeoverConfig, bad_state: dict[str, str]
) -> None:
    with pytest.raises(BrowserTakeoverError):
        await BrowserTakeoverService(config).create(
            login_url="https://example.test/login", state=bad_state
        )


@pytest.mark.parametrize(
    "url",
    [
        "http://example.test/login",
        "not-a-url",
        "https://user:pass@example.test",
        "https://example.test:bad/login",
    ],
)
async def test_create_rejects_unsafe_login_url(
    config: BrowserTakeoverConfig, state: dict[str, str], url: str
) -> None:
    with pytest.raises(BrowserTakeoverError):
        await BrowserTakeoverService(config).create(login_url=url, state=state)


@pytest.mark.parametrize(
    ("manager_result", "exc_type", "match"),
    [
        (
            {"sandbox": None, "error": "unavailable"},
            BrowserTakeoverError,
            "unavailable",
        ),
        (RuntimeError("sandbox failed"), BrowserTakeoverError, "could not start"),
        (asyncio.CancelledError(), asyncio.CancelledError, None),
    ],
)
async def test_create_start_failures_release_owner_reservation(
    config: BrowserTakeoverConfig,
    state: dict[str, str],
    manager_result: Any,
    exc_type: type[BaseException],
    match: str | None,
) -> None:
    service = BrowserTakeoverService(config)
    mock_fn = (
        AsyncMock(side_effect=manager_result)
        if isinstance(manager_result, BaseException)
        else AsyncMock(return_value=manager_result)
    )
    with (
        patch(
            "blacki.features.browser_takeover.service.get_sandbox_manager",
            return_value=SimpleNamespace(get_or_create_sandbox=mock_fn),
        ),
        pytest.raises(exc_type, match=match),
    ):
        await service.create(login_url="https://example.test/login", state=state)
    lease, _ = await _create(service, state)
    await service.close(lease)


async def test_create_handles_command_and_endpoint_failures(
    config: BrowserTakeoverConfig, state: dict[str, str]
) -> None:
    service = BrowserTakeoverService(config)
    with pytest.raises(BrowserTakeoverError, match="could not start"):
        await _create(service, state, FakeSandbox(error=object()))

    sandbox = FakeSandbox(fail_endpoint=True)
    with pytest.raises(BrowserTakeoverError, match="could not start"):
        await _create(service, state, sandbox)
    assert [c for c, _ in sandbox.commands.calls] == [
        'agent-browser open "$BLACKI_BROWSER_TAKEOVER_URL" && '
        'agent-browser stream enable --port "$BLACKI_BROWSER_STREAM_PORT"',
        "agent-browser stream disable",
    ]


async def test_only_one_takeover_can_start_or_run_per_conversation(
    config: BrowserTakeoverConfig, state: dict[str, str]
) -> None:
    service = BrowserTakeoverService(config)
    started, release = asyncio.Event(), asyncio.Event()
    sandbox = FakeSandbox()

    async def get_or_create_sandbox(_state: Any) -> dict[str, Any]:
        started.set()
        await release.wait()
        return {"sandbox": sandbox, "error": None}

    with patch(
        "blacki.features.browser_takeover.service.get_sandbox_manager",
        return_value=SimpleNamespace(get_or_create_sandbox=get_or_create_sandbox),
    ):
        first = asyncio.create_task(
            service.create(login_url="https://example.test/login", state=state)
        )
        await started.wait()
        with pytest.raises(BrowserTakeoverError, match="already starting"):
            await service.create(login_url="https://example.test/login", state=state)
        release.set()
        lease = await first

    with pytest.raises(BrowserTakeoverError, match="already active"):
        await _create(service, state)
    await service.close(lease)


async def test_close_and_close_all_deduplicate_sandboxes_and_swallow_errors(
    config: BrowserTakeoverConfig, state: dict[str, str]
) -> None:
    service = BrowserTakeoverService(config)
    sandbox = FakeSandbox(raise_on="agent-browser stream disable")
    lease, _ = await _create(service, state, sandbox)
    await service.close(lease)

    other_state = {
        **state,
        "telegram_chat_id": "43",
        "temp:telegram_sender_user_id": "43",
    }
    await _create(service, state, sandbox)
    await _create(service, other_state, sandbox)
    await service.close_all()
    assert [
        c for c, _ in sandbox.commands.calls if c == "agent-browser stream disable"
    ] == [
        "agent-browser stream disable",
        "agent-browser stream disable",
    ]


def test_url_and_origin_helpers() -> None:
    assert _websocket_url("sandbox:9223") == "ws://sandbox:9223"
    assert _websocket_url("http://sandbox/route") == "ws://sandbox/route"
    assert _websocket_url("wss://sandbox/route") == "wss://sandbox/route"
    assert _origin("https://[::1]/login") == "https://[::1]"
    with pytest.raises(BrowserTakeoverError, match="valid login host"):
        _origin("https://:443/login")


async def test_process_service_lifecycle(monkeypatch: pytest.MonkeyPatch) -> None:
    await reset_browser_takeover_service()
    monkeypatch.delenv("BROWSER_TAKEOVER_PUBLIC_URL", raising=False)
    assert get_browser_takeover_service() is None
    monkeypatch.setenv(
        "BROWSER_TAKEOVER_PUBLIC_URL", "https://blacki.example.ts.net/browser-takeover"
    )
    first = get_browser_takeover_service()
    assert first is not None and get_browser_takeover_service() is first
    await reset_browser_takeover_service()
