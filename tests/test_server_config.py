# mypy: disable-error-code="no-untyped-def"
"""Tests for server configuration."""

import asyncio
import contextlib
import json
import socket
import sys
from collections.abc import AsyncIterator, Generator
from pathlib import Path
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock, create_autospec, patch

import aiosqlite
import pytest
from cryptography.fernet import Fernet
from fastapi import FastAPI


def _reload_server() -> Any:
    sys.modules.pop("blacki.server", None)
    import blacki.server as server

    return server


@pytest.fixture
def mock_dependencies() -> Generator[MagicMock]:
    """Mock external dependencies to prevent side effects during import."""
    with (
        patch("google.adk.cli.fast_api.get_fast_api_app") as mock_get_app,
        patch("blacki.core.config.initialize_environment") as mock_init_env,
        patch("blacki.core.observability.setup.configure_otel_resource"),
        patch("blacki.core.observability.setup.setup_logging"),
        patch("blacki.core.observability.setup.setup_tracing"),
    ):
        mock_env = MagicMock(
            session_uri=None,
            allow_origins_list=["*"],
            serve_web_interface=True,
            reload_agents=False,
            sqlite_path=None,
            telegram_access_code=None,
            agent_dir="src",
            host="127.0.0.1",
            port=8080,
        )
        mock_init_env.return_value = mock_env
        mock_get_app.return_value = FastAPI()
        yield mock_get_app


@pytest.fixture
def server(mock_dependencies: MagicMock) -> Any:
    """Import a fresh blacki.server module with mocked startup dependencies."""
    _ = mock_dependencies
    return _reload_server()


@contextlib.contextmanager
def _patch_lifespan(
    srv: Any,
    *,
    validate_return: list[str] | None = None,
    validate_side_effect: Exception | None = None,
    tracer_provider: Any = None,
) -> Generator[dict[str, Any]]:
    container = MagicMock()
    container.initialize_all_storages = AsyncMock()
    mocks: dict[str, Any] = {
        "container": container,
        "close_container": AsyncMock(),
        "stop_bot": AsyncMock(),
        "stop_scheduler": AsyncMock(),
        "close_brave": AsyncMock(),
        "close_exa": AsyncMock(),
        "close_notify": AsyncMock(),
        "log_warning": MagicMock(),
    }
    validate_kwargs: dict[str, Any] = (
        {"side_effect": validate_side_effect}
        if validate_side_effect is not None
        else {"return_value": [] if validate_return is None else validate_return}
    )
    with (
        patch.object(srv, "init_container", new=AsyncMock(return_value=container)),
        patch.object(srv, "close_container", new=mocks["close_container"]),
        patch.object(srv, "_start_telegram_bot", new=AsyncMock()),
        patch.object(srv, "_start_miniapp", new=AsyncMock()),
        patch.object(srv, "_stop_telegram_bot", new=mocks["stop_bot"]),
        patch.object(srv, "_stop_reminder_scheduler", new=mocks["stop_scheduler"]),
        patch.object(srv.validation, "validate_configuration", **validate_kwargs),
        patch.object(srv.logger, "warning", new=mocks["log_warning"]),
        patch(
            "blacki.features.search.brave.close_shared_brave_search_client",
            new=mocks["close_brave"],
        ),
        patch(
            "blacki.features.search.tools.close_shared_exa_search_client",
            new=mocks["close_exa"],
        ),
        patch(
            "blacki.surfaces.telegram.progress_callbacks.close_shared_notify_client",
            new=mocks["close_notify"],
        ),
        patch.object(srv, "_tracer_provider", tracer_provider),
        patch.object(srv, "shutdown_tracing") as shutdown_tracing,
    ):
        mocks["shutdown_tracing"] = shutdown_tracing
        yield mocks


def _has_route(app: FastAPI, path: str) -> bool:
    pending = list(app.routes)
    while pending:
        route = pending.pop()
        if getattr(route, "path", None) == path:
            return True
        pending.extend(getattr(route, "routes", ()))
        if (orig := getattr(route, "original_router", None)) is not None:
            pending.extend(getattr(orig, "routes", ()))
    return False


def test_server_session_service_uri_and_dashboard_mount(
    mock_dependencies: MagicMock,
) -> None:
    srv = _reload_server()
    mock_dependencies.assert_called_once()
    call_kwargs = mock_dependencies.call_args[1]
    assert call_kwargs["session_service_uri"] is None
    assert call_kwargs["lifespan"] is srv.lifespan
    assert srv.env.agent_dir == srv.AGENT_DIR
    assert _has_route(srv.app, "/dashboard")


def test_server_configures_observability_in_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sys.modules.pop("blacki.server", None)
    calls: list[str] = []
    mock_env = MagicMock(
        agent_name="order-test",
        log_level="DEBUG",
        allow_origins_list=["*"],
        serve_web_interface=False,
        reload_agents=False,
        sqlite_path=None,
    )
    with (
        patch("google.adk.cli.fast_api.get_fast_api_app", return_value=FastAPI()),
        patch("blacki.core.config.initialize_environment", return_value=mock_env),
        patch(
            "blacki.core.observability.setup.configure_otel_resource",
            side_effect=lambda **_: calls.append("resource"),
        ),
        patch(
            "blacki.core.observability.setup.setup_logging",
            side_effect=lambda **_: calls.append("logging"),
        ),
        patch(
            "blacki.core.observability.setup.setup_tracing",
            side_effect=lambda: calls.append("tracing"),
        ),
    ):
        import blacki.server as srv

    assert calls == ["resource", "logging", "tracing"]
    monkeypatch.setitem(sys.modules, "blacki.server", srv)


async def test_server_lifespan_closes_search_clients(server: Any) -> None:
    tracer_provider = MagicMock()
    with _patch_lifespan(
        server, validate_return=["test warning"], tracer_provider=tracer_provider
    ) as m:
        async with server.lifespan(server.app):
            pass

    m["container"].initialize_all_storages.assert_awaited_once()
    m["close_container"].assert_awaited_once()
    m["close_brave"].assert_awaited_once()
    m["close_exa"].assert_awaited_once()
    m["close_notify"].assert_awaited_once()
    m["shutdown_tracing"].assert_called_once_with(tracer_provider)
    m["log_warning"].assert_called_once_with("test warning")


async def test_shutdown_keeps_connectors_available_for_telegram(server: Any) -> None:
    from blacki.features.gmail.config import GmailConfig
    from blacki.features.gmail.oauth import GmailOAuthService
    from blacki.features.health.config import GoogleHealthConfig
    from blacki.features.health.service import GoogleHealthService

    with _patch_lifespan(server) as m:
        async with server.lifespan(server.app):
            gmail = GmailOAuthService(
                GmailConfig("id", "test", "", ""), m["container"].gmail_storage
            )
            health = GoogleHealthService(
                GoogleHealthConfig("id", "test", "", ""),
                m["container"].google_health_storage,
            )
            server._gmail_oauth_service = gmail
            server._google_health_service = health

            async def drain() -> None:
                m["stop_scheduler"].assert_awaited_once()
                m["close_container"].assert_not_awaited()
                assert server._gmail_oauth_service is gmail
                assert server._google_health_service is health

            m["stop_bot"].side_effect = drain
    m["stop_bot"].assert_awaited_once()
    assert server._gmail_oauth_service is server._google_health_service is None


async def test_lifespan_cleans_up_after_validation_failure(server: Any) -> None:
    with (
        _patch_lifespan(
            server, validate_side_effect=server.ConfigurationError("invalid")
        ) as m,
        pytest.raises(server.ConfigurationError, match="invalid"),
    ):
        async with server.lifespan(server.app):
            pass

    for name in (
        "stop_scheduler",
        "stop_bot",
        "close_container",
        "close_brave",
        "close_exa",
        "close_notify",
    ):
        m[name].assert_awaited_once()


async def test_lifespan_tolerates_container_closed_during_runtime(server: Any) -> None:
    with _patch_lifespan(server) as m:
        async with server.lifespan(server.app):
            server._container = None

    m["close_container"].assert_not_awaited()
    m["close_brave"].assert_awaited_once()
    m["close_exa"].assert_awaited_once()
    m["close_notify"].assert_awaited_once()


async def test_start_telegram_bot_skips_when_unconfigured(server: Any) -> None:
    cast(Any, server.env).is_telegram_configured = False
    await server._start_telegram_bot()
    assert server._telegram_bot is None


@pytest.mark.parametrize("scheduler_fails", [False, True])
async def test_start_telegram_bot_starts_polling_and_tolerates_scheduler_failure(
    server: Any, scheduler_fails: bool, tmp_path: Any
) -> None:
    from blacki.container import AppContainer

    server._container = await AppContainer.create(tmp_path / "telegram.db")
    server.env.telegram_enabled = True
    cast(Any, server.env).is_telegram_configured = True
    server.env.telegram_bot_token = "test-token"  # noqa: S105
    bot = MagicMock(start_polling=AsyncMock())
    start_scheduler = AsyncMock(
        side_effect=RuntimeError("scheduler failed") if scheduler_fails else None
    )
    telegram_agent, telegram_app = MagicMock(), MagicMock()

    with (
        patch.object(
            server, "create_adk_runtime", return_value=MagicMock()
        ) as create_runtime,
        patch("blacki.agent.create_agent", return_value=telegram_agent) as create_agent,
        patch("blacki.agent.create_app", return_value=telegram_app) as create_app,
        patch("blacki.surfaces.telegram.bot.TelegramBot", return_value=bot),
        patch.object(server, "_start_reminder_scheduler", new=start_scheduler),
    ):
        await server._start_telegram_bot()

    await server._container.close()
    server._container = None
    assert server._telegram_bot is bot
    create_agent.assert_called_once_with(include_user_scoped_tools=True)
    create_app.assert_called_once_with(telegram_agent, for_telegram=True)
    create_runtime.assert_called_once_with(server.env, agent_app=telegram_app)
    bot.start_polling.assert_awaited_once()
    start_scheduler.assert_awaited_once()


async def test_start_telegram_bot_propagates_polling_failure(server: Any) -> None:
    server.env.telegram_enabled = True
    cast(Any, server.env).is_telegram_configured = True
    server.env.telegram_bot_token = "test-token"  # noqa: S105
    bot = MagicMock(start_polling=AsyncMock(side_effect=RuntimeError("polling failed")))
    with (
        patch.object(server, "create_adk_runtime", return_value=MagicMock()),
        patch("blacki.surfaces.telegram.bot.TelegramBot", return_value=bot),
        pytest.raises(RuntimeError, match="polling failed"),
    ):
        await server._start_telegram_bot()


async def test_reminder_scheduler_start_and_stop_states(server: Any) -> None:
    server._container = None
    await server._start_reminder_scheduler()

    scheduler = MagicMock(start=AsyncMock())
    server._container = MagicMock()
    server._telegram_bot = None
    with patch("blacki.features.reminders.get_scheduler", return_value=scheduler):
        await server._start_reminder_scheduler()
    scheduler.set_callback.assert_not_called()

    telegram_bot = MagicMock()
    server._telegram_bot = telegram_bot
    with patch("blacki.features.reminders.get_scheduler", return_value=scheduler):
        await server._start_reminder_scheduler()
    scheduler.set_callback.assert_called_once_with(
        telegram_bot.handle_scheduled_reminder
    )
    assert scheduler.start.await_count == 2

    idle = MagicMock(_running=False, stop=AsyncMock())
    running = MagicMock(_running=True, stop=AsyncMock())
    with patch(
        "blacki.features.reminders.get_scheduler",
        side_effect=[idle, running, RuntimeError("no"), ValueError("stop failed")],
    ):
        for _ in range(4):
            await server._stop_reminder_scheduler()
    idle.stop.assert_not_awaited()
    running.stop.assert_awaited_once()


async def test_stop_telegram_bot_handles_success_and_failure(server: Any) -> None:
    server._telegram_bot = None
    await server._stop_telegram_bot()

    bot = MagicMock(stop=AsyncMock(side_effect=[None, RuntimeError("stop failed")]))
    server._telegram_bot = bot
    await server._stop_telegram_bot()
    await server._stop_telegram_bot()
    assert bot.stop.await_count == 2


def test_main_and_live_and_readiness_endpoints(server: Any) -> None:
    with patch.object(server.uvicorn, "run") as run:
        server.main()
    run.assert_called_once_with(server.app, host="127.0.0.1", port=8080)


async def test_liveness_and_readiness_states(server: Any) -> None:
    assert await server.live() == {"status": "alive"}

    server._container = None
    ready_res = await server.ready()
    health_res = await server.health()
    assert ready_res.status_code == 503
    assert health_res.status_code == 503
    assert health_res.body == ready_res.body
    assert json.loads(ready_res.body) == {
        "status": "starting",
        "checks": {"database": "starting"},
    }

    cursor = MagicMock(fetchone=AsyncMock(return_value=(1,)))
    ctx = MagicMock(
        __aenter__=AsyncMock(return_value=cursor),
        __aexit__=AsyncMock(return_value=None),
    )
    container = MagicMock()
    container.conn.execute.return_value = ctx
    server._container = container
    ok_res = await server.ready()
    assert ok_res.status_code == 200
    assert json.loads(ok_res.body) == {
        "status": "ready",
        "checks": {"database": "healthy"},
    }
    container.conn.execute.assert_called_once_with("SELECT 1")
    cursor.fetchone.assert_awaited_once()

    fail_ctx = MagicMock(__aenter__=AsyncMock(side_effect=RuntimeError("db secret")))
    container.conn.execute.return_value = fail_ctx
    bad_res = await server.ready()
    assert bad_res.status_code == 503
    assert json.loads(bad_res.body) == {
        "status": "degraded",
        "checks": {"database": "unhealthy"},
    }
    assert b"db secret" not in bad_res.body


async def test_google_health_callback_lifecycle_and_errors(
    server: Any, caplog: pytest.LogCaptureFixture
) -> None:
    from blacki.features.health.client import GoogleHealthApiError
    from blacki.features.health.service import GoogleHealthOAuthError, OAuthCompletion

    server._google_health_service = None
    res = await server.google_health_callback(state="state", code="code")
    assert res.status_code == 503 and b"not configured" in res.body

    service = MagicMock()
    bot = MagicMock(notify_health_connection=AsyncMock())
    server._google_health_service = service
    server._telegram_bot = bot
    try:
        service.complete_authorization = AsyncMock(
            return_value=OAuthCompletion("telegram-chat-42", connected=True)
        )
        res = await server.google_health_callback(
            state="state", code="code", error=None
        )
        assert res.status_code == 200 and b"connected" in res.body
        service.complete_authorization.assert_awaited_once_with(
            state="state", code="code", error=None
        )
        bot.notify_health_connection.assert_awaited_once_with(
            "telegram-chat-42", connected=True
        )

        server._telegram_bot = None
        service.complete_authorization = AsyncMock(
            return_value=OAuthCompletion("telegram-chat-42", connected=False)
        )
        with patch.object(server, "_schedule_google_health_backfill") as schedule:
            res = await server.google_health_callback(
                state="state", code=None, error="access_denied"
            )
        assert res.status_code == 200 and b"cancelled" in res.body
        schedule.assert_not_called()

        for exc, status, secret in (
            (GoogleHealthOAuthError("state secret"), 400, b"state secret"),
            (
                GoogleHealthApiError(
                    "provider error", status_code=400, error_code="ACCOUNT_NOT_LINKED"
                ),
                502,
                b"provider error",
            ),
            (RuntimeError("unexpected secret"), 500, b"unexpected secret"),
        ):
            service.complete_authorization = AsyncMock(side_effect=exc)
            with caplog.at_level("ERROR", logger="blacki.server"):
                res = await server.google_health_callback(state="bad", code="code")
            assert res.status_code == status and secret not in res.body
        assert "status_code=400 error_code=ACCOUNT_NOT_LINKED" in caplog.text

        service.complete_authorization = AsyncMock(
            return_value=OAuthCompletion("telegram-chat-42", connected=True)
        )
        server._telegram_bot = MagicMock(
            notify_health_connection=AsyncMock(side_effect=RuntimeError("notify"))
        )
        with patch.object(server, "_schedule_google_health_backfill") as schedule:
            res = await server.google_health_callback(state="state", code="code")
        assert res.status_code == 200
        schedule.assert_called_once_with("telegram-chat-42")
    finally:
        server._google_health_service = None
        server._telegram_bot = None


async def test_gmail_start_stop_and_callbacks(
    server: Any, caplog: pytest.LogCaptureFixture
) -> None:
    from blacki.features.gmail import (
        GmailApiError,
        GmailConfig,
        GmailConfigurationError,
        GmailCredentialError,
        GmailOAuthCompletion,
        GmailOAuthError,
    )

    server._gmail_oauth_service = None
    assert (await server.gmail_callback(state="state", code="code")).status_code == 503

    server._container = None
    await server._start_gmail()
    server._container = MagicMock()
    with patch("blacki.features.gmail.GmailConfig.from_environment", return_value=None):
        await server._start_gmail()
    with patch(
        "blacki.features.gmail.GmailConfig.from_environment",
        side_effect=GmailConfigurationError("configuration secret"),
    ):
        await server._start_gmail()
    assert server._gmail_oauth_service is None

    config = GmailConfig(
        client_id="client-id",
        client_secret="client-secret",
        redirect_uri="https://example.test/integrations/gmail/callback",
        token_encryption_key=Fernet.generate_key().decode(),
    )
    service = MagicMock(close=AsyncMock())
    with (
        patch(
            "blacki.features.gmail.GmailConfig.from_environment", return_value=config
        ),
        patch("blacki.features.gmail.GmailOAuthService", return_value=service) as ctor,
    ):
        await server._start_gmail()
    ctor.assert_called_once_with(config, server._container.gmail_storage)
    await server._stop_gmail()
    service.close.assert_awaited_once()
    assert server._gmail_oauth_service is None

    server._gmail_oauth_service = MagicMock(
        close=AsyncMock(side_effect=RuntimeError("close secret"))
    )
    with caplog.at_level("ERROR", logger="blacki.server"):
        await server._stop_gmail()
    assert server._gmail_oauth_service is None and "close secret" not in caplog.text
    await server._stop_gmail()

    cb_service = MagicMock()
    server._gmail_oauth_service = cb_service
    try:
        assert (await server.gmail_callback(state=None, code="code")).status_code == 400
        for exc, status, secret in (
            (GmailOAuthError("expired"), 400, b"expired"),
            (GmailCredentialError("credential secret"), 400, b"credential secret"),
            (GmailApiError("provider", status_code=503), 502, b"provider"),
            (RuntimeError("unexpected disk error"), 500, b"unexpected disk error"),
        ):
            cb_service.complete_authorization = AsyncMock(side_effect=exc)
            res = await server.gmail_callback(state="state", code="code")
            assert res.status_code == status and secret not in res.body

        cb_service.complete_authorization = AsyncMock(
            return_value=GmailOAuthCompletion("telegram-chat-42", connected=True)
        )
        server._telegram_bot = None
        assert (
            await server.gmail_callback(state="state", code="code")
        ).status_code == 200

        bot = MagicMock(notify_gmail_connected=AsyncMock())
        server._telegram_bot = bot
        res = await server.gmail_callback(state="state", code="code")
        assert res.status_code == 200 and b"Gmail connected" in res.body
        bot.notify_gmail_connected.assert_awaited_once_with(
            "telegram-chat-42", connected=True
        )

        cb_service.complete_authorization = AsyncMock(
            return_value=GmailOAuthCompletion("telegram-chat-42", connected=False)
        )
        bot.notify_gmail_connected = AsyncMock(
            side_effect=RuntimeError("telegram fail")
        )
        res = await server.gmail_callback(
            state="state", code=None, error="access_denied"
        )
        assert res.status_code == 200 and b"cancelled" in res.body
    finally:
        server._gmail_oauth_service = None
        server._telegram_bot = None


async def test_google_health_start_stop_and_rollback(server: Any) -> None:
    from blacki.features.health.config import (
        GoogleHealthConfig,
        GoogleHealthConfigurationError,
    )
    from blacki.features.health.nutrition_worker import NutritionExportWorker
    from blacki.features.health.scheduler import GoogleHealthScheduler

    server._container = None
    await server._start_google_health()

    server._container = MagicMock()
    for kwargs in (
        {"return_value": None},
        {"side_effect": GoogleHealthConfigurationError("bad config")},
    ):
        with patch(
            "blacki.features.health.config.GoogleHealthConfig.from_environment",
            **kwargs,
        ):
            await server._start_google_health()
        assert server._google_health_service is None

    config = GoogleHealthConfig(
        client_id="id",
        client_secret="secret",
        redirect_uri="https://example.test/callback",
        token_encryption_key=Fernet.generate_key().decode(),
    )
    with (
        patch(
            "blacki.features.health.config.GoogleHealthConfig.from_environment",
            return_value=config,
        ),
        patch.object(GoogleHealthScheduler, "start", new=AsyncMock()),
    ):
        await server._start_google_health()
    assert server._google_health_service is not None
    assert server._google_health_scheduler is not None
    await server._stop_google_health()
    assert server._google_health_service is None

    with (
        patch(
            "blacki.features.health.config.GoogleHealthConfig.from_environment",
            return_value=config,
        ),
        patch.object(
            GoogleHealthScheduler,
            "start",
            new=AsyncMock(side_effect=RuntimeError("sched")),
        ),
    ):
        await server._start_google_health()
    assert server._google_health_service is None

    with (
        patch(
            "blacki.features.health.config.GoogleHealthConfig.from_environment",
            return_value=config,
        ),
        patch.object(GoogleHealthScheduler, "start", new=AsyncMock()),
        patch.object(GoogleHealthScheduler, "stop", new=AsyncMock()),
        patch.object(
            NutritionExportWorker,
            "start",
            new=AsyncMock(side_effect=RuntimeError("boot")),
        ),
        patch.object(NutritionExportWorker, "close", new=AsyncMock()),
    ):
        await server._start_google_health()
    assert server._google_health_service is None
    assert server._google_health_scheduler is None
    assert server._google_health_export_worker is None

    server._google_health_scheduler = MagicMock(
        stop=AsyncMock(side_effect=RuntimeError("sched"))
    )
    server._google_health_service = MagicMock(
        close=AsyncMock(side_effect=RuntimeError("client"))
    )
    server._google_health_export_worker = MagicMock(
        stop=AsyncMock(side_effect=RuntimeError("worker"))
    )
    await server._stop_google_health()
    assert server._google_health_scheduler is None
    assert server._google_health_service is None
    assert server._google_health_export_worker is None

    server._container = None
    worker = MagicMock(stop=AsyncMock(), close=AsyncMock())
    server._google_health_export_worker = worker
    task = asyncio.create_task(asyncio.sleep(60))
    server._google_health_backfill_tasks.add(task)
    await server._stop_google_health()
    worker.stop.assert_awaited_once()
    assert task.cancelled() and server._google_health_export_worker is None


@pytest.fixture
async def backfill_server(server: Any) -> AsyncIterator[Any]:
    from blacki.container import AppContainer

    conn = await aiosqlite.connect(":memory:", isolation_level=None)
    conn.row_factory = aiosqlite.Row
    container = AppContainer(conn=conn)
    await container.initialize_all_storages()
    server._container = container
    server._google_health_export_worker = MagicMock()
    try:
        yield server
    finally:
        server._google_health_backfill_tasks.clear()
        server._container = None
        server._google_health_export_worker = None
        await container.close()


async def test_google_health_backfill_tasks(
    backfill_server: Any, caplog: pytest.LogCaptureFixture
) -> None:
    srv = backfill_server
    run_all = AsyncMock(return_value=[])
    run_user = AsyncMock(return_value=None)
    with (
        patch(
            "blacki.features.health.nutrition_backfill.NutritionBackfillCoordinator.run_all_eligible",
            new=run_all,
        ),
        patch(
            "blacki.features.health.nutrition_backfill.NutritionBackfillCoordinator.run_user",
            new=run_user,
        ),
    ):
        srv._schedule_google_health_backfill()
        srv._schedule_google_health_backfill("telegram-chat-42")
        await asyncio.gather(*list(srv._google_health_backfill_tasks))
    run_all.assert_awaited_once()
    run_user.assert_awaited_once_with("telegram-chat-42")

    with (
        patch(
            "blacki.features.health.nutrition_backfill.NutritionBackfillCoordinator.run_all_eligible",
            new=AsyncMock(side_effect=RuntimeError("backfill failure")),
        ),
        caplog.at_level("ERROR", logger="blacki.server"),
    ):
        srv._schedule_google_health_backfill()
        await asyncio.gather(*list(srv._google_health_backfill_tasks))
    assert "Google Health nutrition backfill task failed" in caplog.text

    with patch(
        "blacki.features.health.nutrition_backfill.NutritionBackfillCoordinator.run_all_eligible",
        new=AsyncMock(side_effect=asyncio.CancelledError),
    ):
        srv._schedule_google_health_backfill()
        task = next(iter(srv._google_health_backfill_tasks))
        await asyncio.gather(task, return_exceptions=True)
    assert task.cancelled()

    srv._google_health_export_worker = None
    srv._schedule_google_health_backfill()
    assert not srv._google_health_backfill_tasks


@pytest.fixture
async def miniapp_server(server: Any) -> AsyncIterator[Any]:
    server._telegram_bot = None
    server._miniapp_server = None
    server._miniapp_task = None
    yield server
    leftover = cast(Any, server)._miniapp_task
    if leftover is not None and not leftover.done():
        leftover.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await leftover
    server._telegram_bot = None
    server._miniapp_server = None
    server._miniapp_task = None


async def test_start_miniapp_skips_invalid_configuration(
    miniapp_server: Any,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setenv("MINIAPP_PORT", "not-a-port")
    await miniapp_server._start_miniapp()
    assert miniapp_server._miniapp_task is None
    assert miniapp_server._miniapp_server is None
    assert "Mini App configuration is invalid" in caplog.text


@pytest.mark.parametrize("telegram_running", [True, False])
async def test_start_miniapp_serves_own_port_and_attaches_running_bot(
    miniapp_server: Any, monkeypatch: pytest.MonkeyPatch, telegram_running: bool
) -> None:
    from blacki.surfaces.telegram.bot import TelegramBot

    monkeypatch.setenv("MINIAPP_PORT", "8091")
    monkeypatch.setenv("MINIAPP_PUBLIC_URL", "https://app.example.test")
    cast(Any, miniapp_server.env).log_level = "INFO"
    bot = create_autospec(TelegramBot, instance=True, spec_set=True)
    miniapp_server._telegram_bot = bot if telegram_running else None

    with patch.object(miniapp_server.uvicorn, "Server", autospec=True) as server_cls:
        await miniapp_server._start_miniapp()
        if telegram_running:
            bot.attach_miniapp.assert_called_once_with(
                "https://app.example.test/miniapp/"
            )
        else:
            bot.attach_miniapp.assert_not_called()
        config = server_cls.call_args.args[0]
        assert (config.port, config.host, config.lifespan) == (8091, "127.0.0.1", "off")
        assert miniapp_server._miniapp_server is server_cls.return_value
        assert miniapp_server._miniapp_task is not None
        await miniapp_server._stop_miniapp()

    assert server_cls.return_value.should_exit is True
    assert miniapp_server._miniapp_task is None
    assert miniapp_server._miniapp_server is None


async def test_start_miniapp_port_in_use_keeps_main_loop_alive(
    miniapp_server: Any,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from blacki.surfaces.telegram.bot import TelegramBot

    occupied = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    occupied.bind(("127.0.0.1", 0))
    occupied.listen()
    try:
        monkeypatch.setenv("MINIAPP_HOST", "127.0.0.1")
        monkeypatch.setenv("MINIAPP_PORT", str(occupied.getsockname()[1]))
        cast(Any, miniapp_server.env).log_level = "INFO"
        bot = create_autospec(TelegramBot, instance=True, spec_set=True)
        miniapp_server._telegram_bot = bot

        await miniapp_server._start_miniapp()
        for _ in range(5):
            await asyncio.sleep(0.01)

        assert miniapp_server._miniapp_task is None
        assert miniapp_server._miniapp_server is None
        bot.attach_miniapp.assert_not_called()
        assert "Mini App could not bind 127.0.0.1" in caplog.text
    finally:
        occupied.close()


async def test_serve_and_stop_miniapp_edge_cases(
    miniapp_server: Any,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    fake_server = create_autospec(
        miniapp_server.uvicorn.Server, instance=True, spec_set=True
    )
    fake_server.serve.side_effect = SystemExit(1)
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    await miniapp_server._serve_miniapp(fake_server, sock)
    assert sock.fileno() == -1 and "Mini App server stopped" in caplog.text

    # No-op when not started
    await miniapp_server._stop_miniapp()
    assert (
        miniapp_server._miniapp_server is None and miniapp_server._miniapp_task is None
    )

    # Crashed task
    async def crash() -> None:
        raise RuntimeError("socket closed")

    miniapp_server._miniapp_task = asyncio.create_task(crash())
    await asyncio.sleep(0)
    await miniapp_server._stop_miniapp()
    assert "Mini App server stopped with an error" in caplog.text
    assert miniapp_server._miniapp_task is None

    # Already-cancelled task
    cancelled = asyncio.create_task(asyncio.sleep(60))
    cancelled.cancel()
    await asyncio.gather(cancelled, return_exceptions=True)
    miniapp_server._miniapp_task = cancelled
    await miniapp_server._stop_miniapp()
    assert cancelled.cancelled() and miniapp_server._miniapp_task is None

    # Timeout cancelling hung task
    hung = asyncio.create_task(asyncio.sleep(60))
    miniapp_server._miniapp_task = hung
    timeout_expired = create_autospec(asyncio.wait_for, side_effect=TimeoutError)
    monkeypatch.setattr(miniapp_server.asyncio, "wait_for", timeout_expired)
    await miniapp_server._stop_miniapp()
    assert timeout_expired.call_args.kwargs == {"timeout": 5}
    assert hung.cancelling() > 0
    with contextlib.suppress(asyncio.CancelledError):
        await hung
    assert miniapp_server._miniapp_task is None


async def test_retention_is_independent_of_user_commands(
    server: Any, tmp_path: Path
) -> None:
    from blacki.container import AppContainer
    from blacki.core.storage.sqlite import create_connection
    from blacki.surfaces.telegram.tasks import Owner, Tasks

    conn = await create_connection(tmp_path / "retention.db")
    try:
        container = AppContainer(conn=conn)
        await container.user_file_storage.initialize()
        tasks = Tasks(conn, container.lock)
        await tasks.initialize()
        owner = Owner("test", 42)
        await tasks.command(owner, "/task new Sample")
        await tasks.command(owner, "/task complete 1 1")
        await conn.execute("UPDATE private_tasks SET updated=0")
        assert await tasks.read(owner, 1)
        await server._run_retention(container)
        assert await tasks.read(owner, 1) is None
    finally:
        await conn.close()
