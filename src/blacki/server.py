"""FastAPI server module.

This module provides a FastAPI server for ADK agents with comprehensive observability
features using custom OpenTelemetry setup. Includes an optional ADK web interface for
interactive agent testing.
"""

import asyncio
import logging
import socket
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

import uvicorn
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse
from google.adk.cli.fast_api import get_fast_api_app

from .container import AppContainer, close_container, init_container
from .core import validation
from .core.config import ServerEnv, initialize_environment
from .core.exceptions import ConfigurationError
from .core.observability.setup import (
    TelemetryProviders,
    configure_otel_resource,
    setup_logging,
    setup_tracing,
    shutdown_tracing,
)
from .core.paths import agent_root
from .features.browser_takeover.routes import create_browser_takeover_router
from .runtime.adk import create_adk_runtime
from .surfaces.dashboard.routes import create_dashboard_router

logger = logging.getLogger(__name__)

env = initialize_environment(ServerEnv)
AGENT_DIR = str(agent_root())
env.agent_dir = AGENT_DIR

configure_otel_resource(agent_name=env.agent_name)

setup_logging(log_level=env.log_level)
_tracer_provider: TelemetryProviders | None = setup_tracing()

if TYPE_CHECKING:
    from .surfaces.telegram.bot import TelegramBot

_telegram_bot: "TelegramBot | None" = None
_container: AppContainer | None = None
_google_health_service = None
_google_health_scheduler = None
_google_health_export_worker: Any = None
_gmail_oauth_service: Any = None
_google_health_backfill_tasks: set[asyncio.Task[None]] = set()
_miniapp_server: Any = None
_miniapp_task: asyncio.Task[None] | None = None
_miniapp_socket: socket.socket | None = None


def _shutdown_tracer_provider() -> None:
    """Release the process-wide tracer provider exactly once."""
    global _tracer_provider
    provider = _tracer_provider
    _tracer_provider = None
    shutdown_tracing(provider)


def _schedule_google_health_backfill(telegram_user_id: str | None = None) -> None:
    """Queue historical meal enrollment without delaying request handling."""
    if not isinstance(_container, AppContainer):
        return
    if _google_health_export_worker is None:
        return

    from .features.health.nutrition_backfill import NutritionBackfillCoordinator

    coordinator = NutritionBackfillCoordinator(
        _container.google_health_storage,
        _container.calorie_storage,
        wake=_google_health_export_worker.wake,
    )

    async def run() -> None:
        try:
            if telegram_user_id is None:
                await coordinator.run_all_eligible()
            else:
                await coordinator.run_user(telegram_user_id)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Google Health nutrition backfill task failed")

    task = asyncio.create_task(
        run(),
        name=(
            "google_health_nutrition_backfill"
            if telegram_user_id is None
            else "google_health_nutrition_backfill_user"
        ),
    )
    _google_health_backfill_tasks.add(task)
    task.add_done_callback(_google_health_backfill_tasks.discard)


async def _start_google_health() -> None:
    """Initialize the optional Google Health connector and its schedulers."""
    global \
        _google_health_scheduler, \
        _google_health_service, \
        _google_health_export_worker

    if _container is None:
        logger.info("Google Health connector not started (no container)")
        return

    from .features.health.config import (
        GoogleHealthConfig,
        GoogleHealthConfigurationError,
    )
    from .features.health.nutrition_worker import NutritionExportWorker
    from .features.health.scheduler import GoogleHealthScheduler
    from .features.health.service import GoogleHealthService

    try:
        config = GoogleHealthConfig.from_environment()
    except GoogleHealthConfigurationError:
        logger.exception("Google Health configuration is invalid; connector disabled")
        return
    if config is None:
        logger.info("Google Health connector not configured")
        return

    service = GoogleHealthService(config, _container.google_health_storage)
    scheduler = GoogleHealthScheduler(service)
    try:
        await scheduler.start()
    except Exception:
        logger.exception("Google Health scheduler failed to start")
        await service.close()
        return

    export_worker = NutritionExportWorker(config, _container.google_health_storage)
    try:
        await export_worker.start()
    except Exception:
        logger.exception("Google Health nutrition export worker failed to start")
        await scheduler.stop()
        await export_worker.close()
        await service.close()
        return

    _google_health_service = service
    _google_health_scheduler = scheduler
    _google_health_export_worker = export_worker
    _container.nutrition_export_worker = export_worker
    _schedule_google_health_backfill()
    logger.info("Google Health connector initialized")


async def _start_telegram_bot() -> None:
    """Initialize and start the Telegram bot."""
    global _telegram_bot

    if not env.is_telegram_configured:
        logger.info(
            "Telegram bot not configured "
            "(TELEGRAM_ENABLED=false or missing TELEGRAM_BOT_TOKEN)"
        )
        return

    try:
        from .agent import create_agent, create_app
        from .features.wiki import wiki_configured
        from .features.wiki.storage import WikiStore
        from .surfaces.telegram import TelegramConfig
        from .surfaces.telegram.bot import TelegramBot
        from .surfaces.telegram.inbox import TelegramInbox
        from .surfaces.telegram.outbox import Outbox
        from .surfaces.telegram.tasks import Tasks

        logger.info("Telegram configuration detected, initializing bot...")
        telegram_config = TelegramConfig.model_validate(
            {
                "TELEGRAM_ENABLED": env.telegram_enabled,
                "TELEGRAM_BOT_TOKEN": env.telegram_bot_token,
                "TELEGRAM_ACCESS_CODE": env.telegram_access_code,
            }
        )
        telegram_app = create_app(
            create_agent(include_user_scoped_tools=True), for_telegram=True
        )
        adk_runtime = create_adk_runtime(env, agent_app=telegram_app)
        inbox = None
        tasks = None
        outbox = None
        if _container is not None:
            inbox = TelegramInbox(_container.conn, _container.lock)
            await inbox.initialize()
            outbox = Outbox(_container.conn, _container.lock)
            await outbox.initialize()
            tasks = Tasks(_container.conn, _container.lock)
            await tasks.initialize()
        _telegram_bot = TelegramBot(
            telegram_config,
            adk_runtime,
            inbox=inbox,
            outbox=outbox,
            tasks=tasks,
            google_health_service=_google_health_service,
            gmail_oauth_service=_gmail_oauth_service,
            wiki_store=(
                WikiStore(
                    Path(env.sqlite_path or DEFAULT_SQLITE_PATH).with_name("wiki.db")
                )
                if wiki_configured()
                else None
            ),
        )
        logger.info("Telegram bot instance created")

        await _telegram_bot.start_polling()

        try:
            await _start_reminder_scheduler()
        except Exception:
            logger.exception(
                "Failed to start reminder scheduler — continuing without it"
            )
    except Exception:
        logger.exception("Failed to start Telegram bot")
        raise


async def _start_gmail() -> None:
    """Initialize the optional Gmail OAuth service on shared storage."""
    global _gmail_oauth_service

    if _container is None:
        logger.info("Gmail connector not started (no container)")
        return

    from .features.gmail import (
        GmailConfig,
        GmailConfigurationError,
        GmailOAuthService,
    )

    try:
        config = GmailConfig.from_environment()
    except GmailConfigurationError as exc:
        logger.error(
            "Gmail configuration is invalid; connector disabled (%s)",
            type(exc).__name__,
        )
        return
    if config is None:
        logger.info("Gmail connector not configured")
        return

    _gmail_oauth_service = GmailOAuthService(config, _container.gmail_storage)
    logger.info("Gmail API connector initialized")


async def _stop_gmail() -> None:
    """Close the optional Gmail OAuth service."""
    global _gmail_oauth_service

    if _gmail_oauth_service is not None:
        try:
            await _gmail_oauth_service.close()
        except Exception as exc:
            logger.error(
                "Error closing Gmail connector (%s)",
                type(exc).__name__,
            )
    _gmail_oauth_service = None


async def _run_retention(container: AppContainer) -> None:
    """Apply existing expiry policies outside of request and startup paths."""
    from .core.timezone import now_utc
    from .surfaces.telegram.tasks import Tasks

    await Tasks(container.conn, container.lock).cleanup()
    await container.user_file_storage.cleanup_expired(now_utc().isoformat())


async def _start_reminder_scheduler() -> None:
    """Start the reminder scheduler if storage is initialized."""
    if _container is None:
        logger.info("Reminder scheduler not started (no container)")
        return

    from .features.reminders import get_scheduler

    scheduler = get_scheduler()
    if _telegram_bot is not None:
        scheduler.set_callback(_telegram_bot.handle_scheduled_reminder)
        scheduler.scheduler.add_job(
            _run_retention,
            "interval",
            hours=1,
            args=[_container],
            id="record_retention",
            replace_existing=True,
            max_instances=1,
            coalesce=True,
        )
        scheduler.scheduler.add_job(
            _telegram_bot.check_prices,
            "interval",
            seconds=15,
            id="price_checks",
            replace_existing=True,
            max_instances=1,
            coalesce=True,
        )
    await scheduler.start()
    logger.info("Reminder scheduler started")


def _bind_miniapp_socket(host: str, port: int) -> socket.socket:
    """Bind the Mini App port synchronously so a conflict is caught here.

    uvicorn calls sys.exit(1) when its own bind fails; inside a task that exit
    would take the whole process down. Binding first turns it into an OSError.
    """
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    sock = socket.socket(family, socket.SOCK_STREAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((host, port))
    except OSError:
        sock.close()
        raise
    return sock


async def _serve_miniapp(server: uvicorn.Server, sock: socket.socket) -> None:
    """Run the Mini App server; its failure must never stop the main process."""
    try:
        await server.serve(sockets=[sock])
    except (OSError, SystemExit):
        # SystemExit: uvicorn exits the process on startup failures.
        logger.exception("Mini App server stopped; the bot and scheduler keep running")
    finally:
        sock.close()


async def _start_miniapp() -> None:
    """Serve the Telegram Mini App on its own port.

    A separate port means a tunnel for Telegram exposes only /miniapp, never
    the dashboard or the ADK endpoints on the main port.
    """
    global _miniapp_server, _miniapp_task, _miniapp_socket

    from contextlib import nullcontext

    from .surfaces.miniapp.config import MiniAppConfig, MiniAppConfigurationError
    from .surfaces.miniapp.routes import create_miniapp_app

    try:
        config = MiniAppConfig.from_environment()
    except MiniAppConfigurationError:
        logger.exception("Mini App configuration is invalid; Mini App disabled")
        return
    miniapp = create_miniapp_app(config, env.telegram_bot_token)
    try:
        sock = _bind_miniapp_socket(config.host, config.port)
    except OSError:
        logger.exception(
            "Mini App could not bind %s:%s; Mini App disabled",
            config.host,
            config.port,
        )
        return
    # Attach only after the bind succeeds, so Telegram never gets a dead URL.
    if _telegram_bot is not None:
        _telegram_bot.attach_miniapp(config.launch_url)
    server = uvicorn.Server(
        uvicorn.Config(
            miniapp,
            host=config.host,
            port=config.port,
            proxy_headers=False,
            lifespan="off",
            log_level=env.log_level.lower(),
        )
    )
    # The main server owns process signals; this nested server must not.
    server.capture_signals = nullcontext  # type: ignore[method-assign,assignment]
    _miniapp_server = server
    _miniapp_socket = sock
    _miniapp_task = asyncio.create_task(
        _serve_miniapp(server, sock), name="miniapp_server"
    )
    logger.info("Mini App listening on http://%s:%s/miniapp/", config.host, config.port)


async def _stop_miniapp() -> None:
    """Stop the Mini App server if it is running."""
    global _miniapp_server, _miniapp_task, _miniapp_socket

    if _miniapp_server is not None:
        _miniapp_server.should_exit = True
    if _miniapp_task is not None:
        try:
            await asyncio.wait_for(_miniapp_task, timeout=5)
        except (TimeoutError, asyncio.CancelledError):
            _miniapp_task.cancel()
        except Exception:
            logger.exception("Mini App server stopped with an error")
    from .surfaces.miniapp.service import reset_miniapp_service

    reset_miniapp_service()
    _miniapp_server = None
    _miniapp_task = None
    if _miniapp_socket is not None:
        _miniapp_socket.close()
    _miniapp_socket = None


async def _stop_telegram_bot() -> None:
    """Stop the Telegram bot."""
    if _telegram_bot:
        logger.info("Stopping Telegram bot...")
        try:
            # Leave room in Compose's 30s grace for the Mini App and storage.
            async with asyncio.timeout(20):
                await _telegram_bot.stop()
            logger.info("Telegram bot stopped")
        except Exception:
            logger.exception("Error stopping Telegram bot")


async def _stop_reminder_scheduler() -> None:
    """Stop the reminder scheduler if running."""
    try:
        from .features.reminders import get_scheduler

        scheduler = get_scheduler()
        if scheduler._running:
            await scheduler.stop()
            logger.info("Reminder scheduler stopped")
    except RuntimeError:
        logger.debug("Scheduler not initialized, nothing to stop")
    except Exception:
        logger.exception("Error stopping reminder scheduler")


async def _stop_google_health() -> None:
    """Stop the optional health schedulers and close their HTTP clients."""
    global \
        _google_health_scheduler, \
        _google_health_service, \
        _google_health_export_worker

    backfill_tasks = list(_google_health_backfill_tasks)
    for task in backfill_tasks:
        task.cancel()
    if backfill_tasks:
        await asyncio.gather(*backfill_tasks, return_exceptions=True)
    _google_health_backfill_tasks.clear()

    if _google_health_export_worker is not None:
        if _container is not None:
            _container.nutrition_export_worker = None
        try:
            await _google_health_export_worker.stop()
            await _google_health_export_worker.close()
        except Exception:
            logger.exception("Error stopping Google Health nutrition export worker")
    if _google_health_scheduler is not None:
        try:
            await _google_health_scheduler.stop()
        except Exception:
            logger.exception("Error stopping Google Health scheduler")
    if _google_health_service is not None:
        try:
            await _google_health_service.close()
        except Exception:
            logger.exception("Error closing Google Health client")
    _google_health_scheduler = None
    _google_health_service = None
    _google_health_export_worker = None


DEFAULT_SQLITE_PATH = str(Path(AGENT_DIR) / ".adk" / "tools.db")


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    """Manage long-lived application resources.

    Telegram polling needs to be initialized during startup and shut down
    explicitly during application teardown. Running this in the lifespan
    hook keeps the bot lifecycle aligned with the FastAPI app lifecycle.
    """
    global _container

    sqlite_path = env.sqlite_path or DEFAULT_SQLITE_PATH
    _container = await init_container(sqlite_path)
    try:
        await _container.initialize_all_storages()
        await _start_google_health()
        await _start_gmail()

        logger.info("Validating configuration...")
        try:
            warnings = validation.validate_configuration(
                env.telegram_enabled, env.telegram_bot_token
            )
            for warning in warnings:
                logger.warning(warning)
            logger.info("Configuration validated successfully")
        except ConfigurationError:
            logger.exception("Configuration validation failed")
            raise

        await _start_telegram_bot()
        await _start_miniapp()
        yield
    finally:
        await _stop_miniapp()
        await _stop_reminder_scheduler()
        # Let accepted Telegram turns finish while their tools are still open.
        await _stop_telegram_bot()
        await _stop_google_health()
        await _stop_gmail()

        if _container is not None:
            from .features.user_files import reset_user_file_service

            reset_user_file_service()
            await close_container()
            _container = None

        from .features.browser_takeover import reset_browser_takeover_service
        from .features.search.brave import close_shared_brave_search_client
        from .features.search.tools import close_shared_exa_search_client
        from .surfaces.telegram.progress_callbacks import close_shared_notify_client

        await close_shared_brave_search_client()
        await close_shared_exa_search_client()
        await close_shared_notify_client()
        await reset_browser_takeover_service()
        _shutdown_tracer_provider()


app: FastAPI = get_fast_api_app(
    agents_dir=AGENT_DIR,
    session_service_uri=None,
    artifact_service_uri=None,
    allow_origins=env.allow_origins_list,
    web=env.serve_web_interface,
    reload_agents=env.reload_agents,
    lifespan=lifespan,
)

app.include_router(create_dashboard_router(env))
app.include_router(create_browser_takeover_router())


def _oauth_html(title: str, *, status_code: int = 200, body: str = "") -> HTMLResponse:
    return HTMLResponse(f"<h1>{title}</h1>{body}", status_code=status_code)


@app.get("/integrations/google-health/callback", response_class=HTMLResponse)
async def google_health_callback(
    state: str | None = None,
    code: str | None = None,
    error: str | None = None,
) -> HTMLResponse:
    """Complete Google OAuth without returning provider data to the browser."""
    if _google_health_service is None:
        return _oauth_html("Google Health is not configured", status_code=503)

    from .features.health.client import GoogleHealthApiError
    from .features.health.service import GoogleHealthOAuthError

    fail = "Google Health authorization could not be completed"
    try:
        completion = await _google_health_service.complete_authorization(
            state=state or "", code=code, error=error
        )
    except GoogleHealthOAuthError:
        return _oauth_html(fail, status_code=400)
    except GoogleHealthApiError as exc:
        logger.exception(
            "Google Health provider rejected OAuth completion: "
            "status_code=%s error_code=%s",
            exc.status_code,
            exc.error_code,
        )
        return _oauth_html(fail, status_code=502)
    except Exception:
        logger.exception("Unexpected Google Health OAuth callback failure")
        return _oauth_html(fail, status_code=500)

    if _telegram_bot is not None:
        try:
            await _telegram_bot.notify_health_connection(
                completion.telegram_user_id, connected=completion.connected
            )
        except Exception:
            logger.exception("Failed to notify Telegram after Google Health OAuth")

    if completion.connected:
        _schedule_google_health_backfill(completion.telegram_user_id)

    title = (
        "Google Health connected"
        if completion.connected
        else "Google Health authorization cancelled"
    )
    return _oauth_html(title, body="<p>You can return to Telegram.</p>")


@app.get("/integrations/gmail/callback", response_class=HTMLResponse)
async def gmail_callback(
    state: str | None = None,
    code: str | None = None,
    error: str | None = None,
) -> HTMLResponse:
    """Complete user-bound Gmail OAuth without returning provider data."""
    if _gmail_oauth_service is None:
        return _oauth_html("Gmail is not configured", status_code=503)
    if not state:
        return _oauth_html(
            "Gmail authorization failed",
            status_code=400,
            body="<p>Missing OAuth state.</p>",
        )

    from .features.gmail import GmailApiError, GmailCredentialError, GmailOAuthError

    try:
        completion = await _gmail_oauth_service.complete_authorization(
            state=state, code=code, error=error
        )
    except (GmailOAuthError, GmailCredentialError) as exc:
        logger.warning(
            "Gmail OAuth callback %svalidation failed",
            "credential " if isinstance(exc, GmailCredentialError) else "",
        )
        return _oauth_html("Gmail authorization failed", status_code=400)
    except GmailApiError:
        logger.exception("Gmail provider rejected OAuth completion")
        return _oauth_html(
            "Gmail authorization could not be completed", status_code=502
        )
    except Exception:
        logger.exception("Unexpected Gmail OAuth callback failure")
        return _oauth_html(
            "Gmail authorization could not be completed", status_code=500
        )

    if _telegram_bot is not None:
        try:
            await _telegram_bot.notify_gmail_connected(
                completion.telegram_user_id, connected=completion.connected
            )
        except Exception:
            logger.exception("Failed to notify Telegram after Gmail OAuth")

    title = (
        "Gmail connected" if completion.connected else "Gmail authorization cancelled"
    )
    return _oauth_html(title, body="<p>You can return to Telegram.</p>")


@app.get("/live")
async def live() -> dict[str, str]:
    """Report only that the application process and event loop are alive."""
    return {"status": "alive"}


def _readiness(status_code: int, status: str, database: str) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"status": status, "checks": {"database": database}},
    )


async def _readiness_response() -> JSONResponse:
    """Check already-initialized dependencies required to serve tool requests."""
    if _container is None:
        return _readiness(503, "starting", "starting")

    try:
        async with _container.conn.execute("SELECT 1") as cursor:
            await cursor.fetchone()
    except Exception:
        logger.exception("Readiness database check failed")
        return _readiness(503, "degraded", "unhealthy")

    return _readiness(200, "ready", "healthy")


@app.get("/ready")
async def ready() -> JSONResponse:
    """Report whether critical startup resources are initialized and healthy."""
    return await _readiness_response()


@app.get("/health")
async def health() -> JSONResponse:
    """Compatibility alias with exactly the same semantics as readiness."""
    return await _readiness_response()


def main() -> None:
    """Run the FastAPI server."""
    uvicorn.run(app, host=env.host, port=env.port)


if __name__ == "__main__":  # pragma: no cover - exercised through main()
    main()
