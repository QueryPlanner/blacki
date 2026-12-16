"""Bounded background synchronization for active Google Health connections."""

from __future__ import annotations

import asyncio
import logging

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.interval import IntervalTrigger

from blacki.core.timezone import now_utc

from .archive_worker import HealthArchiveWorker
from .service import GoogleHealthService

logger = logging.getLogger(__name__)


class GoogleHealthScheduler:
    """Run read-only synchronization on a configurable interval."""

    def __init__(self, service: GoogleHealthService) -> None:
        self.service = service
        self.scheduler = AsyncIOScheduler()
        self.archive_worker = HealthArchiveWorker(service)
        self._running = False

    async def start(self) -> None:
        """Start the scheduler without blocking application startup on a sync."""
        if self._running:
            return
        self.scheduler.add_job(
            self._sync_all,
            # Evaluate the persisted sync time on startup and after restarts.
            trigger=IntervalTrigger(minutes=15),
            next_run_time=now_utc(),
            id="google_health_sync",
            name="Synchronize Google Health records",
            replace_existing=True,
            coalesce=True,
            max_instances=1,
            misfire_grace_time=3600,
        )
        self.scheduler.add_job(
            self.archive_worker.run_once,
            trigger=IntervalTrigger(minutes=1),
            id="google_health_archive",
            replace_existing=True,
            coalesce=True,
            max_instances=1,
        )
        self.scheduler.add_job(
            self._index_steps,
            trigger=IntervalTrigger(minutes=1),
            next_run_time=now_utc(),
            id="google_health_step_index",
            replace_existing=True,
            coalesce=True,
            max_instances=1,
        )
        self.scheduler.start()
        self._running = True
        logger.info(
            "Google Health scheduler started (every %d hours)",
            self.service.config.sync_interval_hours,
        )

    async def stop(self) -> None:
        """Stop the scheduler and wait for a running job to finish."""
        if not self._running:
            return
        self.scheduler.shutdown(wait=True)
        self._running = False
        logger.info("Google Health scheduler stopped")

    async def _index_steps(self, *, batches: int = 40) -> None:
        """Backfill old archives gradually, yielding the shared writer each batch."""
        storage = self.service.storage
        for link in await storage.list_active_connections():
            for _ in range(batches):
                if await storage.archive.backfill_steps(
                    link.telegram_user_id,
                    link.health_user_id,
                    link.generation,
                    limit=1000,
                ):
                    break
                await asyncio.sleep(0.1)

    async def _sync_all(self) -> None:
        """Run a scheduled sync while keeping provider failures isolated."""
        try:
            results = await self.service.sync_all(due_only=True)
        except Exception:
            logger.exception("Google Health scheduled sync failed")
            return
        logger.info(
            "Google Health scheduled sync finished for %d connection(s)",
            len(results),
        )
