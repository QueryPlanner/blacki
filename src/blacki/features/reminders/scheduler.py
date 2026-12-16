"""Scheduler for sending reminders via Telegram."""

import logging
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.interval import IntervalTrigger

from blacki.core.timezone import get_app_timezone, now_utc, utc_iso_seconds

from .context import is_private_reminder_owner
from .recurrence import get_next_trigger_time
from .storage import Reminder, SqliteReminderStorage, get_storage

logger = logging.getLogger(__name__)

CHECK_INTERVAL_SECONDS = 30
MISFIRE_GRACE_PERIOD = timedelta(minutes=10)


class ReminderScheduler:
    """Scheduler that sends due reminders via Telegram."""

    def __init__(self, storage: SqliteReminderStorage | None = None) -> None:
        self._callback: Callable[[Reminder], Awaitable[None]] | None = None
        self.scheduler = AsyncIOScheduler(timezone=str(get_app_timezone()))
        self.storage = storage or get_storage()
        self._running = False

    def set_callback(self, callback: Callable[[Reminder], Awaitable[None]]) -> None:
        """Set the callback to execute when a reminder fires."""
        self._callback = callback
        logger.info("Callback set in reminder scheduler")

    @property
    def callback(self) -> Callable[[Reminder], Awaitable[None]]:
        """Get the callback instance."""
        if self._callback is None:
            raise RuntimeError("Callback not set. Call set_callback() first.")
        return self._callback

    async def start(self) -> None:
        """Start the scheduler."""
        if self._running:
            logger.warning("Scheduler already running")
            return

        await self.storage.initialize()
        self.scheduler.add_job(
            self._check_and_send_reminders,
            trigger=IntervalTrigger(seconds=CHECK_INTERVAL_SECONDS),
            id="reminder_check",
            name="Check for due reminders",
            replace_existing=True,
        )
        self.scheduler.start()
        self._running = True
        logger.info(
            f"Reminder scheduler started (checking every {CHECK_INTERVAL_SECONDS}s)"
        )

    async def stop(self) -> None:
        """Stop the scheduler."""
        if not self._running:
            return
        self.scheduler.shutdown(wait=True)
        self._running = False
        logger.info("Reminder scheduler stopped")

    async def _check_and_send_reminders(self) -> None:
        """Check for due reminders and send them."""
        try:
            current_time = now_utc()
            reminders = await self.storage.get_due_reminders()
            if not reminders:
                return

            fresh_reminders: list[Reminder] = []
            stale_reminders: list[Reminder] = []
            for reminder in reminders:
                (
                    stale_reminders
                    if _is_stale_reminder(reminder.trigger_time, current_time)
                    else fresh_reminders
                ).append(reminder)

            if stale_reminders:
                logger.warning(
                    "Skipping %s stale reminder(s) older than %s",
                    len(stale_reminders),
                    MISFIRE_GRACE_PERIOD,
                )
                for reminder in stale_reminders:
                    await self._handle_stale_reminder(
                        reminder, reference_time=current_time
                    )

            if not fresh_reminders:
                return
            logger.info(f"Processing {len(fresh_reminders)} due reminder(s)")
            for reminder in fresh_reminders:
                await self._send_reminder(reminder)
        except Exception:
            logger.exception("Error checking reminders")

    async def _send_reminder(self, reminder: Reminder) -> None:
        """Send a reminder notification to the user."""
        if reminder.id is None:
            logger.error("Reminder has no ID, skipping")
            return

        if not await self._claim(reminder, now_utc(), "running"):
            return
        try:
            await self.callback(reminder)
        except Exception as exc:
            await self.storage.finish_run(reminder, "failed")
            logger.error("Reminder handoff failed (%s)", type(exc).__name__)
        else:
            await self.storage.finish_run(reminder, "handed_off")

    async def _handle_stale_reminder(
        self, reminder: Reminder, reference_time: datetime
    ) -> None:
        if reminder.id is None:
            logger.error("Stale reminder has no ID, skipping")
            return
        await self._claim(reminder, reference_time, "expired")

    async def _claim(self, reminder: Reminder, now: datetime, state: str) -> bool:
        next_time = None
        if reminder.recurrence_rule:
            # CronTrigger includes an exact boundary. Skip the current tick.
            after = max(now, _parse_stored_trigger_time(reminder.trigger_time))
            next_time = utc_iso_seconds(
                get_next_trigger_time(
                    reminder.recurrence_rule,
                    reminder.timezone_name or str(get_app_timezone()),
                    reference_time=after + timedelta(microseconds=1),
                )
            )
        return await self.storage.claim(reminder, next_time, state)

    async def schedule_reminder(
        self,
        user_id: str,
        message: str,
        trigger_time: datetime,
        recurrence_rule: str | None = None,
        recurrence_text: str | None = None,
        timezone_name: str | None = None,
    ) -> int:
        """Schedule a new reminder and return its ID."""
        return await self.storage.add_reminder(
            Reminder(
                user_id=user_id,
                message=message,
                trigger_time=utc_iso_seconds(trigger_time),
                recurrence_rule=recurrence_rule,
                recurrence_text=recurrence_text,
                timezone_name=timezone_name,
                created_at=now_utc().isoformat(timespec="seconds"),
                private_telegram=is_private_reminder_owner(user_id),
            )
        )

    async def get_user_reminders(
        self, user_id: str, include_sent: bool = False
    ) -> list[Reminder]:
        """Get all reminders for a user."""
        return await self.storage.get_user_reminders(user_id, include_sent)

    async def delete_reminder(self, reminder_id: int, user_id: str) -> bool:
        """Delete a reminder and return whether it existed."""
        return await self.storage.delete_reminder(reminder_id, user_id)


_scheduler: ReminderScheduler | None = None


def get_scheduler() -> ReminderScheduler:
    """Get the global scheduler instance."""
    global _scheduler
    if _scheduler is None:
        _scheduler = ReminderScheduler()
    return _scheduler


def _parse_stored_trigger_time(trigger_time: str) -> datetime:
    """Parse an ISO timestamp stored in reminder persistence."""
    parsed = datetime.fromisoformat(trigger_time.replace("Z", "+00:00"))
    return (
        parsed.replace(tzinfo=UTC) if parsed.tzinfo is None else parsed.astimezone(UTC)
    )


def _is_stale_reminder(trigger_time: str, current_time: datetime) -> bool:
    """Return True when a reminder is older than the misfire grace period."""
    return (
        _parse_stored_trigger_time(trigger_time) < current_time - MISFIRE_GRACE_PERIOD
    )
