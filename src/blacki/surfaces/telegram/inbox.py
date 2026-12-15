"""Durable Telegram intake for a single polling process per bot."""

import asyncio
import logging
from collections.abc import Awaitable, Callable

from pydantic import ValidationError

from blacki.core.storage.base import SqlStorage

from .types import Update

logger = logging.getLogger(__name__)

# Telegram retains undelivered updates for at most a day. Keep completed
# IDs for another day without retaining message contents.
_DAY = 86400
_MAX_IN_FLIGHT = 32


class TelegramInbox(SqlStorage):
    """Separate admission from execution so the next poll can safely acknowledge."""

    async def _create_tables(self) -> None:
        await self._conn.execute("""
            CREATE TABLE IF NOT EXISTS telegram_inbox (
                bot_id TEXT NOT NULL, update_id INTEGER NOT NULL,
                received INTEGER NOT NULL DEFAULT (unixepoch()),
                state TEXT NOT NULL DEFAULT 'pending', payload TEXT,
                failures INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY(bot_id, update_id)
            )
        """)
        await self._conn.execute(
            "CREATE INDEX IF NOT EXISTS telegram_pending ON "
            "telegram_inbox(bot_id, state, update_id)"
        )
        self._slots = asyncio.Semaphore(_MAX_IN_FLIGHT)

    async def recover(self, bot: str) -> None:
        interrupted = await self._execute_write(
            "UPDATE telegram_inbox SET state='uncertain',payload=NULL "
            "WHERE bot_id=? AND state='handling'",
            (bot,),
        )
        if interrupted:
            logger.warning(
                "Interrupted Telegram updates with unknown outcome: %d", interrupted
            )

    async def admit(self, bot: str, update: Update) -> None:
        # Access control and /start handling run before this call. Reply history
        # and callback text can contain passphrases and are never used for routing.
        payload = update.model_dump_json(
            by_alias=True,
            exclude_none=True,
            exclude={
                "edited_message": True,
                "channel_post": True,
                "edited_channel_post": True,
                "message": {"reply_to_message"},
                "callback_query": {"message": {"reply_to_message", "text", "caption"}},
            },
        )
        await self._execute_write(
            "INSERT INTO telegram_inbox(bot_id,update_id,payload) VALUES (?,?,?) "
            "ON CONFLICT(bot_id,update_id) DO NOTHING",
            (bot, update.update_id, payload),
        )

    async def pending(self, bot: str) -> list[Update]:
        await self._execute_write(
            "DELETE FROM telegram_inbox WHERE received < unixepoch()-?", (2 * _DAY,)
        )
        await self._execute_write(
            "UPDATE telegram_inbox SET state='expired',payload=NULL "
            "WHERE state='pending' AND received < unixepoch()-?",
            (_DAY,),
        )
        rows = await self._fetch_all(
            "SELECT update_id,payload FROM telegram_inbox WHERE bot_id=? "
            "AND state='pending' ORDER BY failures, rowid LIMIT 100",
            (bot,),
        )
        result = []
        for row in rows:
            try:
                result.append(Update.model_validate_json(row["payload"]))
            except ValidationError:
                await self._finish(bot, row["update_id"], "invalid")
                logger.warning("Discarded invalid stored Telegram update")
        return result

    async def dispatch(
        self,
        bot: str,
        update: Update,
        handle: Callable[[Update], Awaitable[None]],
        *,
        authorize: Callable[[Update], Awaitable[bool]],
    ) -> None:
        async with self._slots:
            try:
                try:
                    authorized = await authorize(update)
                except Exception:
                    # A broken recheck must not keep newer messages behind it.
                    # If SQLite itself is offline this write also fails, leaving
                    # the pending row untouched until storage recovers.
                    await self._execute_write(
                        "UPDATE telegram_inbox SET failures=failures+1, "
                        "state=CASE WHEN failures>=7 THEN 'failed' ELSE state END, "
                        "payload=CASE WHEN failures>=7 THEN NULL ELSE payload END "
                        "WHERE bot_id=? AND update_id=? AND state='pending'",
                        (bot, update.update_id),
                    )
                    logger.warning("Telegram inbox authorization check failed")
                    return
                if not authorized:
                    await self._finish(bot, update.update_id, "denied")
                    return
                claimed = await self._execute_write(
                    "UPDATE telegram_inbox SET state='handling',payload=NULL "
                    "WHERE bot_id=? AND update_id=? AND state='pending'",
                    (bot, update.update_id),
                )
                if not claimed:
                    return
                try:
                    await handle(update)
                except asyncio.CancelledError:
                    await self._finish(bot, update.update_id, "interrupted")
                    raise
                except Exception:
                    await self._finish(bot, update.update_id, "uncertain")
                    logger.error("Telegram handler failed after dispatch")
                else:
                    await self._finish(bot, update.update_id, "handled")
            except Exception as exc:
                # Failed claims stay pending, failed completions stay handling.
                logger.error("Telegram inbox storage error (%s)", type(exc).__name__)

    async def _finish(self, bot: str, update_id: int, state: str) -> None:
        await self._execute_write(
            "UPDATE telegram_inbox SET state=?,payload=NULL "
            "WHERE bot_id=? AND update_id=?",
            (state, bot, update_id),
        )
