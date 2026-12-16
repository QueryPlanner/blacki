"""Crash-safe final text delivery for one polling process per Telegram bot."""

import asyncio
import json
import logging
import math
import time
from collections.abc import Awaitable, Callable
from typing import Any

import httpx

from blacki.core.storage.base import SqlStorage

from .api import TelegramApiError
from .quiet import policy

logger = logging.getLogger("blacki.telegram.bot")
RETRY_POLL_SECONDS = 3.0
Authorize = Callable[[int], Awaitable[bool]]
Send = Callable[[int, int | None, str], Awaitable[None]]


class Outbox(SqlStorage):
    async def _create_tables(self) -> None:
        self._stopping = False
        self.wake = asyncio.Event()
        await self._conn.execute("""
            CREATE TABLE IF NOT EXISTS telegram_outbox (
                bot TEXT NOT NULL, event TEXT NOT NULL, chat INTEGER NOT NULL,
                topic INTEGER, parts TEXT, part INTEGER NOT NULL DEFAULT 0,
                state TEXT NOT NULL DEFAULT 'pending',
                attempts INTEGER NOT NULL DEFAULT 0,
                due INTEGER NOT NULL DEFAULT 0, expires INTEGER NOT NULL,
                PRIMARY KEY(bot,event)
            )
        """)
        await self._conn.execute(
            "CREATE INDEX IF NOT EXISTS delivery_due ON telegram_outbox(bot,state,due)"
        )

        await self._conn.execute(
            "CREATE INDEX IF NOT EXISTS delivery_order ON telegram_outbox"
            "(bot,chat,topic) WHERE parts IS NOT NULL"
        )

    async def enqueue(
        self,
        bot: str,
        event: str,
        chat: int,
        topic: int | None,
        parts: list[str],
        *,
        lifetime: int = 86400,
        locked: bool = False,
    ) -> None:
        if not locked:
            async with self._transaction("BEGIN IMMEDIATE"):
                await self.enqueue(
                    bot, event, chat, topic, parts, lifetime=lifetime, locked=True
                )
            self.wake.set()
            return
        await self._conn.execute(
            "INSERT OR IGNORE INTO telegram_outbox(bot,event,chat,topic,parts,expires) "
            "VALUES(?,?,?,?,?,?)",
            (bot, event, chat, topic, json.dumps(parts), int(time.time()) + lifetime),
        )
        if event.startswith("reminder:"):
            await self._conn.execute(
                "UPDATE reminder_runs SET state='queued' WHERE occurrence=? AND "
                "state='running'",
                (event,),
            )

    async def recover(self, bot: str) -> None:
        self._stopping = False
        # Claims with uncertain transport outcomes must never be re-sent.
        for row in await self._fetch_all(
            "SELECT * FROM telegram_outbox WHERE bot=? AND state='sending'", (bot,)
        ):
            await self._finish(row, "unknown")
        await self._execute_write(
            "UPDATE reminder_runs SET state='uncertain' WHERE state='running'"
        )

    def stop_after_send(self) -> None:
        """Retire the worker between claims, preserving unsent parts for restart."""
        self._stopping = True
        self.wake.set()

    async def run(self, bot: str, authorize: Authorize, send: Send) -> None:
        while not self._stopping:
            self.wake.clear()
            try:
                await self.drain(bot, authorize, send)
            except Exception as exc:
                logger.error("Outbox unavailable (%s)", type(exc).__name__)
            try:
                await asyncio.wait_for(self.wake.wait(), timeout=RETRY_POLL_SECONDS)
            except TimeoutError:
                continue

    async def drain(
        self,
        bot: str,
        authorize: Authorize,
        send: Send,
        *,
        clock: Callable[[], float] = time.time,
    ) -> None:
        now = int(clock())
        await self._execute_write(
            "DELETE FROM telegram_outbox WHERE expires<? AND parts IS NULL",
            (now - 86400,),
        )
        rows = await self._fetch_all(
            "SELECT * FROM telegram_outbox o WHERE bot=? AND state='pending' "
            "AND (due<=? OR expires<=?) AND (o.event LIKE 'watch:%' OR NOT EXISTS ("
            "SELECT 1 FROM telegram_outbox p WHERE p.bot=o.bot AND p.chat=o.chat "
            "AND p.topic IS o.topic AND p.parts IS NOT NULL AND p.rowid<o.rowid"
            " AND p.event NOT LIKE 'watch:%')) "
            "ORDER BY (o.event LIKE 'watch:%'),rowid",
            (bot, now, now),
        )
        for row in rows:
            parts = json.loads(row["parts"])
            while True:
                chat = row["chat"]
                allowed = chat < 0 or await authorize(chat)
                now = int(clock())
                async with self._transaction("BEGIN IMMEDIATE"):
                    decision = "send"
                    if (
                        allowed
                        and now < row["expires"]
                        and row["event"].startswith("watch:")
                    ):
                        decision = await policy(self, row, now)
                        if decision == "hold":
                            break
                    # Shutdown can begin while waiting for the write lock.
                    if self._stopping:
                        return
                    claimed = await self._execute_write(
                        "UPDATE telegram_outbox SET state='sending' WHERE bot=? AND "
                        "event=? AND state='pending' AND part=? "
                        "AND (due<=? OR expires<=?)",
                        (bot, row["event"], row["part"], now, now),
                        use_lock=False,
                    )
                if not claimed:
                    break
                if decision == "cancelled":
                    await self._finish(row, decision)
                    break
                if not allowed or now >= row["expires"]:
                    await self._finish(row, "denied" if not allowed else "expired")
                    break
                if row["event"].startswith("reminder:") and not await self._fetch_one(
                    "SELECT 1 FROM reminder_runs r JOIN reminders m ON "
                    "r.reminder_id=m.id WHERE r.occurrence=?",
                    (row["event"],),
                ):
                    await self._finish(row, "cancelled")
                    break
                try:
                    await send(chat, row["topic"], parts[row["part"]])
                except TelegramApiError as exc:
                    if exc.error_code == 429:
                        await self._retry(row, exc.retry_after)
                    else:
                        await self._finish(
                            row,
                            "failed"
                            if exc.error_code and exc.error_code < 500
                            else "unknown",
                        )
                    break
                except (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout):
                    await self._retry(row, None)
                    break
                except Exception:
                    await self._finish(row, "unknown")
                    break
                row["part"] += 1
                row["attempts"] = 0
                if row["part"] == len(parts):
                    await self._finish(row, "delivered")
                    break
                await self._execute_write(
                    "UPDATE telegram_outbox SET part=?, state='pending', "
                    "attempts=0 "
                    "WHERE bot=? AND event=?",
                    (row["part"], bot, row["event"]),
                )

    async def _retry(self, row: dict[str, Any], delay: int | None) -> None:
        if row["attempts"] >= 4:
            await self._finish(row, "exhausted")
            return
        due = math.ceil(time.time()) + max(delay or 0, 2 ** row["attempts"])
        await self._execute_write(
            "UPDATE telegram_outbox SET state='pending',due=?,attempts=attempts+1 "
            "WHERE bot=? AND event=?",
            (due, row["bot"], row["event"]),
        )
        logger.warning(
            "Telegram part deferred after explicit rejection or connect failure"
        )

    async def _finish(self, row: dict[str, Any], state: str) -> None:
        event = row["event"]
        async with self._transaction("BEGIN IMMEDIATE"):
            await self._conn.execute(
                "UPDATE telegram_outbox SET state=?,parts=NULL,part=? WHERE "
                "bot=? AND event=?",
                (state, row["part"], row["bot"], event),
            )
            if event.startswith("reminder:"):
                await self._conn.execute(
                    "UPDATE reminder_runs SET state=? WHERE occurrence=?",
                    (state, event),
                )
                if state == "delivered":
                    await self._conn.execute(
                        "UPDATE reminders SET is_sent=1 WHERE recurrence_rule IS NULL "
                        "AND id=(SELECT reminder_id FROM reminder_runs WHERE "
                        "occurrence=?)",
                        (event,),
                    )
        if state == "delivered":
            logger.info(
                "Sent reminder"
                if event.startswith("reminder:")
                else "Sent ADK response"
            )
        else:
            logger.warning("Telegram outbox terminal state=%s count=1", state)
