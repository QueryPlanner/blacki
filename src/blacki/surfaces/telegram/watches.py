"""One scheduler job scans all price conditions. Only typed values cross the API."""

import asyncio
import logging
import os
import time
from collections.abc import Awaitable, Callable
from decimal import Decimal
from typing import Any

from .formatting import format_for_telegram
from .outbox import Authorize, Outbox
from .prices import quote, valid_item
from .private_skills import suggest
from .tasks import Owner, Tasks

logger = logging.getLogger(__name__)
Provider = Callable[[str, str], Awaitable[Decimal | None]]


class PriceChecks:
    def __init__(
        self,
        tasks: Tasks,
        outbox: Outbox,
        bot: str,
        authorize: Authorize,
        *,
        provider: Provider = quote,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.tasks = tasks
        self.outbox = outbox
        self.bot = bot
        self.authorize = authorize
        self.provider = provider
        self.clock = clock

    async def tick(self) -> None:
        now = int(self.clock())
        rows = await self.tasks._fetch_all(
            "SELECT w.*,t.version,t.chat,t.topic FROM price_watches w JOIN "
            "private_tasks t ON t.id=w.task WHERE t.bot=? AND t.status='active' "
            "AND (w.due<=? OR w.deadline<=?) ORDER BY w.due LIMIT 50",
            (self.bot, now, now),
        )
        for row in rows:
            owner = Owner(self.bot, row["chat"], row["topic"])
            permitted = (
                await self.authorize(owner.chat)
                and os.getenv("BLACKI_PRICE_WATCHES", "1") != "0"
                and valid_item(row["item"], row["currency"])
            )
            now = int(self.clock())
            # Charge before I/O. A crash consumes an attempt, never replays it.
            async with self.tasks._transaction("BEGIN IMMEDIATE"):
                task = await self.tasks.linked(owner, row["task"], row["task"])
                if (
                    not task
                    or task["status"] != "active"
                    or task["version"] != row["version"]
                ):
                    continue
                if not permitted:
                    await self.tasks.conn.execute(
                        "UPDATE private_tasks SET status='blocked',version=version+1,"
                        "step='Restore access before resuming.' "
                        "WHERE id=?",
                        (row["task"],),
                    )
                    continue
                claimed = await self.tasks._execute_write(
                    "UPDATE price_watches SET attempts=attempts+1,due=?+cadence "
                    "WHERE task=? AND attempts=? AND due<=? AND attempts<budget "
                    "AND deadline>?",
                    (now, row["task"], row["attempts"], now, now),
                    use_lock=False,
                )
                if not claimed:
                    if now >= row["deadline"] or row["attempts"] >= row["budget"]:
                        await self.finish(
                            owner,
                            row,
                            "expired" if now >= row["deadline"] else "exhausted",
                            "No more checks scheduled.",
                        )
                    continue
            price = None
            try:
                async with asyncio.timeout(10):
                    price = await self.provider(row["item"], row["currency"])
            except Exception as exc:
                logger.warning("Price check unavailable (%s)", type(exc).__name__)
            await self.record(owner, row, price)

    async def record(
        self, owner: Owner, row: dict[str, Any], price: Decimal | None
    ) -> None:
        async with self.tasks._transaction("BEGIN IMMEDIATE"):
            if not await self.tasks._fetch_one(
                "SELECT 1 FROM private_tasks t JOIN price_watches w ON t.id=w.task "
                "WHERE t.id=? AND t.version=? AND t.status='active' AND w.attempts=?",
                (row["task"], row["version"], row["attempts"] + 1),
            ):
                return
            if self.clock() >= row["deadline"]:
                await self.finish(owner, row, "expired", "Deadline reached.")
                return
            readable = price is not None and price.is_finite() and price >= 0
            result = f"{row['currency']} {price}" if readable else "Price unavailable"
            if readable and price is not None and price < Decimal(row["threshold"]):
                await self.finish(owner, row, "completed", result)
            elif row["attempts"] + 1 >= row["budget"]:
                await self.finish(
                    owner, row, "exhausted", result + ". Check limit reached."
                )
            else:
                await self.tasks.conn.execute(
                    "UPDATE private_tasks SET result=?,updated=unixepoch(),"
                    "version=version+1 WHERE id=?",
                    (result, row["task"]),
                )

    async def finish(
        self, owner: Owner, row: dict[str, Any], state: str, result: str
    ) -> None:
        """Commit the verified result and the single outbox entry together."""
        task = row["task"]
        await self.tasks.conn.execute(
            "UPDATE private_tasks SET status=?,step='Stopped',result=?,"
            "updated=unixepoch(),version=version+1 WHERE id=?",
            (state, result, task),
        )
        suggestion = ""
        if state == "completed":
            await self.tasks.conn.execute(
                "UPDATE price_watches SET matched=1 WHERE task=?", (task,)
            )
            if await suggest(self.tasks, task):
                suggestion = f"\nReview a reusable draft with /skill show {task}."
        text = (
            f"Task {task} {state} · {row['item']} below "
            f"{row['currency']} {row['threshold']}\n{result}{suggestion}"
        )
        await self.outbox.enqueue(
            owner.bot,
            f"watch:{task}",
            owner.chat,
            owner.topic or None,
            [format_for_telegram(text)],
            locked=True,
        )
