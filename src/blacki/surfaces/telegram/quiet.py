"""Local wall-clock quiet windows and owner-approved exceptions for price watches."""

import re
from datetime import datetime
from typing import TYPE_CHECKING, Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from blacki.core.storage.base import SqlStorage

if TYPE_CHECKING:
    from .tasks import Owner

GUIDE = (
    "/quiet 22:00 08:00 Asia/Kolkata\n/quiet off\n"
    "/quiet urgent ID or /quiet routine ID for a watch\n"
    "/quiet drop ID to discard a waiting alert"
)


def in_window(now: int, start: str, end: str, zone: str) -> bool:
    local = datetime.fromtimestamp(now, ZoneInfo(zone)).strftime("%H:%M")
    return start <= local < end if start < end else local >= start or local < end


async def configure(db: SqlStorage, owner: "Owner", command: str) -> str:
    """Caller holds the task transaction and has verified a direct private message."""
    args = command.split()[1:]
    key = owner.key[:2]
    if args == ["off"]:
        await db.conn.execute("DELETE FROM quiet_hours WHERE bot=? AND chat=?", key)
        return "Quiet hours off."
    if len(args) == 2 and args[0] in {"urgent", "routine", "drop"}:
        task = await db._fetch_one(
            "SELECT w.task FROM price_watches w JOIN private_tasks t ON t.id=w.task "
            "WHERE t.bot=? AND t.chat=? AND t.topic=? AND CAST(t.id AS TEXT)=?",
            (*owner.key, args[1]),
        )
        if not task:
            return "Watch unavailable."
        if args[0] == "drop":
            changed = await db._execute_write(
                "UPDATE telegram_outbox SET state='cancelled',parts=NULL WHERE "
                "bot=? AND chat=? AND COALESCE(topic,0)=? AND event=? AND "
                "state='pending'",
                (*owner.key, "watch:" + args[1]),
                use_lock=False,
            )
            return "Waiting alert discarded." if changed else "No waiting alert."
        await db.conn.execute(
            "UPDATE price_watches SET urgent=? WHERE task=?",
            (args[0] == "urgent", task["task"]),
        )
        return f"Watch {args[1]} is {args[0]}."
    if args:
        if (
            len(args) != 3
            or not all(
                re.fullmatch(r"(?:[01][0-9]|2[0-3]):[0-5][0-9]", t) for t in args[:2]
            )
            or args[0] == args[1]
        ):
            return GUIDE
        try:
            ZoneInfo(args[2])
        except (ValueError, ZoneInfoNotFoundError, OSError):
            return GUIDE
        await db.conn.execute(
            "INSERT INTO quiet_hours(bot,chat,start,end,zone) VALUES(?,?,?,?,?) "
            "ON CONFLICT(bot,chat) DO UPDATE SET start=excluded.start,"
            "end=excluded.end,zone=excluded.zone",
            (*key, *args),
        )
    row = await db._fetch_one("SELECT * FROM quiet_hours WHERE bot=? AND chat=?", key)
    return (
        (
            f"Quiet hours {row['start']}–{row['end']} {row['zone']}."
            if row
            else "Quiet hours off."
        )
        + "\n"
        + GUIDE
    )


async def policy(db: SqlStorage, row: dict[str, Any], now: int) -> str:
    watch = await db._fetch_one(
        "SELECT w.urgent,q.start,q.end,q.zone FROM private_tasks t "
        "JOIN price_watches w ON t.id=w.task LEFT JOIN quiet_hours q "
        "ON q.bot=t.bot AND q.chat=t.chat WHERE t.bot=? AND t.chat=? AND t.topic=? "
        "AND t.id=? AND t.status IN ('completed','expired','exhausted')",
        (row["bot"], row["chat"], row["topic"] or 0, row["event"][6:]),
    )
    if not watch:
        return "cancelled"
    if (
        not watch["urgent"]
        and watch["zone"]
        and in_window(now, watch["start"], watch["end"], watch["zone"])
    ):
        return "hold"
    return "send"
