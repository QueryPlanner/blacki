"""Real outbox, preferences and watch handoff with a simulated wall clock."""

import asyncio
from datetime import datetime
from pathlib import Path

import pytest
from test_price_checks import WATCH, queue
from test_private_tasks import OWNER
from test_telegram_bot import _make_bot
from test_telegram_outbox import allowed, reminder

from blacki.core.storage.sqlite import create_connection
from blacki.features.reminders.storage import SqliteReminderStorage
from blacki.surfaces.telegram.outbox import Outbox
from blacki.surfaces.telegram.quiet import GUIDE
from blacki.surfaces.telegram.tasks import Owner, Tasks

WINDOW = "/quiet 22:00 08:00 Asia/Kolkata"


async def alert(t: Tasks, q: Outbox, i: int, owner: Owner = OWNER) -> None:
    await t.create_watch(owner, WATCH, 1)
    await t.conn.execute("UPDATE private_tasks SET status='completed' WHERE id=?", (i,))
    await q.enqueue(owner.bot, f"watch:{i}", owner.chat, owner.topic, [f"urgent {i}"])


def at(stamp: str) -> float:
    return datetime.fromisoformat(stamp).timestamp()


async def test_config(tasks: Tasks) -> None:
    assert "off" in await tasks.command(OWNER, "/quiet")
    first = await tasks.command(OWNER, WINDOW)
    for bad in (
        "00:00",
        "22:60 10:00 UTC",
        "22:00 22:00 UTC",
        "22:00 09:00 Fake/Zone",
        "11:00 12:00 /etc",
        "25:00 01:00 UTC",
    ):
        assert await tasks.command(OWNER, "/quiet " + bad) == GUIDE
        assert await tasks.command(OWNER, "/quiet") == first
    assert "UTC" in await tasks.command(OWNER, "/quiet 09:00 11:00 UTC")
    assert "off" in await tasks.command(OWNER, "/quiet off")
    assert "off" in await tasks.command(OWNER, "/quiet")
    assert "unavailable" in await tasks.command(OWNER, "/quiet urgent 1")


@pytest.mark.parametrize(
    ("setting", "start", "last", "end"),
    [
        (WINDOW, "2026-01-01T16:30Z", "2026-01-02T02:29Z", "2026-01-02T02:30Z"),
        (
            "/quiet 09:00 11:00 UTC",
            "2026-01-01T09:00Z",
            "2026-01-01T10:59Z",
            "2026-01-01T11:00Z",
        ),
        (
            "/quiet 01:00 03:00 America/New_York",
            "2026-11-01T05:00Z",
            "2026-11-01T07:59Z",
            "2026-11-01T08:00Z",
        ),
        (
            "/quiet 01:00 03:00 America/New_York",
            "2026-03-08T06:00Z",
            "2026-03-08T06:59Z",
            "2026-03-08T07:00Z",
        ),
    ],
)
async def test_hold_across_restart(
    tasks: Tasks, tmp_path: Path, setting: str, start: str, last: str, end: str
) -> None:
    q = await queue(tasks)
    bot, _, api = _make_bot()
    await tasks.command(OWNER, setting)
    await alert(tasks, q, 1)
    await q.enqueue("bot", "reply", 42, 7, ["direct"])
    storage = SqliteReminderStorage(tasks.conn, tasks._lock)
    await storage.initialize()
    r = reminder()
    r.id = await storage.add_reminder(r)
    assert await storage.claim(r, None, "running")
    await q.enqueue("bot", r.occurrence, 42, 7, ["timer"])
    for _ in range(2):
        await q.drain("bot", allowed, bot._send_chunk, clock=lambda: at(start))
    assert [c.kwargs["text"] for c in api.send_message.await_args_list] == [
        "direct",
        "timer",
    ]
    db = await create_connection(tmp_path / "private.db")
    try:
        fresh = Tasks(db, asyncio.Lock())
        await fresh.initialize()
        q = await queue(fresh)
        await q.recover("bot")
        await q.drain("bot", allowed, bot._send_chunk, clock=lambda: at(last))
        assert api.send_message.await_count == 2
        for _ in range(2):
            await q.drain("bot", allowed, bot._send_chunk, clock=lambda: at(end))
        assert api.send_message.await_count == 3
        assert api.send_message.await_args.kwargs["message_thread_id"] == 7
    finally:
        await db.close()


async def test_controls(tasks: Tasks) -> None:
    q = await queue(tasks)
    bot, _, api = _make_bot()
    await tasks.command(OWNER, WINDOW)
    for i in range(1, 7):
        await alert(tasks, q, i)
    await alert(tasks, q, 7, Owner("bot", 43, 6))
    assert "unavailable" in await tasks.command(Owner("bot", 42, 1), "/quiet urgent 1")
    await tasks.command(OWNER, "/quiet urgent 1")
    await tasks.command(OWNER, "/quiet urgent 2")
    await tasks.command(OWNER, "/quiet routine 2")
    await q.drain(
        "bot", allowed, bot._send_chunk, clock=lambda: at("2026-01-01T19:00Z")
    )
    assert [
        (c.kwargs["chat_id"], c.kwargs["text"])
        for c in api.send_message.await_args_list
    ] == [(42, "urgent 1"), (43, "urgent 7")]
    assert "discarded" in await tasks.command(OWNER, "/quiet drop 2")
    assert "No waiting" in await tasks.command(OWNER, "/quiet drop 2")
    await tasks.command(OWNER, "/task delete 3 1")
    await tasks.conn.execute(
        "UPDATE telegram_outbox SET expires=? WHERE event='watch:4'",
        (at("2026-01-02T02:00Z"),),
    )

    async def revoked(chat: int) -> bool:
        return False

    await tasks.conn.execute(
        "UPDATE telegram_outbox SET due=? WHERE event='watch:5'",
        (at("2026-01-02T04:00Z"),),
    )
    await q.drain(
        "bot", allowed, bot._send_chunk, clock=lambda: at("2026-01-02T02:30Z")
    )
    await q.drain(
        "bot", revoked, bot._send_chunk, clock=lambda: at("2026-01-02T05:00Z")
    )
    states = await tasks._fetch_all("SELECT state FROM telegram_outbox ORDER BY event")
    assert [r["state"] for r in states] == [
        "delivered",
        "cancelled",
        "cancelled",
        "expired",
        "denied",
        "delivered",
        "delivered",
    ]
