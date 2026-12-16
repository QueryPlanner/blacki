"""Real SQLite handoff, restart and competing delivery checks."""

import asyncio
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from test_telegram_bot import RecordingRuntime, _make_bot, _msg, _update

from blacki.core.storage.sqlite import create_connection
from blacki.features.reminders.scheduler import ReminderScheduler
from blacki.features.reminders.storage import Reminder, SqliteReminderStorage
from blacki.surfaces.telegram.api import TelegramApiError
from blacki.surfaces.telegram.inbox import TelegramInbox
from blacki.surfaces.telegram.outbox import Outbox
from blacki.surfaces.telegram.types import Update


@pytest.fixture
async def queues(tmp_path: Path) -> AsyncIterator[tuple[Outbox, SqliteReminderStorage]]:
    conn = await create_connection(tmp_path / "test.db")
    lock = asyncio.Lock()
    box = Outbox(conn, lock)
    storage = SqliteReminderStorage(conn, lock)
    await storage.initialize()
    await box.initialize()
    try:
        yield box, storage
    finally:
        await conn.close()


async def allowed(chat: int) -> bool:
    return chat != 999


class _WaitingRuntime(RecordingRuntime):
    """Hold the model boundary open while the real Telegram worker shuts down."""

    def __init__(self) -> None:
        super().__init__()
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    async def run_user_turn(self, **kwargs: Any) -> str:
        response = await super().run_user_turn(**kwargs)
        self.started.set()
        await self.release.wait()
        assert not self.closed
        return response


def _private_prompt(sender: int = 123) -> Update:
    return _update(
        _msg(
            "sensitive question",
            from_user={"id": sender, "is_bot": False, "first_name": "Test"},
            thread_id=8,
        ),
        update_id=42,
    )


async def test_shutdown_stops_polling_then_finishes_a_reply_once(
    queues: tuple[Outbox, SqliteReminderStorage],
) -> None:
    box, _ = queues
    runtime = _WaitingRuntime()
    bot, _, api = _make_bot(runtime=runtime)
    bot._outbox = box
    inbox = TelegramInbox(box.conn, box._lock)
    await inbox.initialize()
    bot._inbox = inbox
    await inbox.admit(bot._bot_id, _private_prompt())
    polling_stopped = asyncio.Event()

    async def poll(**kwargs: Any) -> None:
        try:
            await asyncio.Event().wait()
        finally:
            polling_stopped.set()

    api.get_updates.side_effect = poll
    async with asyncio.timeout(3):
        await bot.start_polling()
        await runtime.started.wait()
        stop = asyncio.create_task(bot.stop())
        await polling_stopped.wait()
        assert (bot._running, runtime.closed) == (False, False)
        api.close.assert_not_awaited()
        runtime.release.set()
        await stop
    assert runtime.closed and not bot._turn_tasks and not bot._background_tasks
    api.close.assert_awaited_once()
    assert await inbox._fetch_one("SELECT state,payload FROM telegram_inbox") == {
        "state": "handled",
        "payload": None,
    }
    # A reply may be handed off just before the worker stops taking new claims.
    await box.recover(bot._bot_id)
    await box.drain(bot._bot_id, allowed, bot._send_chunk)
    api.send_message.assert_awaited_once()
    assert api.send_message.await_args.kwargs["text"] == "Test response"
    assert len(runtime.run_user_turn_calls) == 1


@pytest.mark.parametrize(
    "outcome", ["notify", "revoked", "wrong_sender", "storage_error", "sent"]
)
async def test_forced_stop_retires_the_turn_without_replaying_it(
    queues: tuple[Outbox, SqliteReminderStorage],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    outcome: str,
) -> None:
    monkeypatch.setattr("blacki.surfaces.telegram.bot._TURN_DRAIN_SECONDS", 0)
    box, _ = queues
    runtime = _WaitingRuntime()
    bot, _, api = _make_bot(runtime=runtime)
    bot._outbox = box
    inbox = TelegramInbox(box.conn, box._lock)
    await inbox.initialize()
    bot._inbox = inbox
    item = _private_prompt(456 if outcome == "wrong_sender" else 123)
    await inbox.admit(bot._bot_id, item)
    api.get_updates.side_effect = asyncio.CancelledError
    if outcome == "sent":
        await box.enqueue(bot._bot_id, "update:42", 123, 8, ["Prior reply"])
        await box.drain(bot._bot_id, allowed, bot._send_chunk)
    if outcome == "storage_error":
        await box.conn.execute("""
            CREATE TRIGGER reject_notice BEFORE INSERT ON telegram_outbox
            BEGIN SELECT RAISE(ABORT, 'sensitive failure'); END
        """)
    async with asyncio.timeout(3):
        await bot.start_polling()
        await runtime.started.wait()
        await bot.stop()
    await inbox.recover(bot._bot_id)
    await inbox.admit(bot._bot_id, item)
    assert not await inbox.pending(bot._bot_id)
    assert await inbox._fetch_one("SELECT state,payload FROM telegram_inbox") == {
        "state": "interrupted",
        "payload": None,
    }
    assert "sensitive" not in caplog.text
    assert "Telegram turn interrupted by shutdown" in caplog.text
    assert len(runtime.run_user_turn_calls) == 1
    if outcome in {"storage_error", "wrong_sender"}:
        assert not await box._fetch_all("SELECT * FROM telegram_outbox")
        api.send_message.assert_not_awaited()
        return
    if outcome != "sent":
        [notice] = await box._fetch_all("SELECT * FROM telegram_outbox")
        assert notice["event"] == "update:42"
        assert 0 < notice["expires"] - time.time() <= 120
        assert "sensitive" not in notice["parts"]

    async def authorized(chat: int) -> bool:
        return chat == 123 and outcome != "revoked"

    await box.recover(bot._bot_id)
    for _ in range(2):
        await box.drain(bot._bot_id, authorized, bot._send_chunk)
    if outcome == "revoked":
        api.send_message.assert_not_awaited()
    else:
        api.send_message.assert_awaited_once()
        kwargs = api.send_message.await_args.kwargs
        assert (kwargs["chat_id"], kwargs["message_thread_id"]) == (123, 8)
        expected = "Prior reply" if outcome == "sent" else "before retrying"
        assert expected in kwargs["text"]


async def test_shutdown_does_not_claim_a_reply_waiting_for_the_database(
    queues: tuple[Outbox, SqliteReminderStorage],
) -> None:
    box, _ = queues
    bot, _, api = _make_bot()
    authorized = asyncio.Event()
    await box.enqueue("bot", "event", 123, None, ["reply"])

    async def hold_claim(chat: int) -> bool:
        await box._lock.acquire()
        authorized.set()
        return True

    async with asyncio.timeout(3):
        worker = asyncio.create_task(box.drain("bot", hold_claim, bot._send_chunk))
        await authorized.wait()
        box.stop_after_send()
        box._lock.release()
        await worker
    api.send_message.assert_not_awaited()
    assert await box._fetch_one("SELECT state FROM telegram_outbox") == {
        "state": "pending"
    }


@pytest.mark.parametrize("hang", [False, True])
async def test_shutdown_bounds_a_claimed_send_and_preserves_unclaimed_parts(
    queues: tuple[Outbox, SqliteReminderStorage],
    monkeypatch: pytest.MonkeyPatch,
    hang: bool,
) -> None:
    box, _ = queues
    bot, _, api = _make_bot()
    bot._outbox = box
    api.get_updates.side_effect = asyncio.CancelledError
    sending = asyncio.Event()
    release = asyncio.Event()
    if hang:
        monkeypatch.setattr("blacki.surfaces.telegram.bot._DELIVERY_STOP_SECONDS", 0)

    async def send(**kwargs: Any) -> None:
        sending.set()
        await release.wait()
        api.close.assert_not_awaited()

    api.send_message.side_effect = send
    await box.enqueue(bot._bot_id, "update:42", 123, None, ["one", "two"])
    async with asyncio.timeout(3):
        await bot.start_polling()
        await sending.wait()
        stop = asyncio.create_task(bot.stop())
        await box.wake.wait()
        if not hang:
            release.set()
        await stop
    assert api.send_message.await_count == 1
    await box.recover(bot._bot_id)
    assert await box._fetch_one("SELECT state,part FROM telegram_outbox") == (
        {"state": "unknown", "part": 0} if hang else {"state": "pending", "part": 1}
    )
    api.send_message.side_effect = None
    await box.drain(bot._bot_id, allowed, bot._send_chunk)
    assert [c.kwargs["text"] for c in api.send_message.await_args_list] == (
        ["one"] if hang else ["one", "two"]
    )


async def test_cancelled_miniapp_prompt_is_not_a_telegram_update(
    queues: tuple[Outbox, SqliteReminderStorage],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    box, _ = queues
    runtime = _WaitingRuntime()
    bot, _, api = _make_bot(runtime=runtime)
    bot._outbox = box
    monkeypatch.setattr("blacki.surfaces.telegram.bot._TURN_DRAIN_SECONDS", 0)
    async with asyncio.timeout(3):
        await bot.submit_miniapp_prompt(123, "short question")
        await runtime.started.wait()
        await bot.stop()
    assert not await box._fetch_all("SELECT * FROM telegram_outbox")
    api.send_message.assert_awaited_once_with(
        chat_id=123, text="From the app: short question"
    )


async def test_resume_in_order_after_rate_limit(
    queues: tuple[Outbox, SqliteReminderStorage], tmp_path: Path
) -> None:
    q, _ = queues
    bot, rt, api = _make_bot()
    await q.enqueue("b", "u", 42, 8, ["one", "two", "three"])
    await q.enqueue("b", "u", 1, None, ["other"])
    db = await create_connection(tmp_path / "test.db")
    other = Outbox(db, asyncio.Lock())
    await other.initialize()
    try:
        await other.recover("b")
        api.send_message.side_effect = [
            None,
            TelegramApiError("slow", 429, 40),
            TelegramApiError("can't parse entities", 400),
            None,
            None,
        ]
        await other.drain("b", allowed, bot._send_chunk)
        await q.drain("b", allowed, bot._send_chunk)
        assert api.send_message.await_count == 2
        [row] = await q._fetch_all("SELECT * FROM telegram_outbox")
        assert row["part"] == 1 and row["due"] >= int(time.time()) + 39
        await db.execute("UPDATE telegram_outbox SET due=0")
        await asyncio.gather(
            *(box.drain("b", allowed, bot._send_chunk) for box in (q, other))
        )
        calls = api.send_message.await_args_list
        assert [c.kwargs["text"] for c in calls] == [
            "one",
            "two",
            "two",
            "two",
            "three",
        ]
        assert calls[3].kwargs["parse_mode"] is None
        assert {
            (c.kwargs["chat_id"], c.kwargs["message_thread_id"]) for c in calls
        } == {(42, 8)}
        assert not rt.run_user_turn_calls
        assert await q._fetch_one("SELECT state,parts FROM telegram_outbox") == {
            "state": "delivered",
            "parts": None,
        }
    finally:
        await db.close()


@pytest.mark.parametrize(
    ("error", "state"),
    [
        (httpx.ReadTimeout("sensitive"), "unknown"),
        (TelegramApiError("sensitive", 403), "failed"),
        (TelegramApiError("sensitive", 502), "unknown"),
        (httpx.ConnectError("sensitive"), "exhausted"),
    ],
)
async def test_terminal_delivery_states(
    queues: tuple[Outbox, SqliteReminderStorage],
    error: Exception,
    state: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    q, _ = queues
    bot, _, api = _make_bot()
    api.send_message.side_effect = error
    for key, chat, ttl in [
        ("a", 999, 20),
        ("b", 42, 0),
        ("c", 42, 100),
        ("d", 42, 100),
    ]:
        await q.enqueue("b", key, chat, None, ["sensitive"], lifetime=ttl)
    await q.conn.execute("UPDATE telegram_outbox SET state='sending' WHERE event='c'")
    await q.recover("b")
    for _ in range(6):
        await q.drain("b", allowed, bot._send_chunk)
        await q.conn.execute("UPDATE telegram_outbox SET due=0")
    assert api.send_message.await_count == (5 if state == "exhausted" else 1)
    rows = await q._fetch_all("SELECT state,parts FROM telegram_outbox ORDER BY event")
    assert [r["state"] for r in rows] == ["denied", "expired", "unknown", state]
    assert all(r["parts"] is None for r in rows)
    assert "sensitive" not in caplog.text


def reminder() -> Reminder:
    return Reminder(
        user_id="telegram-chat-42-thread-9",
        private_telegram=True,
        message="Review",
        trigger_time="2026-01-01T12:00:00+00:00",
        created_at="2026-01-01",
    )


async def test_single_execution_and_separate_delivery(
    queues: tuple[Outbox, SqliteReminderStorage],
) -> None:
    q, store = queues
    bot, rt, api = _make_bot()
    bot._outbox = q
    sched = ReminderScheduler(store)
    sched.set_callback(bot.handle_scheduled_reminder)
    r = reminder()
    r.id = await store.add_reminder(r)
    await asyncio.gather(sched._send_reminder(r), sched._send_reminder(r))
    assert len(rt.run_user_turn_calls) == 1
    assert not await store.get_due_reminders()
    assert not (await store.get_user_reminders(r.user_id, True))[0].is_sent
    assert not api.send_message.await_count
    await q.recover(bot._bot_id)
    await q.drain(bot._bot_id, allowed, bot._send_chunk)
    assert (await store.get_user_reminders(r.user_id, True))[0].is_sent
    rt.run_user_turn_error = RuntimeError("private")
    r.recurrence_rule = "*/5 * * * *"
    r.id = await store.add_reminder(r)
    await asyncio.gather(sched._send_reminder(r), sched._send_reminder(r))
    assert len(rt.run_user_turn_calls) == 2
    assert api.send_message.await_count == 1
    [next_run] = await store.get_user_reminders(r.user_id)
    assert next_run.trigger_time > r.trigger_time and not next_run.is_sent
    assert await store._fetch_one(
        "SELECT state FROM reminder_runs WHERE occurrence=?", (r.occurrence,)
    ) == {"state": "failed"}
    await q.recover(bot._bot_id)
    await sched._send_reminder(r)
    assert api.send_message.await_count == 1


async def test_revocation_expiry_and_worker(
    queues: tuple[Outbox, SqliteReminderStorage],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    q, store = queues
    bot, _, api = _make_bot()
    bot._outbox = q
    r = reminder()
    r.private_telegram = False
    r.id = await store.add_reminder(r)
    assert await store.claim(r, None, "running")
    await bot.handle_scheduled_reminder(r)
    await q.drain(bot._bot_id, allowed, bot._send_chunk)
    assert "Review" in api.send_message.await_args.kwargs["text"]
    bot.config.telegram_access_code = "new"
    with pytest.raises(PermissionError):
        await bot.handle_scheduled_reminder(r)
    bot.config.telegram_access_code = None
    await q.enqueue(bot._bot_id, "reminder:missing", 999, None, ["x"])
    await q.drain(bot._bot_id, allowed, bot._send_chunk)
    await q.enqueue(bot._bot_id, "live", 42, None, ["ok"])
    api.get_updates.side_effect = asyncio.CancelledError
    monkeypatch.setattr("blacki.surfaces.telegram.outbox.RETRY_POLL_SECONDS", 0.01)
    await bot.start_polling()
    try:
        async with asyncio.timeout(3):
            while api.send_message.await_count < 2:
                await asyncio.sleep(0.01)
            await q.conn.execute("DROP TABLE telegram_outbox")
            while "Outbox unavailable" not in caplog.text:
                await asyncio.sleep(0.02)
    finally:
        await bot.stop()


async def test_interactive_reply_is_queued_once(
    queues: tuple[Outbox, SqliteReminderStorage],
) -> None:
    q, _ = queues
    bot, rt, api = _make_bot()
    bot._outbox = q
    await bot._safe_handle_update(_update(text="once", update_id=12))
    assert not api.send_message.await_count
    entered = asyncio.Event()
    release = asyncio.Event()

    async def delayed(chat: int) -> bool:
        entered.set()
        await release.wait()
        return True

    contender = asyncio.create_task(q.drain(bot._bot_id, delayed, bot._send_chunk))
    async with asyncio.timeout(3):
        await entered.wait()
    await q.drain(bot._bot_id, allowed, bot._send_chunk)
    release.set()
    await contender
    assert len(rt.run_user_turn_calls) == api.send_message.await_count == 1


async def test_deferred_order_and_cancelled_occurrence(
    queues: tuple[Outbox, SqliteReminderStorage],
) -> None:
    q, store = queues
    bot, _, api = _make_bot()
    r = reminder()
    r.id = await store.add_reminder(r)
    assert await store.claim(r, None, "running")
    await q.enqueue("b", r.occurrence, 42, 9, ["old"])
    await q.enqueue("b", "first", 42, None, ["one", "two"])
    await q.enqueue("b", "second", 42, None, ["three"])
    api.send_message.side_effect = [
        TelegramApiError("slow", 429, 60),
        None,
        TelegramApiError("slow", 429, 60),
        None,
        None,
        None,
    ]
    await q.drain("b", allowed, bot._send_chunk)
    assert await store.delete_reminder(r.id, r.user_id)
    await q.enqueue("b", "other", 42, 8, ["other"])
    await q.drain("b", allowed, bot._send_chunk)
    assert api.send_message.await_args.kwargs["text"] == "other"
    await q.conn.execute("UPDATE telegram_outbox SET due=0")
    await q.drain("b", allowed, bot._send_chunk)
    await q.drain("b", allowed, bot._send_chunk)
    assert [c.kwargs["text"] for c in api.send_message.await_args_list] == [
        "old",
        "one",
        "two",
        "other",
        "two",
        "three",
    ]
    assert await q._fetch_one("SELECT state FROM reminder_runs") == {
        "state": "cancelled"
    }
