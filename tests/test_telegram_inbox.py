"""Exercise durable Telegram intake with real SQLite and HTTP boundaries."""

import asyncio
import json
import sqlite3
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx
import pytest
from test_telegram_access import _callback_update, _update
from test_telegram_bot import _make_bot, _msg

from blacki.core.storage.sqlite import create_connection
from blacki.surfaces.telegram.access import TelegramAccessStorage
from blacki.surfaces.telegram.inbox import TelegramInbox
from blacki.surfaces.telegram.types import Update


@pytest.fixture
async def inbox(tmp_path: Path) -> AsyncIterator[TelegramInbox]:
    conn = await create_connection(tmp_path / "updates.db")
    queue = TelegramInbox(conn, asyncio.Lock())
    await queue.initialize()
    try:
        yield queue
    finally:
        await conn.close()


def event(n: int) -> Update:
    return Update(update_id=n, message=_msg("hello", message_id=n, thread_id=n))


async def allowed(_: Update) -> bool:
    return True


async def test_write_failure_does_not_ack_the_unsaved_batch(
    inbox: TelegramInbox, caplog: pytest.LogCaptureFixture
) -> None:
    bot, runtime, api = _make_bot()
    bot._inbox = inbox
    await inbox.conn.execute("""
        CREATE TRIGGER disk_full BEFORE INSERT ON telegram_inbox
        WHEN NEW.update_id=2 BEGIN SELECT RAISE(ABORT, 'disk full'); END
    """)
    offsets = []

    async def receive(**params: Any) -> list[Update]:
        offsets.append(params["offset"])
        if len(offsets) == 1:
            return [event(1), event(2), event(3)]
        if len(offsets) == 2:
            await inbox.conn.execute("DROP TRIGGER disk_full")
            return [event(2), event(3)]
        if len(offsets) == 3:
            return [event(3)]
        raise asyncio.CancelledError

    api.get_updates.side_effect = receive
    with patch("asyncio.sleep", autospec=True):
        await bot.start_polling()
        assert bot._polling_task
        with pytest.raises(asyncio.CancelledError):
            await bot._polling_task
        await asyncio.gather(*bot._background_tasks)
    assert offsets == [0, 2, 4, 4]
    assert sorted(c["locator"].user_id for c in runtime.run_user_turn_calls) == [
        f"telegram-chat-123-thread-{i}" for i in (1, 2, 3)
    ]
    assert await inbox.pending(bot._bot_id) == []
    assert "disk full" not in caplog.text
    await bot.stop()


async def test_pending_rows_with_scheduled_handlers_are_not_spawned_twice(
    inbox: TelegramInbox,
) -> None:
    bot, runtime, api = _make_bot()
    bot._inbox = inbox
    await inbox.admit(bot._bot_id, event(1))
    bot._dispatched.add(1)
    api.get_updates.side_effect = asyncio.CancelledError()
    bot._running = True
    with pytest.raises(asyncio.CancelledError):
        await bot._polling_loop()
    assert not bot._background_tasks and not runtime.run_user_turn_calls
    assert await inbox.pending(bot._bot_id) == [event(1)]
    await bot.stop()


async def test_restart_claims_and_payload_cleanup(
    inbox: TelegramInbox, tmp_path: Path
) -> None:
    item = event(1)
    assert item.message
    item.message.reply_to_message = _msg("/start private-code")
    await inbox.admit("first", item)
    await inbox.admit("second", item)
    await inbox.admit("first", item)
    db = await create_connection(tmp_path / "updates.db")
    recovered = TelegramInbox(db, asyncio.Lock())
    await recovered.initialize()
    try:
        await recovered.recover("first")
        [pending] = await recovered.pending("first")
        assert "private-code" not in pending.model_dump_json()
        handled = []

        async def run(update: Update) -> None:
            handled.append(update.update_id)

        await asyncio.gather(
            *(
                q.dispatch("first", pending, run, authorize=allowed)
                for q in (recovered, inbox)
            )
        )
        assert handled == [1]
        assert len(await recovered.pending("second")) == 1
        await recovered.admit("first", item)
        assert await recovered.pending("first") == []
        row = await recovered._fetch_one(
            "SELECT state,payload FROM telegram_inbox WHERE bot_id='first'"
        )
        assert row == {"state": "handled", "payload": None}
    finally:
        await db.close()


async def test_do_not_replay_interrupted_failed_or_expired_work(
    inbox: TelegramInbox,
) -> None:
    for i in range(1, 8):
        await inbox.admit("a", event(i))
    await inbox.conn.executescript("""
        UPDATE telegram_inbox SET state='handling' WHERE update_id=1;
        UPDATE telegram_inbox SET payload='invalid' WHERE update_id=2;
        UPDATE telegram_inbox SET received=unixepoch()-86401 WHERE update_id=3;
        UPDATE telegram_inbox SET received=unixepoch()-172801 WHERE update_id=4;
    """)
    await inbox.recover("a")
    assert [u.update_id for u in await inbox.pending("a")] == [5, 6, 7]

    async def fail(update: Update) -> None:
        if update.update_id == 5:
            raise asyncio.CancelledError
        raise RuntimeError

    with pytest.raises(asyncio.CancelledError):
        await inbox.dispatch("a", event(5), fail, authorize=allowed)
    await inbox.dispatch("a", event(6), fail, authorize=allowed)

    async def unavailable(_: Update) -> bool:
        raise sqlite3.OperationalError()

    await inbox.dispatch("a", event(7), fail, authorize=unavailable)
    assert await inbox.pending("a") == [event(7)]
    states = await inbox._fetch_all(
        "SELECT state FROM telegram_inbox ORDER BY update_id"
    )
    assert [s["state"] for s in states] == [
        "uncertain",
        "invalid",
        "expired",
        "interrupted",
        "uncertain",
        "pending",
    ]


async def test_recheck_access_after_admission_and_exclude_login(
    inbox: TelegramInbox,
) -> None:
    bot, runtime, api = _make_bot()
    bot.config.telegram_access_code = "private-code"
    bot._inbox = inbox
    storage = TelegramAccessStorage(inbox.conn, asyncio.Lock())
    await storage.initialize()
    bot.access_storage = storage
    await storage.grant(
        42, source="passphrase", access_code_fingerprint=bot._access_code_fingerprint()
    )
    assert await bot._can_resume(_update("normal"))
    assert not await bot._can_resume(_update("other", sender_id=7))
    assert not await bot._can_resume(_callback_update(message=None))
    assert await bot._can_resume(
        _callback_update(message=_msg("login", chat_id=42).model_dump())
    )
    await inbox.admit(bot._bot_id, _update("sensitive"))
    bot.config.telegram_access_code = "rotated"
    denied = _update("denied", chat_type="group")
    api.get_updates.side_effect = [
        [_update("/start wrong"), denied],
        asyncio.CancelledError(),
    ]
    bot._running = True
    with pytest.raises(asyncio.CancelledError):
        await bot._polling_loop()
    await asyncio.gather(*bot._background_tasks)
    assert not runtime.run_user_turn_calls
    assert await inbox._fetch_all("SELECT state,payload FROM telegram_inbox") == [
        {"state": "denied", "payload": None}
    ]
    await storage.conn.execute("DROP TABLE telegram_access")
    with pytest.raises(sqlite3.OperationalError):
        await bot._authorize_update(_update("private"), admitting=True)


async def test_bad_payload_cannot_block_valid_neighbor(
    caplog: pytest.LogCaptureFixture,
) -> None:
    bot, _, _ = _make_bot(attach_api=False)

    def receive(request: httpx.Request) -> httpx.Response:
        assert json.loads(request.content)["offset"] == 1
        return httpx.Response(
            200,
            json={
                "ok": True,
                "result": [
                    {"update_id": 1, "message": {"text": "sensitive"}},
                    None,
                    {"update_id": 2},
                ],
            },
        )

    bot.api._client = httpx.AsyncClient(transport=httpx.MockTransport(receive))
    try:
        assert await bot.api.get_updates(offset=1) == [
            Update(update_id=1),
            Update(update_id=2),
        ]
        assert "sensitive" not in caplog.text
    finally:
        await bot.stop()
