# mypy: disable-error-code="no-untyped-def"
"""Unit tests for reminder storage."""

import asyncio
import logging
from typing import Any

import aiosqlite
import pytest

from blacki.container import reset_container_for_tests, set_container_from_connection
from blacki.features.reminders.storage import (
    DUE_REMINDERS_FETCH_LIMIT,
    Reminder,
    SqliteReminderStorage,
    get_storage,
)


def _rem(**overrides: Any) -> Reminder:
    return Reminder(
        **{
            "user_id": "user1",
            "message": "Test",
            "trigger_time": "2026-04-18T12:00:00+00:00",
            "created_at": "2026-04-18T10:00:00+00:00",
            **overrides,
        }
    )


@pytest.fixture
async def conn():
    c = await aiosqlite.connect(":memory:", isolation_level=None)
    c.row_factory = aiosqlite.Row
    yield c
    await c.close()


@pytest.fixture
def lock():
    return asyncio.Lock()


@pytest.fixture
async def storage(conn, lock):
    s = SqliteReminderStorage(conn, lock)
    await s.initialize()
    yield s
    await s.close()


class TestReminder:
    def test_creates_reminder_and_is_recurring(self) -> None:
        r = _rem(id=1, user_id="telegram-chat-123", message="Test reminder")
        assert (r.id, r.user_id, r.message, r.is_sent, r.is_recurring) == (
            1,
            "telegram-chat-123",
            "Test reminder",
            False,
            False,
        )
        assert _rem(recurrence_rule="*/15 * * * *").is_recurring is True


class TestSqliteReminderStorage:
    async def test_initialize_idempotent_and_close(self, conn, lock) -> None:
        s = SqliteReminderStorage(conn, lock)
        await s.initialize()
        await s.initialize()
        assert s.is_initialized is True
        row = await (
            await conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='reminders'"
            )
        ).fetchone()
        assert row is not None
        await s.close()
        assert s.is_initialized is False

    async def test_add_reminder_omits_message_from_logs(
        self, storage, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.INFO)
        rid = await storage.add_reminder(_rem(message="private-shopping-reminder"))
        assert rid == 1
        assert "private-shopping-reminder" not in caplog.text

    async def test_get_due_reminders_and_limit(self, storage) -> None:
        for i in range(DUE_REMINDERS_FETCH_LIMIT + 10):
            await storage.add_reminder(
                _rem(message=f"Test {i}", trigger_time="2020-01-01T00:00:00+00:00")
            )
        result = await storage.get_due_reminders()
        assert len(result) == DUE_REMINDERS_FETCH_LIMIT
        assert result[0].message == "Test 0"

    async def test_mark_sent_reschedule_and_user_filtering(self, storage) -> None:
        rid = await storage.add_reminder(_rem())
        assert [r.message for r in await storage.get_user_reminders("user1")] == [
            "Test"
        ]

        await storage.mark_sent(rid)
        assert await storage.get_user_reminders("user1") == []
        sent_rows = await storage.get_user_reminders("user1", include_sent=True)
        assert len(sent_rows) == 1 and sent_rows[0].is_sent is True

        await storage.reschedule_reminder(rid, "2026-04-19T12:00:00+00:00")
        rows = await storage.get_user_reminders("user1")
        assert rows[0].trigger_time == "2026-04-19T12:00:00+00:00"
        assert rows[0].is_sent is False

    async def test_delete_reminder_cases(self, storage) -> None:
        rid = await storage.add_reminder(_rem())
        assert await storage.delete_reminder(999, "user1") is False
        assert await storage.delete_reminder(rid, "user2") is False
        assert len(await storage.get_user_reminders("user1")) == 1
        assert await storage.delete_reminder(rid, "user1") is True
        assert await storage.get_user_reminders("user1") == []


class TestGetStorage:
    async def test_get_storage_lifecycle(self, conn, lock) -> None:
        container = set_container_from_connection(conn, lock)
        try:
            with pytest.raises(RuntimeError, match="Reminder storage not initialized"):
                get_storage()
            await container.reminder_storage.initialize()
            assert get_storage() is container.reminder_storage
        finally:
            reset_container_for_tests()


class TestWikiReviewColumnRetirement:
    async def test_no_wiki_owner_in_model_or_new_schema(self, storage, conn) -> None:
        assert "wiki_owner" not in Reminder.model_fields
        async with conn.execute("PRAGMA table_info(reminders)") as cursor:
            columns = {row[1] for row in await cursor.fetchall()}
        assert "wiki_owner" not in columns

    async def test_legacy_column_is_left_alone_and_nullable(
        self, lock, tmp_path
    ) -> None:
        legacy = await aiosqlite.connect(tmp_path / "tools.db", isolation_level=None)
        legacy.row_factory = aiosqlite.Row
        try:
            await legacy.execute("""
                CREATE TABLE reminders (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL, message TEXT NOT NULL,
                    trigger_time TEXT NOT NULL, is_sent INTEGER NOT NULL DEFAULT 0,
                    recurrence_rule TEXT, recurrence_text TEXT,
                    timezone_name TEXT, created_at TEXT NOT NULL, wiki_owner INTEGER
                )
            """)
            await legacy.execute(
                "INSERT INTO reminders (user_id, message, trigger_time, created_at, "
                "wiki_owner) VALUES ('telegram-chat-12', 'Old review', "
                "'2026-11-09T18:00:00+00:00', '2026-11-09T12:00:00+00:00', 12)"
            )
            s = SqliteReminderStorage(legacy, lock)
            await s.initialize()
            reminders = await s.get_user_reminders("telegram-chat-12")
            assert [r.message for r in reminders] == ["Old review"]
            assert reminders[0].private_telegram is None

            new_id = await s.add_reminder(
                _rem(
                    user_id="telegram-chat-12",
                    message="New reminder",
                    trigger_time="2020-11-10T18:00:00+00:00",
                    private_telegram=True,
                )
            )
            async with legacy.execute(
                "SELECT wiki_owner FROM reminders WHERE id = ?", (new_id,)
            ) as cur:
                row = await cur.fetchone()
            assert row is not None and row[0] is None
            assert any(
                r.id == new_id and r.private_telegram is True
                for r in await s.get_due_reminders()
            )
        finally:
            await legacy.close()
