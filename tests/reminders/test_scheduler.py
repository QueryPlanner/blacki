"""Unit tests for reminder scheduler."""

from datetime import UTC, datetime
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import blacki.features.reminders.scheduler as scheduler_module
from blacki.features.reminders.scheduler import (
    ReminderScheduler,
    _is_stale_reminder,
    _parse_stored_trigger_time,
    get_scheduler,
)
from blacki.features.reminders.storage import Reminder

NOON = datetime(2026, 4, 18, 12, 0, 0, tzinfo=UTC)


def _rem(**overrides: Any) -> Reminder:
    return Reminder(
        **{
            "id": 1,
            "user_id": "telegram-chat-123456",
            "message": "Test",
            "trigger_time": "2026-04-18T12:00:00+00:00",
            "created_at": "2026-04-18T10:00:00+00:00",
            **overrides,
        }
    )


@pytest.fixture
def mock_storage() -> MagicMock:
    storage = MagicMock()
    storage.initialize = AsyncMock()
    storage.get_due_reminders = AsyncMock(return_value=[])
    storage.mark_sent = AsyncMock()
    storage.reschedule_reminder = AsyncMock()
    storage.add_reminder = AsyncMock(return_value=1)
    storage.get_user_reminders = AsyncMock(return_value=[])
    storage.delete_reminder = AsyncMock(return_value=True)
    return storage


@pytest.fixture
def scheduler(mock_storage: MagicMock) -> ReminderScheduler:
    with patch(
        "blacki.features.reminders.scheduler.get_storage", return_value=mock_storage
    ):
        sched = ReminderScheduler()
        sched.storage = mock_storage
        return sched


class TestReminderScheduler:
    async def test_start_stop_idempotent(
        self, scheduler: ReminderScheduler, mock_storage: MagicMock
    ) -> None:
        await scheduler.stop()  # no-op when not running
        await scheduler.start()
        await scheduler.start()  # idempotent
        mock_storage.initialize.assert_called_once()
        assert scheduler._running is True
        await scheduler.stop()
        assert scheduler._running is False

    async def test_crud_delegates(
        self, scheduler: ReminderScheduler, mock_storage: MagicMock
    ) -> None:
        mock_storage.add_reminder.return_value = 42
        mock_storage.get_user_reminders.return_value = [_rem(user_id="user1")]
        assert await scheduler.schedule_reminder("user1", "Test", NOON) == 42
        mock_storage.add_reminder.assert_called_once()
        assert [r.message for r in await scheduler.get_user_reminders("user1")] == [
            "Test"
        ]
        assert await scheduler.delete_reminder(42, "user1") is True

    def test_callback_raises_if_not_set(self, scheduler: ReminderScheduler) -> None:
        with pytest.raises(RuntimeError, match="Callback not set"):
            _ = scheduler.callback

    async def test_send_one_time_and_recurring_and_error(
        self, scheduler: ReminderScheduler, mock_storage: MagicMock
    ) -> None:
        cb = AsyncMock()
        scheduler.set_callback(cb)

        one_time = _rem()
        await scheduler._send_reminder(one_time)
        cb.assert_called_once_with(one_time)
        mock_storage.mark_sent.assert_called_once_with(1)

        recurring = _rem(recurrence_rule="*/15 * * * *", timezone_name="UTC")
        await scheduler._send_reminder(recurring)
        mock_storage.reschedule_reminder.assert_called_once()

        mock_storage.mark_sent.reset_mock()
        cb.side_effect = Exception("Callback error")
        await scheduler._send_reminder(one_time)
        mock_storage.mark_sent.assert_called_once_with(1)

    async def test_no_id_guards(
        self, scheduler: ReminderScheduler, mock_storage: MagicMock
    ) -> None:
        cb = AsyncMock()
        scheduler.set_callback(cb)
        no_id = _rem(id=None)
        await scheduler._send_reminder(no_id)
        cb.assert_not_called()

        await scheduler._handle_stale_reminder(no_id, NOON)
        mock_storage.mark_sent.assert_not_called()

        with pytest.raises(ValueError, match="must have an ID"):
            await scheduler._complete_reminder_delivery(no_id)
        with pytest.raises(ValueError, match="must have an ID"):
            await scheduler._reschedule_recurring_reminder(
                _rem(id=None, recurrence_rule="*/15 * * * *", timezone_name="UTC")
            )

    async def test_check_and_send_handles_exception_and_empty(
        self, scheduler: ReminderScheduler, mock_storage: MagicMock
    ) -> None:
        await scheduler._check_and_send_reminders()
        mock_storage.mark_sent.assert_not_called()

        mock_storage.get_due_reminders.side_effect = Exception("DB error")
        await scheduler._check_and_send_reminders()

    @pytest.mark.parametrize(
        ("reminders", "expect_cb", "expect_sent"),
        [
            ([_rem(id=1, trigger_time="2026-04-18T10:00:00+00:00"), _rem(id=2)], 1, 2),
            ([_rem(id=1, trigger_time="2026-04-18T10:00:00+00:00")], 0, 1),
            ([_rem(id=1)], 1, 1),
        ],
    )
    async def test_check_and_send_stale_and_fresh(
        self,
        scheduler: ReminderScheduler,
        mock_storage: MagicMock,
        reminders: list[Reminder],
        expect_cb: int,
        expect_sent: int,
    ) -> None:
        cb = AsyncMock()
        scheduler.set_callback(cb)
        mock_storage.get_due_reminders.return_value = reminders
        with patch("blacki.features.reminders.scheduler.now_utc", return_value=NOON):
            await scheduler._check_and_send_reminders()
        assert cb.call_count == expect_cb
        assert mock_storage.mark_sent.call_count == expect_sent


@pytest.mark.parametrize(
    ("raw", "hour", "minute"),
    [
        ("2026-04-18T12:00:00Z", 12, 0),
        ("2026-04-18T12:00:00+00:00", 12, 0),
        ("2026-04-18T18:00:00+05:30", 12, 30),
        ("2026-04-18T12:00:00", 12, 0),
    ],
)
def test_parse_stored_trigger_time(raw: str, hour: int, minute: int) -> None:
    res = _parse_stored_trigger_time(raw)
    assert (res.year, res.month, res.day, res.hour, res.minute, res.tzinfo) == (
        2026,
        4,
        18,
        hour,
        minute,
        UTC,
    )


@pytest.mark.parametrize(
    ("trigger", "now_min", "expected"),
    [
        ("2026-04-18T12:00:30+00:00", 0, False),
        ("2026-04-18T12:00:00+00:00", 5, False),
        ("2026-04-18T12:00:00+00:00", 30, True),
    ],
)
def test_is_stale_reminder(trigger: str, now_min: int, expected: bool) -> None:
    assert (
        _is_stale_reminder(trigger, datetime(2026, 4, 18, 12, now_min, tzinfo=UTC))
        is expected
    )


def test_get_scheduler_singleton() -> None:
    scheduler_module._scheduler = None
    try:
        with patch(
            "blacki.features.reminders.scheduler.get_storage", return_value=MagicMock()
        ):
            assert get_scheduler() is get_scheduler()
    finally:
        scheduler_module._scheduler = None
