"""Unit tests for reminder tools."""

from datetime import UTC, datetime
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock, patch
from zoneinfo import ZoneInfo

import pytest
from conftest import MockState, MockToolContext

from blacki.features.reminders.storage import Reminder
from blacki.features.reminders.tools import (
    _build_reminder_schedule,
    _format_reminder,
    _parse_reminder_datetime,
    cancel_reminder,
    list_reminders,
    schedule_reminder,
)

NOW_UTC = datetime(2026, 4, 18, 10, 0, 0, tzinfo=UTC)


def _ctx(user_id: str | None = "telegram-chat-123") -> MagicMock:
    state = MockState({"user_id": user_id} if user_id is not None else {})
    return cast(MagicMock, MockToolContext(state=state, user_id=user_id))


def _reminder(**overrides: Any) -> Reminder:
    return Reminder(
        **{
            "id": 1,
            "user_id": "telegram-chat-123",
            "message": "Test reminder",
            "trigger_time": "2026-04-18T12:00:00+00:00",
            "created_at": "2026-04-18T10:00:00+00:00",
            **overrides,
        }
    )


@pytest.fixture
def mock_scheduler() -> MagicMock:
    scheduler = MagicMock()
    scheduler.schedule_reminder = AsyncMock(return_value=42)
    scheduler.get_user_reminders = AsyncMock(return_value=[])
    scheduler.delete_reminder = AsyncMock(return_value=True)
    return scheduler


class TestScheduleReminder:
    async def test_schedule_one_time_reminder(self, mock_scheduler: MagicMock) -> None:
        with (
            patch(
                "blacki.features.reminders.tools.get_scheduler",
                return_value=mock_scheduler,
            ),
            patch(
                "blacki.features.reminders.tools.get_app_timezone",
                return_value=ZoneInfo("UTC"),
            ),
            patch("blacki.features.reminders.tools.now_utc", return_value=NOW_UTC),
        ):
            res = await schedule_reminder(_ctx(), "Test reminder", "2026-04-18 12:00")
        assert res["status"] == "success"
        assert res["reminder_id"] == 42
        assert "Reminder scheduled" in res["message"]

    @pytest.mark.parametrize(
        ("user_id", "kwargs", "now", "expected"),
        [
            (
                None,
                {"message": "Test", "reminder_datetime": "2026-04-18 12:00"},
                NOW_UTC,
                "user not identified",
            ),
            (
                "telegram-chat-123",
                {"message": "x" * 501, "reminder_datetime": "2026-04-18 12:00"},
                NOW_UTC,
                "too long",
            ),
            (
                "telegram-chat-123",
                {"message": "Test", "reminder_datetime": "2026-04-18 12:00"},
                datetime(2026, 4, 18, 15, 0, 0, tzinfo=UTC),
                "must be in the future",
            ),
            (
                "telegram-chat-123",
                {"message": "Test", "reminder_datetime": "invalid datetime string"},
                NOW_UTC,
                "Could not understand the time",
            ),
        ],
    )
    async def test_schedule_validation_errors(
        self,
        mock_scheduler: MagicMock,
        user_id: str | None,
        kwargs: dict[str, Any],
        now: datetime,
        expected: str,
    ) -> None:
        with (
            patch(
                "blacki.features.reminders.tools.get_scheduler",
                return_value=mock_scheduler,
            ),
            patch("blacki.features.reminders.tools.now_utc", return_value=now),
        ):
            res = await schedule_reminder(tool_context=_ctx(user_id), **kwargs)
        assert res["status"] == "error"
        assert expected in res["message"]

    async def test_schedule_invalid_recurrence(self, mock_scheduler: MagicMock) -> None:
        with (
            patch(
                "blacki.features.reminders.tools.get_scheduler",
                return_value=mock_scheduler,
            ),
            patch(
                "blacki.features.reminders.tools._parse_recurring_schedule",
                side_effect=ValueError("Invalid cron"),
            ),
        ):
            res = await schedule_reminder(_ctx(), "Test", recurrence="invalid cron")
        assert res["status"] == "error" and "Invalid cron" in res["message"]

    async def test_schedule_exception(self, mock_scheduler: MagicMock) -> None:
        mock_scheduler.schedule_reminder.side_effect = Exception("DB error")
        with (
            patch(
                "blacki.features.reminders.tools.get_scheduler",
                return_value=mock_scheduler,
            ),
            patch(
                "blacki.features.reminders.tools.get_app_timezone",
                return_value=ZoneInfo("UTC"),
            ),
            patch("blacki.features.reminders.tools.now_utc", return_value=NOW_UTC),
        ):
            res = await schedule_reminder(_ctx(), "Test", "2026-04-18 12:00")
        assert res["status"] == "error" and "Failed to schedule" in res["message"]

    async def test_schedule_recurring_reminder(self, mock_scheduler: MagicMock) -> None:
        with (
            patch(
                "blacki.features.reminders.tools.get_scheduler",
                return_value=mock_scheduler,
            ),
            patch(
                "blacki.features.reminders.tools.get_app_timezone",
                return_value=MagicMock(key="UTC"),
            ),
            patch(
                "blacki.features.reminders.tools.validate_cron_expression",
                return_value="*/15 * * * *",
            ),
            patch(
                "blacki.features.reminders.tools.get_next_trigger_time",
                return_value=datetime(2026, 4, 18, 12, 0, tzinfo=UTC),
            ),
            patch("blacki.features.reminders.tools.now_utc", return_value=NOW_UTC),
        ):
            res = await schedule_reminder(_ctx(), "Test", recurrence="*/15 * * * *")
        assert (
            res["status"] == "success"
            and "Recurring reminder scheduled" in res["message"]
        )


class TestListAndCancelReminders:
    async def test_list_reminders_empty_and_populated(
        self, mock_scheduler: MagicMock
    ) -> None:
        with patch(
            "blacki.features.reminders.tools.get_scheduler", return_value=mock_scheduler
        ):
            empty = await list_reminders(_ctx())
            mock_scheduler.get_user_reminders.return_value = [_reminder()]
            populated = await list_reminders(_ctx())
        assert empty["status"] == "success" and empty["reminders"] == []
        assert "no scheduled reminders" in empty["message"]
        assert (
            populated["status"] == "success"
            and populated["count"] == 1
            and len(populated["reminders"]) == 1
        )

    async def test_list_reminders_errors(self, mock_scheduler: MagicMock) -> None:
        no_user = await list_reminders(_ctx(None))
        assert (
            no_user["status"] == "error" and "user not identified" in no_user["message"]
        )
        mock_scheduler.get_user_reminders.side_effect = Exception("DB error")
        with patch(
            "blacki.features.reminders.tools.get_scheduler", return_value=mock_scheduler
        ):
            err = await list_reminders(_ctx())
        assert err["status"] == "error" and "Failed to list" in err["message"]

    @pytest.mark.parametrize(
        ("deleted", "status", "expected"),
        [(True, "success", "cancelled"), (False, "error", "not found")],
    )
    async def test_cancel_reminder_results(
        self, mock_scheduler: MagicMock, deleted: bool, status: str, expected: str
    ) -> None:
        mock_scheduler.delete_reminder = AsyncMock(return_value=deleted)
        with patch(
            "blacki.features.reminders.tools.get_scheduler", return_value=mock_scheduler
        ):
            res = await cancel_reminder(_ctx(), reminder_id=42)
        assert res["status"] == status and expected in res["message"]

    async def test_cancel_reminder_errors(self, mock_scheduler: MagicMock) -> None:
        no_user = await cancel_reminder(_ctx(None), reminder_id=42)
        assert (
            no_user["status"] == "error" and "user not identified" in no_user["message"]
        )
        mock_scheduler.delete_reminder.side_effect = Exception("DB error")
        with patch(
            "blacki.features.reminders.tools.get_scheduler", return_value=mock_scheduler
        ):
            err = await cancel_reminder(_ctx(), reminder_id=42)
        assert err["status"] == "error" and "Failed to cancel" in err["message"]


class TestHelpers:
    @pytest.mark.parametrize(
        ("text", "expected_hour"), [("2026-04-18 12:00", 12), ("in 1 hour", 11)]
    )
    def test_parse_reminder_datetime(self, text: str, expected_hour: int) -> None:
        with (
            patch(
                "blacki.features.reminders.tools.get_app_timezone",
                return_value=ZoneInfo("UTC"),
            ),
            patch(
                "blacki.features.reminders.tools.naive_local_now",
                return_value=datetime(2026, 4, 18, 10, 0),
            ),
        ):
            res = _parse_reminder_datetime(text)
        assert (res.year, res.month, res.day, res.hour, res.minute) == (
            2026,
            4,
            18,
            expected_hour,
            0,
        )

    def test_parse_reminder_datetime_invalid_and_tz_aware(self) -> None:
        with (
            patch(
                "blacki.features.reminders.tools.get_app_timezone",
                return_value=ZoneInfo("UTC"),
            ),
            patch(
                "blacki.features.reminders.tools.naive_local_now",
                return_value=datetime(2026, 4, 18, 10, 0),
            ),
        ):
            with pytest.raises(ValueError, match="Could not parse"):
                _parse_reminder_datetime("invalid datetime")
            ny_dt = datetime(2026, 4, 18, 12, 0, tzinfo=ZoneInfo("America/New_York"))
            with patch(
                "blacki.features.reminders.tools.dateparser.parse", return_value=ny_dt
            ):
                assert _parse_reminder_datetime("2026-04-18 12:00").tzinfo == UTC

    def test_build_reminder_schedule_variants(self) -> None:
        with patch(
            "blacki.features.reminders.tools._parse_reminder_datetime",
            return_value=datetime(2026, 4, 18, 12, 0, tzinfo=UTC),
        ):
            one_time = _build_reminder_schedule("2026-04-18 12:00", None)
        assert (
            one_time["recurrence_rule"] is None
            and one_time["recurrence_text"] is None
            and one_time["timezone_name"] is None
        )

        with (
            patch(
                "blacki.features.reminders.tools.get_app_timezone",
                return_value=MagicMock(key="UTC"),
            ),
            patch(
                "blacki.features.reminders.tools.validate_cron_expression",
                return_value="*/15 * * * *",
            ),
            patch(
                "blacki.features.reminders.tools.get_next_trigger_time",
                return_value=datetime(2026, 4, 18, 12, 0, tzinfo=UTC),
            ),
        ):
            recurring = _build_reminder_schedule(None, "*/15 * * * *")
        assert (
            recurring["recurrence_rule"] == "*/15 * * * *"
            and "cron" in recurring["recurrence_text"]
        )

        with pytest.raises(ValueError, match="recurrence only"):
            _build_reminder_schedule("2026-04-18 12:00", "*/15 * * * *")
        with pytest.raises(ValueError, match="need reminder_datetime"):
            _build_reminder_schedule(None, None)
        with (
            patch(
                "blacki.features.reminders.tools.get_app_timezone",
                return_value=MagicMock(key="UTC"),
            ),
            patch(
                "blacki.features.reminders.tools.validate_cron_expression",
                side_effect=ValueError("Invalid cron"),
            ),
            pytest.raises(ValueError, match="Could not understand"),
        ):
            _build_reminder_schedule(None, "invalid cron")

    @pytest.mark.parametrize(
        ("overrides", "is_recurring", "schedule_type"),
        [
            ({}, False, "one_time"),
            (
                {
                    "recurrence_rule": "*/15 * * * *",
                    "recurrence_text": "every 15 minutes",
                },
                True,
                "recurring",
            ),
        ],
    )
    def test_format_reminder(
        self, overrides: dict[str, Any], is_recurring: bool, schedule_type: str
    ) -> None:
        with patch(
            "blacki.features.reminders.tools.format_stored_instant_for_display",
            return_value="2026-04-18 12:00:00 UTC",
        ):
            res = _format_reminder(_reminder(**overrides))
        assert (
            res["id"] == 1
            and res["is_recurring"] is is_recurring
            and res["schedule_type"] == schedule_type
        )
        if is_recurring:
            assert res["recurrence"] == "every 15 minutes"
