"""Exercise the authenticated control center against the real Telegram tables."""

from __future__ import annotations

import asyncio
import re
from collections.abc import AsyncIterator
from datetime import datetime
from zoneinfo import ZoneInfo

import pytest
from httpx import ASGITransport, AsyncClient

from blacki.container import AppContainer
from blacki.core.timezone import now_utc
from blacki.features.reminders.recurrence import fixed_clock
from blacki.features.reminders.storage import Reminder
from blacki.features.reminders.tools import _format_reminder
from blacki.surfaces.miniapp.config import MiniAppConfig
from blacki.surfaces.miniapp.control import _cadence
from blacki.surfaces.miniapp.routes import create_miniapp_app
from blacki.surfaces.miniapp.service import MiniAppService, hooks
from blacki.surfaces.telegram.outbox import Outbox
from blacki.surfaces.telegram.tasks import Owner, Tasks

from .conftest import make_init_data

_TELEGRAM = "123456:test"
_OWNER = Owner("verified-bot", 12345)
_PATH = "/miniapp/api/control"


@pytest.mark.parametrize(
    ("rule", "label"),
    [
        ("30 8 * * *", "Daily"),
        ("30 20 * * *", "Daily"),
        ("30 9 1 * *", "Monthly on the 1st"),
        ("0 0 02 * *", "Monthly on the 2nd"),
        ("0 0 11 * *", "Monthly on the 11th"),
        ("0 0 23 * *", "Monthly on the 23rd"),
        ("0 0 31 * *", "Monthly on the 31st"),
        ("20 19 * * 0", "Every Monday"),
        ("20 19 * * 1", "Every Tuesday"),
        ("20 19 * * SUN", "Every Sunday"),
        ("30 6 * * 0-4", "Weekdays"),
        ("30 6 * * sat-sun", "Weekends"),
        ("30 6 * * mon-wed,fri", "Mon, Tue, Wed, Fri"),
        ("30 6 * * 0-6", "Daily"),
        ("*/15 * * * *", "Custom schedule"),
        ("30 9 1 2 *", "Custom schedule"),
        ("30 9 1 * mon", "Custom schedule"),
        ("30 9 * * */2", "Custom schedule"),
    ],
)
def test_schedule_labels(rule: str, label: str) -> None:
    assert _cadence(rule, fixed_clock(rule)) == label


@pytest.fixture
async def control_client(wired_service: MiniAppService) -> AsyncIterator[AsyncClient]:
    async def allow(uid: int) -> bool:
        return uid == _OWNER.chat

    previous = hooks.authorize, hooks.control_bot_id
    hooks.authorize, hooks.control_bot_id = allow, _OWNER.bot
    app = create_miniapp_app(MiniAppConfig(), bot_token=_TELEGRAM)
    try:
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="https://private.test"
        ) as client:
            yield client
    finally:
        hooks.authorize, hooks.control_bot_id = previous


async def _seed(container: AppContainer) -> None:
    tasks = Tasks(container.conn, container.lock)
    outbox = Outbox(container.conn, container.lock)
    reminders = container.reminder_storage
    await tasks.initialize()
    await outbox.initialize()
    await reminders.initialize()
    await tasks.command(_OWNER, "/task new Plan train ride")
    await tasks.command(
        _OWNER, "/task checkpoint 1 v1 Fares ready | Pick seat | Window?"
    )
    await tasks.command(_OWNER, "/task new Find ticket")
    await tasks.command(_OWNER, "/task block 2 v1 integration")
    await tasks.create_watch(_OWNER, "/watch BTC INR below 5000 60 10", 2000000000)
    for other in [
        Owner("other", 12345),
        Owner(_OWNER.bot, 78),
        Owner(_OWNER.bot, 12345, 1),
    ]:
        await tasks.command(other, "/task new Hidden")
    for n, (owner, state) in enumerate(
        [
            (_OWNER, "pending"),
            (_OWNER, "approved"),
            (Owner("other", 12345), "pending"),
            (Owner(_OWNER.bot, 12345, 7), "pending"),
        ],
        10,
    ):
        await container.conn.execute(
            "INSERT INTO private_procedures(source,bot,chat,topic,kind,minutes,"
            "checks,body,state) VALUES(?,?,?,?,'spot',60,10,'Hidden',?)",
            (n, *owner.key, state),
        )
    for sub, private in [
        ("12345", True),
        ("12345", None),
        ("12345", False),
        ("12345-thread-1", True),
        ("54321", True),
    ]:
        reminder = Reminder(
            user_id="telegram-chat-" + sub,
            message="Water plants" if sub == "12345" and private else "Hidden",
            private_telegram=private,
            trigger_time="2026-12-15T03:00:00+00:00",
            recurrence_rule="30 8 * * *",
            recurrence_text="Daily",
            timezone_name="Asia/Kolkata",
            created_at="2026-12-12T08:00:00+00:00",
        )
        reminder.id = await reminders.add_reminder(reminder)
        await container.conn.commit()
        assert await reminders.claim(reminder, "2026-12-16T03:00:00+00:00", "failed")
    for n, (bot, chat, topic, event) in enumerate(
        [
            (_OWNER.bot, 12345, None, "reply"),
            (_OWNER.bot, 12345, 0, "reminder:"),
            (_OWNER.bot, 12345, 3, "reply"),
            ("other", 12345, None, "reply"),
            (_OWNER.bot, 77, None, "reply"),
        ]
    ):
        await outbox.enqueue(bot, event + str(n), chat, topic, ["Hidden"])
    await container.conn.execute("UPDATE telegram_outbox SET state='unknown'")
    await container.conn.commit()


async def test_control_scoped_read_only_and_versioned(
    control_client: AsyncClient, app_container: AppContainer
) -> None:
    await _seed(app_container)
    client = control_client
    shell = (await client.get("/miniapp/")).text
    assert 'href="#control"' in shell
    version = re.search(r"/miniapp/static/[a-f0-9]{24}/", shell)
    assert version
    script = await client.get(version[0] + "control.js")
    assert script.status_code == 200 and "immutable" in script.headers["Cache-Control"]
    assert (await client.get(_PATH)).status_code == 401
    body = {"init_data": make_init_data(_OWNER.chat, _TELEGRAM), "initial": "control"}
    response = await client.post("/miniapp/api/session", json=body)
    assert response.status_code == 200
    snapshot = response.json()["item"]
    assert "Hidden" not in response.text and _OWNER.bot not in response.text
    assert {t["goal"] for t in snapshot["tasks"]} == {
        "Plan train ride",
        "Find ticket",
        "BTC below INR 5000",
    }
    tasks = {t["id"]: t for t in snapshot["tasks"]}
    assert tasks[1]["decision"] == "Window?" and tasks[1]["version"] == 2
    assert tasks[2]["status"] == "blocked"
    assert tasks[3]["budget"] == 10 and tasks[3]["due"] == 2000000000
    assert snapshot["skills"] == [
        {"source": 10, "version": 1, "kind": "spot", "minutes": 60, "checks": 10}
    ]
    assert snapshot["reminders"] == [
        {
            "id": 1,
            "message": "Water plants",
            "recurrence_text": "Daily",
            "trigger_time": "2026-12-16T03:00:00+00:00",
            "timezone_name": "Asia/Kolkata",
            "clock": "08:30",
            "version": 2,
            "paused": False,
        }
    ]
    assert [r["state"] for r in snapshot["failures"]] == ["failed"]
    assert snapshot["deliveries"] == [{"state": "unknown", "total": 1}]
    headers = {"Authorization": "Bearer " + response.json()["token"]}
    changes = app_container.conn.total_changes
    result = await client.get(_PATH + "?topic=1&chat=54321&bot=other", headers=headers)
    assert result.json() == snapshot
    assert result.headers["Cache-Control"] == "no-store"
    assert app_container.conn.total_changes == changes
    async with app_container.conn.execute(
        "SELECT preview FROM private_procedures WHERE source=10"
    ) as cursor:
        assert [row[0] for row in await cursor.fetchall()] == [0]
    allowed = iter([True, False])

    async def revoke(_: int) -> bool:
        return next(allowed)

    hooks.authorize = revoke
    rejected = await client.get(_PATH, headers=headers)
    assert rejected.status_code == 403 and "Water plants" not in rejected.text


async def test_control_unavailable_without_bot_or_tables(
    control_client: AsyncClient,
) -> None:
    client = control_client
    body = {"init_data": make_init_data(_OWNER.chat, _TELEGRAM)}
    response = await client.post("/miniapp/api/session", json=body)
    headers = {"Authorization": "Bearer " + response.json()["token"]}
    failed = await client.get(_PATH, headers=headers)
    assert failed.status_code == 503 and "private_tasks" not in failed.text
    hooks.control_bot_id = None
    assert (await client.get(_PATH, headers=headers)).status_code == 503


_PAUSE = {
    "id": 1,
    "version": 2,
    "target": "reminder",
    "action": "pause",
    "confirmed": True,
}


async def _login(client: AsyncClient) -> None:
    body = {"init_data": make_init_data(_OWNER.chat, _TELEGRAM)}
    response = await client.post("/miniapp/api/session", json=body)
    client.headers["Authorization"] = "Bearer " + response.json()["token"]


async def test_private_control_returns_full_instructions_and_current_local_schedule(
    control_client: AsyncClient, app_container: AppContainer
) -> None:
    client = control_client
    await _seed(app_container)
    await _login(client)
    prompt = "Review the week's progress. " * 8 + "\nOnly discuss recorded days."
    for rule, expected, clock in [
        ("30 8 * * *", "Daily", "08:30"),
        ("30 20 * * *", "Daily", "20:30"),
        ("30 9 1 * *", "Monthly on the 1st", "09:30"),
        ("0 9 * * mon", "Every Monday", "09:00"),
        ("*/15 * * * *", "Custom schedule", None),
    ]:
        # Simulate a legacy label that disagrees with the live calendar.
        await app_container.conn.execute(
            "UPDATE reminders SET message=?,recurrence_rule=?,"
            "recurrence_text='cron: stale' "
            "WHERE id=1",
            (prompt, rule),
        )
        await app_container.conn.commit()
        response = await client.get(_PATH)
        assert response.headers["Cache-Control"] == "no-store"
        snapshot = response.json()
        [row] = snapshot["reminders"]
        assert row["message"] == snapshot["failures"][0]["message"] == prompt
        assert row["timezone_name"] == "Asia/Kolkata"
        assert (row["recurrence_text"], row["clock"]) == (expected, clock)
        assert row.get("custom_rule") == (rule if clock is None else None)
        assert "Hidden" not in response.text and "cron: stale" not in response.text
    # The main page and navigation must not load reminder instructions.
    assert prompt[:100] not in (await client.get("/miniapp/api/nav")).text
    assert prompt[:100] not in (await client.get("/miniapp/api/page/today")).text


async def test_direct_controls_require_confirmed_typed_owner_intent(
    control_client: AsyncClient, app_container: AppContainer
) -> None:
    client = control_client
    assert (await client.post(_PATH, json=_PAUSE)).status_code == 401
    await _login(client)
    assert (await client.post(_PATH, json=_PAUSE)).status_code == 503
    await _seed(app_container)
    for invalid in (
        {"id": True},
        {"version": "2"},
        {"action": "delete"},
        {"target": "skill"},
        {"confirmed": False},
        {"confirmed": 1},
        {"topic": 8},
        {"owner": "other"},
        {"clock": "09:00"},
        {"action": "time"},
        {"action": "time", "clock": "24:00"},
        {"action": "time", "clock": "08:01", "target": "task"},
    ):
        assert (await client.post(_PATH, json={**_PAUSE, **invalid})).status_code == 422
    for sub in range(2, 6):
        assert (await client.post(_PATH, json={**_PAUSE, "id": sub})).status_code == 409
    for task in (4, 5, 6):
        body = {**_PAUSE, "id": task, "target": "task", "version": 1}
        assert (await client.post(_PATH, json=body)).status_code == 409
    hooks.control_bot_id = None
    assert (await client.post(_PATH, json=_PAUSE)).status_code == 503
    hooks.control_bot_id = _OWNER.bot
    hooks.authorize = None
    assert (await client.post(_PATH, json=_PAUSE)).status_code == 403


async def test_schedule_edit_pause_resume_and_scheduler_races(
    control_client: AsyncClient, app_container: AppContainer
) -> None:
    client = control_client
    await _seed(app_container)
    await _login(client)
    storage = app_container.reminder_storage
    owner = "telegram-chat-12345"
    await storage.reschedule_reminder(1, "2020-01-01T03:00:00+00:00")
    await app_container.conn.commit()
    selected = next(r for r in await storage.get_due_reminders() if r.id == 1)
    old = {**_PAUSE, "version": selected.version}
    assert (
        await client.post(_PATH, json={**old, "action": "resume"})
    ).status_code == 409
    responses = await asyncio.gather(*(client.post(_PATH, json=old) for _ in range(2)))
    assert sorted(r.status_code for r in responses) == [200, 409]
    assert not await storage.claim(selected, "2099-10-10T12:00:00+00:00", "running")
    assert 1 not in [r.id for r in await storage.get_due_reminders()]
    entry = next(r for r in await storage.get_user_reminders(owner) if r.id == 1)
    assert entry.paused and _format_reminder(entry)["next_trigger_time"] is None
    assert not await storage.claim(entry, None, "expired")
    displayed = (await client.get(_PATH)).json()["reminders"][0]
    assert displayed["paused"] and displayed["trigger_time"] is None
    move = {**old, "action": "time", "version": displayed["version"]}
    assert (
        await client.post(_PATH, json={**move, "clock": "08:30"})
    ).status_code == 409
    assert (
        await client.post(_PATH, json={**move, "clock": "09:15"})
    ).status_code == 200
    changed = (await client.get(_PATH)).json()["reminders"][0]
    assert changed["clock"] == "09:15" and changed["paused"]
    assert changed["recurrence_text"] == "Daily"
    resume = {**old, "action": "resume", "version": changed["version"]}
    assert (await client.post(_PATH, json=resume)).status_code == 200
    current = next(r for r in await storage.get_user_reminders(owner) if r.id == 1)
    upcoming = datetime.fromisoformat(current.trigger_time)
    assert not current.paused and upcoming > now_utc()
    assert upcoming.astimezone(ZoneInfo("Asia/Kolkata")).strftime("%H:%M") == "09:15"
    assert current.recurrence_rule == "15 9 * * *"
    assert not await storage.claim(selected, None, "running")
    # A claim wins first. The observed revision can no longer be edited,
    # even from a newly opened snapshot while the delivery is in flight.
    assert await storage.claim(current, "2099-10-10T12:00:00+00:00", "running")
    for version in (current.version, current.version + 1):
        assert (
            await client.post(_PATH, json={**old, "version": version})
        ).status_code == 409
    await storage.finish_run(current, "delivered")
    await app_container.conn.commit()
    latest = {**old, "version": current.version + 1}
    assert (await client.post(_PATH, json=latest)).status_code == 200


async def test_confirmed_task_and_watch_pauses_use_the_current_version(
    control_client: AsyncClient, app_container: AppContainer
) -> None:
    client = control_client
    await _seed(app_container)
    await _login(client)
    for task_id, first in [(1, 2), (3, 1)]:
        change = {**_PAUSE, "target": "task", "id": task_id, "version": first}
        assert (await client.post(_PATH, json=change)).status_code == 200
        assert (await client.post(_PATH, json=change)).status_code == 409
        snapshot = (await client.get(_PATH)).json()["tasks"]
        assert next(t for t in snapshot if t["id"] == task_id)["status"] == "paused"
        resume = {**change, "action": "resume", "version": first + 1}
        assert (await client.post(_PATH, json=resume)).status_code == 200
        snapshot = (await client.get(_PATH)).json()["tasks"]
        assert next(t for t in snapshot if t["id"] == task_id)["status"] == "active"
