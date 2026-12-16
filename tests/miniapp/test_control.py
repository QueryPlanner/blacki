"""Exercise the authenticated control center against the real Telegram tables."""

from __future__ import annotations

import re
from collections.abc import AsyncIterator

import pytest
from httpx import ASGITransport, AsyncClient

from blacki.container import AppContainer
from blacki.features.reminders.storage import Reminder
from blacki.surfaces.miniapp.config import MiniAppConfig
from blacki.surfaces.miniapp.routes import create_miniapp_app
from blacki.surfaces.miniapp.service import MiniAppService, hooks
from blacki.surfaces.telegram.outbox import Outbox
from blacki.surfaces.telegram.tasks import Owner, Tasks

from .conftest import make_init_data

_TELEGRAM = "123456:test"
_OWNER = Owner("verified-bot", 12345)
_PATH = "/miniapp/api/control"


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
