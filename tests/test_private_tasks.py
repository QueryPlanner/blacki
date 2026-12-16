"""Direct owner controls, persistence and isolation across restarts."""

import asyncio
from pathlib import Path

import pytest
from test_telegram_bot import _make_bot, _msg, _update

from blacki.core.storage.sqlite import create_connection
from blacki.surfaces.telegram.tasks import HELP, STALE, Owner, Tasks

OWNER = Owner("bot", 42, 7)


async def test_resume_after_restart(tmp_path: Path) -> None:
    db = tmp_path / "session.db"
    first = await create_connection(db)
    t = Tasks(first, asyncio.Lock())
    await t.initialize()
    assert await t.command(OWNER, "/task latest") == HELP
    await t.command(OWNER, "/task new Review balance")
    await t.command(OWNER, "/task new Other project")
    await t.command(OWNER, "/task checkpoint 1 v1 Verified totals | Compare | Approve?")
    await first.close()
    second = await create_connection(db)
    t = Tasks(second, asyncio.Lock())
    try:
        await t.initialize()
        msg = await t.command(OWNER, "/task show 1")
        assert all(
            x in msg
            for x in ("Review balance", "Verified totals", "Compare", "Approve?")
        )
        assert "Other project" not in msg
        assert await t.command(OWNER, "/task latest") == msg
        assert "Other project" in await t.command(OWNER, "/task")
        assert "v3" in await t.command(OWNER, "/task pause 1 v2")
        assert "Compare" in await t.command(OWNER, "/task resume 1 3")
        assert await t.command(OWNER, "/task cancel 1 3") == STALE
        row = await t.linked(OWNER, 1, 1)
        assert row and row["decision"] == "Approve?"
        assert await t.linked(None, 1, 1) is None
        assert await t.linked(OWNER, 1, 2) is None
        for other in (Owner("x", 42, 7), Owner("bot", 43, 7), Owner("bot", 42, 6)):
            assert await t.linked(other, 1, 1) is None
            assert await t.command(other, "/task show 1") == STALE
        assert "completed" in await t.command(OWNER, "/task complete 1 v4")
        assert "cancelled" in await t.command(OWNER, "/task cancel 2 v1")
        assert await t.command(OWNER, "/task resume 2 2") == HELP
        assert await t.command(OWNER, "/task resume 1 5") == HELP
        assert await t.command(OWNER, "/task delete 1 5") == "Task deleted."
        await second.execute("UPDATE private_tasks SET updated=0")
        other = Owner("bot", 43)
        await t.command(other, "/task new Current")
        await t.command(other, "/task complete 3 v1")
        await t.command(other, "/task new Still open")
        await second.execute("UPDATE private_tasks SET updated=0 WHERE id=4")
        restored = Tasks(second, asyncio.Lock())
        await restored.initialize()
        for view in ["/task", "/quiet", "/skill", "/task latest"]:
            await restored.command(other, view)
            assert await t.read(OWNER, 2) is not None
        assert "cancelled" in await t.command(OWNER, "/task show 2")
        await restored.cleanup()
        assert await t.command(OWNER, "/task show 2") == STALE
        assert await t.read(other, 3) is not None
        assert await t.read(other, 4) is not None
        assert await t.read(OWNER, 1) is None
    finally:
        await second.close()


async def test_checkpoints(tasks: Tasks, caplog: pytest.LogCaptureFixture) -> None:
    for bad in ("x" * 97, "a@b.com", "/tmp/file", "sk-test", "body\ntext", "token abc"):
        await tasks.command(OWNER, "/task new " + bad)
        assert await tasks.command(OWNER, "/task latest") == HELP
    assert "v1" in await tasks.command(OWNER, "/task new Review totals")
    assert await tasks.command(OWNER, "/task checkpoint 1 1 sk-test | save") == HELP
    assert await tasks.command(OWNER, "/task checkpoint 1 1 missing") == HELP
    assert "sk-test" not in caplog.text
    assert "v2" in await tasks.command(OWNER, "/task checkpoint 1 1 Done | Verify")
    for v, what in [(2, "sandbox"), (4, "integration")]:
        assert "blocked" in await tasks.command(OWNER, f"/task block 1 {v} {what}")
        assert "Done" in await tasks.command(OWNER, f"/task resume 1 {v + 1}")
    assert await tasks.command(OWNER, "/task pause 1 6 extra") == HELP
    a, b = await asyncio.gather(
        *(tasks.command(OWNER, f"/task {verb} 1 6") for verb in ("pause", "cancel"))
    )
    assert STALE in (a, b)


async def test_verified_source(tasks: Tasks) -> None:
    bot, rt, api = _make_bot()
    bot._tasks = tasks
    sender = {"first_name": "Test", "id": 123}
    for msg in (
        _msg("/task"),
        _msg("/task", from_user=sender, chat_type="group"),
        _msg("/task", from_user=sender, chat_id=-1),
        _msg("/task", from_user=sender, chat_id=35),
        _msg("/task", from_user={**sender, "is_bot": True}),
        _msg("/task", from_user=sender, forward_sender_name="fake"),
    ):
        await bot._handle_update(_update(msg))
    bot.config.telegram_access_code = "closed"
    await bot._handle_update(_update(_msg("/task", from_user=sender)))
    assert not api.send_message.await_count
    bot.config.telegram_access_code = None
    for s in ("/task new Review budget", "Where did we leave off?"):
        await bot._handle_update(_update(_msg(s, thread_id=9, from_user=sender)))
        assert "Review budget" in api.send_message.await_args.kwargs["text"]
        assert api.send_message.await_args.kwargs["message_thread_id"] == 9
    assert not rt.run_user_turn_calls


def test_telegram_command_reference_is_scoped_and_uses_handler_syntax() -> None:
    from blacki.agent import create_agent
    from blacki.surfaces.telegram.prices import USAGE
    from blacki.surfaces.telegram.private_skills import HELP as SKILLS
    from blacki.surfaces.telegram.quiet import GUIDE

    private = create_agent(include_user_scoped_tools=True)
    public = create_agent()
    assert isinstance(private.instruction, str)
    assert isinstance(public.instruction, str)
    for instructions in (HELP, USAGE, SKILLS, GUIDE):
        assert instructions in private.instruction
        assert instructions not in public.instruction
    assert "routine price alerts only" in private.instruction
    assert "Only a direct user command" in private.instruction
    assert "never proof of current state or permission" in private.instruction
    assert "authorized history search" in private.instruction
    assert "authorized history search" not in public.instruction
    assert "approve that version" in private.instruction
    assert "/task checkpoint 7 v3" in private.instruction
