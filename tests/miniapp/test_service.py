from __future__ import annotations

import time
from typing import Any
from unittest.mock import AsyncMock, MagicMock, create_autospec, patch

import pytest

from blacki.container import AppContainer
from blacki.features.declarative_db.storage import SqliteDeclarativeDbStorage
from blacki.features.user_files.service import UserFileService
from blacki.surfaces.miniapp.catalog import AGENT_HOME_PAGE
from blacki.surfaces.miniapp.lang import LangError, parse
from blacki.surfaces.miniapp.service import (
    ActionError,
    MiniAppService,
    _param_text,
    _retitle,
    _shift,
    _split_blocks,
    _walk_actions,
    get_miniapp_service,
    hooks,
    reset_miniapp_service,
)
from blacki.surfaces.miniapp.sources import MiniAppUser, SourceParam, _today

from .conftest import seed_meal, seed_template


def _pg(page_id: str, title: str, text: str) -> str:
    return f'page {page_id} "{title}"\nroot = Page("{title}", [Header("{text}")])'


def _act(action: str, page: str = "", **args: Any) -> dict[str, Any]:
    body: dict[str, Any] = {"action": action, "args": args}
    if page:
        body["page"] = page
    return body


async def _seed_two(service: MiniAppService, user: MiniAppUser) -> None:
    for pid in ("alpha", "bravo"):
        assert (await service.tool_write(user, _pg(pid, pid.title(), "one"), None))[
            "status"
        ] == "ok"  # noqa: E501
    assert (await service.tool_write(user, _pg("alpha", "Alpha", "two"), 1))[
        "status"
    ] == "ok"  # noqa: E501


async def _vers(service: MiniAppService, user: MiniAppUser) -> dict[str, int]:
    out = {}
    for pid in ("alpha", "bravo"):
        page = await service.store.get_page(user.chat_user_id, pid)
        assert page is not None
        out[pid] = page["version"]
    return out


def test_singletons_and_helpers(app_container: AppContainer) -> None:
    reset_miniapp_service()
    with patch(
        "blacki.surfaces.miniapp.service.get_container", return_value=app_container
    ):
        assert get_miniapp_service() is get_miniapp_service()
    reset_miniapp_service()

    assert _param_text(SourceParam("enum", options=("a", "b"))) == "one of a, b"
    assert (
        _param_text(SourceParam("int", default=5, min=1, max=10))
        == "whole number 1..10, default 5"
    )  # noqa: E501
    assert _param_text(SourceParam("text")) == "lowercase name"
    assert _shift(LangError("bad", 5), 10) == "line 15: bad"
    assert _shift(LangError("bad", None), 10) == "bad"
    tree = {
        "b": {"a": "SaveTarget", "args": {"kind": "steps", "value": 10000}},
        "n": [{"a": "Log", "args": {"template": "run"}}],
    }
    assert len(_walk_actions(tree)) == 2
    p = parse('root = Page("Old", [])')
    _retitle(p, "New")
    assert 'Page("New", [])' in p.to_source()
    _retitle(parse("root = Stack([])"), "Ignored")
    _retitle(parse("root = Page()"), "Ignored")


@pytest.mark.parametrize(
    ("code", "match"),
    [
        ("x = 10\npage foo", "start with a command"),
        ("# just a comment", "nothing to do"),
        ('page INVALID_PAGE "Title"\nx = 1', "start with a command such as"),
        ('remove x\npage foo "Foo"', "remove belongs inside a page block"),
        ('card "Card"\nremove x', "remove belongs inside a page block"),
        ('note "a note"', "note belongs inside a page block"),
    ],
)
def test_split_blocks_errors(code: str, match: str) -> None:
    with pytest.raises(LangError, match=match):
        _split_blocks(code)


def test_split_blocks_valid() -> None:
    script = (
        '# Setup\npage custom "My Page" replace\nnote "v1"\n'
        'q = Query("health.days", {days: 7})\nroot = Page("My Page", [])\n'
        'remove old_item, another_item\ncard "Card"\nroot = Page("Card", [])\n'
        "move custom to 1\nrevert custom to 1\ndelete page custom\n"
    )
    blocks = _split_blocks(script)
    assert [b["command"] for b in blocks] == [
        "page",
        "card",
        "move",
        "revert",
        "delete",
    ]  # noqa: E501
    assert (blocks[0]["replace"], blocks[0]["note"]) == (True, "v1")
    assert blocks[0]["remove"] == ["old_item", "another_item"]
    assert (blocks[2]["position"], blocks[3]["version"]) == (1, 1)


async def test_today_uses_log_date_and_only_saved_targets(
    service: MiniAppService, user: MiniAppUser
) -> None:
    day = _today().isoformat()
    await seed_meal(service.container.conn, user.chat_user_id, day, protein=None)
    opened = await service.load_initial(user, "today")
    assert opened["local_date"] == day
    assert opened["data"]["food"]["rows"][0]["date"] == day
    assert opened["data"]["food"]["rows"][0]["protein"] is None
    assert opened["data"]["targets"]["rows"][0]["protein_g"] is None
    await service.run_action(
        user, _act("SaveTarget", "today", kind="protein_g", value=125)
    )
    full = await service.load(user, "today")
    assert full["local_date"] == day
    assert full["data"]["targets"]["rows"][0]["protein_g"] == 125
    assert "local_date" not in await service.load(user, "health")


async def test_pages_nav_and_cards(service: MiniAppService, user: MiniAppUser) -> None:
    assert service.builtin_ir("today") is service.builtin_ir("today")
    assert (await service.load(user, "today"))["kind"] == "builtin"
    foryou = await service.load(user, AGENT_HOME_PAGE)
    assert (foryou["kind"], foryou["version"]) == ("agent", 0)
    with pytest.raises(LookupError, match="page not found"):
        await service.load(user, "nonexistent")
    assert len(await service.nav(user)) == 6

    with pytest.raises(LookupError, match="card not found"):
        await service.load_card(user, "c_none")
    cid = (
        await service.tool_write(
            user, 'card "S"\nroot = Page("S", [Header("Hi")])', None
        )  # noqa: E501
    )["results"][0]["card_id"]
    loaded = await service.load_card(user, cid)
    assert (loaded["id"], loaded["title"], loaded["pinned"]) == (cid, "S", 0)

    await service.run_action(
        user, {"action": "Pin", "card": cid, "args": {"pinned": True}}
    )  # noqa: E501
    assert [c["id"] for c in await service._pinned_cards(user)] == [cid]

    orig_get = service.store.get_card
    service.store.get_card = AsyncMock(return_value=None)  # type: ignore[method-assign]
    try:
        assert await service._pinned_cards(user) == []
    finally:
        service.store.get_card = orig_get  # type: ignore[method-assign]

    assert (await service.run_action(user, _act("card.delete", id=cid)))[
        "status"
    ] == "ok"  # noqa: E501
    for body in (_act("card.delete", id=cid), {"action": "Pin", "card": cid}):
        with pytest.raises(ActionError, match="card not found"):
            await service.run_action(user, body)


_ACTION_ERRORS = [
    (_act("SaveTarget", kind="bad", value=100), "invalid target"),
    (_act("SaveTarget", kind="steps", value=True), "invalid target"),
    (_act("SaveTarget", kind="steps", value=-1), "out of range"),
    (_act("SaveTarget", kind="steps", value=100001), "out of range"),
    (_act("Log", template="BAD!", values={}), "invalid tracker entry"),
    (_act("Log", template="ok", values="nope"), "invalid tracker entry"),
    (_act("Log", template="ok", values={f"k{i}": i for i in range(13)}), "too large"),
    (_act("Log", template="ok", values={"k": "x" * 501}), "too large"),
    (_act("Log", template="ok", values={"k": [1, 2]}), "too large"),
    (_act("Log", template="missing", values={"k": 1}), "can't be logged"),
    (_act("AskBlacki", text=""), "empty or too long"),
    (_act("AskBlacki", text="a" * 301), "empty or too long"),
    (_act("meal.edit", "custom"), "only available on built-in"),
    (_act("meal.delete", "custom"), "only available on built-in"),
    (_act("file.delete", "custom"), "only available on built-in"),
    (_act("workout.save", "custom"), "only available on built-in"),
    (_act("meal.edit", "food", id=-1), "invalid meal"),
    (_act("meal.edit", "food", id=9999), "meal not found"),
    (_act("file.delete", "files", id="BAD!"), "invalid file"),
    (_act("workout.save", "training", exercise="", sets=[]), "invalid workout"),
    (_act("workout.save", "training", exercise="B", sets=["x"]), "invalid set"),
    (
        _act("workout.save", "training", exercise="B", sets=[{"kg": -1, "reps": 10}]),
        "kg 0..500",
    ),  # noqa: E501
    (_act("prefs.theme", theme="nope"), "invalid theme"),
    (_act("prefs.theme", theme={"k": "x" * 4001}), "invalid theme"),
    (_act("unknown.action"), "unknown action"),
]


@pytest.mark.parametrize(("body", "match"), _ACTION_ERRORS)
async def test_run_action_validation_errors(
    service: MiniAppService, user: MiniAppUser, body: dict[str, Any], match: str
) -> None:
    with pytest.raises(ActionError, match=match):
        await service.run_action(user, body)


async def test_run_action_target_tracker_ask_theme(
    service: MiniAppService, user: MiniAppUser
) -> None:
    r = await service.run_action(user, _act("SaveTarget", kind="steps", value=10000))
    assert r["status"] == "ok" and "10000" in r["message"]
    assert (await service.run_action(user, _act("prefs.theme", theme={"dark": True})))[
        "status"
    ] == "ok"  # noqa: E501

    await seed_template(service.container.conn, user.chat_user_id, "sel_t", "SELECT")
    with pytest.raises(ActionError, match="can't be logged"):
        await service.run_action(user, _act("Log", template="sel_t", values={"k": 1}))
    decl = create_autospec(SqliteDeclarativeDbStorage, spec_set=True)
    service.container._declarative_db_storage = decl
    await seed_template(service.container.conn, user.chat_user_id, "ins_t", "INSERT")
    decl.execute_query_template.side_effect = ValueError("Insert failed")
    with pytest.raises(ActionError, match="Insert failed"):
        await service.run_action(user, _act("Log", template="ins_t", values={"k": 1}))
    decl.execute_query_template.side_effect = None
    assert (
        await service.run_action(user, _act("Log", template="ins_t", values={"k": 1}))
    )["status"] == "ok"  # noqa: E501

    orig = hooks.send_prompt
    try:
        hooks.send_prompt = None
        with pytest.raises(ActionError, match="Telegram chat isn't running"):
            await service.run_action(user, _act("AskBlacki", text="Hi"))
        sent: list[tuple[int, str]] = []

        async def _send(uid: int, text: str) -> None:
            sent.append((uid, text))

        hooks.send_prompt = _send
        assert (await service.run_action(user, _act("AskBlacki", text="Hi 1")))[
            "status"
        ] == "ok"  # noqa: E501
        assert sent == [(100, "Hi 1")]
        with pytest.raises(ActionError, match="wait a moment"):
            await service.run_action(user, _act("AskBlacki", text="Hi 2"))
        service._prompt_times[user.telegram_user_id] = [
            time.monotonic() - d for d in (30, 20, 11)
        ]
        with pytest.raises(ActionError, match="wait a moment"):
            await service.run_action(user, _act("AskBlacki", text="Hi 4"))
    finally:
        hooks.send_prompt = orig


async def test_run_action_meals_files_and_workouts(
    service: MiniAppService, user: MiniAppUser
) -> None:
    await seed_meal(
        service.container.conn, user.chat_user_id, "2026-05-10", entry_id=50
    )
    for changes, match in (
        ({"kcal": -10}, "kcal is out of range"),
        ({"name": ""}, "meal name is empty"),
        ({}, "nothing to save"),
    ):
        with pytest.raises(ActionError, match=match):
            await service.run_action(
                user, _act("meal.edit", "food", id=50, changes=changes)
            )  # noqa: E501

    meal_mock = MagicMock()
    meal_mock.mutate = AsyncMock(return_value=(50, "synced"))
    with patch(
        "blacki.features.meals.service.get_meal_service", return_value=meal_mock
    ):
        full = {"name": "Big Salad", "kcal": 300, "protein": 15, "carbs": 25, "fat": 8}
        r = await service.run_action(
            user, _act("meal.edit", "food", id=50, changes=full)
        )  # noqa: E501
        assert (r["status"], r["sync"]) == ("ok", "synced")
        meal_mock.mutate.side_effect = ValueError("Mutate error")
        for body in (
            _act("meal.edit", "food", id=50, changes={"kcal": 350}),
            _act("meal.delete", "food", id=50),
        ):
            with pytest.raises(ActionError, match="Mutate error"):
                await service.run_action(user, body)
        meal_mock.mutate.side_effect = None
        assert (await service.run_action(user, _act("meal.delete", "food", id=50)))[
            "status"
        ] == "ok"  # noqa: E501

    file_mock = create_autospec(UserFileService, spec_set=True)
    with patch(
        "blacki.features.user_files.service.get_user_file_service",
        return_value=file_mock,
    ):  # noqa: E501
        for err, ret, match in (
            (RuntimeError("R2 unavailable"), None, "R2 unavailable"),
            (Exception("boom"), None, "only partly deleted"),
            (None, False, "file not found"),
        ):
            file_mock.delete.side_effect, file_mock.delete.return_value = err, ret
            with pytest.raises(ActionError, match=match):
                await service.run_action(user, _act("file.delete", "files", id="f1"))
        file_mock.delete.return_value = True
        assert (await service.run_action(user, _act("file.delete", "files", id="f1")))[
            "status"
        ] == "ok"  # noqa: E501

    w = _act("workout.save", "training", exercise="Bench", sets=[{"kg": 80, "reps": 8}])
    with (
        patch(
            "blacki.features.workouts.tools.log_training_for_user",
            return_value={"status": "error", "message": "Failed"},
        ),  # noqa: E501
        pytest.raises(ActionError, match="Failed"),
    ):
        await service.run_action(user, w)
    with patch(
        "blacki.features.workouts.tools.log_training_for_user",
        return_value={"status": "success"},
    ):  # noqa: E501
        assert (await service.run_action(user, w))["status"] == "ok"


async def test_tool_read(service: MiniAppService, user: MiniAppUser) -> None:
    cid = (await service.tool_write(user, 'card "R"\nroot = Page("R", [])', None))[
        "results"
    ][0]["card_id"]  # noqa: E501
    await service.tool_write(user, _pg("custom", "Custom", "Hi"), None)

    for cmd, key in (
        ("", "commands"),
        ("help", "commands"),
        ("catalog", "catalog"),
        ("sources", "sources"),
        ("pages", "pages"),
        ("cards", "cards"),
        (f"card {cid}", "card"),
        ("history nonexistent", "versions"),
        ("page today", "page"),
        ("page foryou", "page"),
        ("version custom 1", "version"),
    ):
        res = await service.tool_read(user, cmd)
        assert res["status"] == "ok" and key in res

    r_peek = await service.tool_read(user, 'Query("health.sleep", {days: 7})')
    assert "rows" in r_peek and "row_count" in r_peek
    for bad in (
        "card nope",
        "page nope",
        "version foryou 1",
        'Query("bad", {})',
        "huh",
    ):
        assert (await service.tool_read(user, bad))["status"] == "error"


async def test_tool_write_and_templates(
    service: MiniAppService, user: MiniAppUser
) -> None:
    async def w(code: str, ver: int | None = None) -> dict[str, Any]:
        return await service.tool_write(user, code, ver)

    ce = await w('page custom "C"\nbtn = Button("X", @Nope())\nroot = Page("C", [btn])')
    assert ce["status"] == "error" and any(
        "line " in e for e in ce["results"][0]["errors"]
    )  # noqa: E501
    assert (await w("invalid script"))["status"] == "error"
    assert (
        "built-in page"
        in (await w('page today "T"\nroot = Page("T", [])'))["results"][0]["errors"][0]
    )  # noqa: E501

    assert (await w('card\nroot = Page("NT", [Header("Hi")])'))["status"] == "ok"
    assert (await w('page notitle\nroot = Page("NT", [Header("Hi")])'))[
        "status"
    ] == "ok"  # noqa: E501
    assert (await w('page custom "C"\nnote "v1"\nroot = Page("C", [Header("C")])'))[
        "results"
    ][0]["version"] == 1  # noqa: E501
    assert (
        "pass base_version"
        in (await w(_pg("custom", "C", "v2")))["results"][0]["errors"][0]
    )  # noqa: E501
    assert (
        "no line named nope"
        in (await w('page custom "C"\nremove nope\nroot = Page("C", [])', 1))[
            "results"
        ][0]["errors"][0]
    )  # noqa: E501
    assert (await w('page custom "C"\nb = Header("v2")\nroot = Page("C", [b])', 1))[
        "results"
    ][0]["version"] == 2  # noqa: E501
    assert (await w('page custom "C"\nremove b\nroot = Page("C", [])', 2))["results"][
        0
    ]["version"] == 3  # noqa: E501

    ms = await w(
        'page custom "C"\nq = Query("tracker", {template: "ms"})\n'
        't = Table(q, [Column("x", "X")])\nroot = Page("C", [t])',
        3,
    )
    assert "SELECT template" in ms["results"][0]["errors"][0]
    mi = await w(
        'page custom "C"\nb = Button("L", @Log("mi", {k: 1}))\nroot = Page("C", [b])', 3
    )  # noqa: E501
    assert "INSERT template" in mi["results"][0]["errors"][0]

    await seed_template(service.container.conn, user.chat_user_id, "my_sel", "SELECT")
    await seed_template(service.container.conn, user.chat_user_id, "my_ins", "INSERT")
    ok_t = await w(
        'page custom "C"\nq1 = Query("health.days", {days: 7})\n'
        'q2 = Query("tracker", {template: "my_sel"})\nt = Table(q2, [Column("x", "X")])\n'  # noqa: E501
        'b1 = Button("N", @Navigate("today"))\nb2 = Button("L", @Log("my_ins", {k: 1}))\n'  # noqa: E501
        'root = Page("C", [t, b1, b2])',
        3,
    )
    assert ok_t["status"] == "ok"
    await service._check_templates(
        user,
        {
            "queries": {
                "q1": {"source": "health.days", "params": {"days": 7}},
                "q2": {"source": "tracker", "params": {"template": "my_sel"}},
            },
            "root": {"t": "Page", "c": []},
        },
    )

    assert (await w("revert custom to 1", 4))["results"][0]["version"] == 5
    assert (await w("revert custom to 999", 5))["status"] == "error"
    assert (await w("move custom to 1"))["status"] == "ok"
    assert (
        "page ghost not found"
        in (await w("move ghost to 1"))["results"][0]["errors"][0]
    )  # noqa: E501
    for cmd, ok in (
        ("delete page foryou", False),
        ("delete page today", False),
        ("delete page custom", True),
        ("delete page custom", False),
    ):
        assert ((await w(cmd))["status"] == "ok") is ok

    cw = await w('card "C"\nunused_v = 1\nroot = Page("C", [])')
    pw = await w('page unused-p "U"\nunused_v = 2\nroot = Page("U", [])')
    assert "unused_v" in cw["results"][0]["warning"]
    assert "unused_v" in pw["results"][0]["warning"]


async def test_write_script_batch_and_duplicate(
    service: MiniAppService, user: MiniAppUser
) -> None:
    res = await service.tool_write(
        user, f"{_pg('alpha', 'A', '1')}\n{_pg('bravo', 'B', '1')}", None
    )
    assert [r["version"] for r in res["results"]] == [1, 1]
    assert await _vers(service, user) == {"alpha": 1, "bravo": 1}

    dup = await service.tool_write(
        user, f"{_pg('gamma', 'G', '1')}\n{_pg('gamma', 'G', '2')}", None
    )
    assert "appears twice in one write" in dup["results"][-1]["errors"][0]
    assert await service.store.get_page(user.chat_user_id, "gamma") is None


_B_CHANGE = _pg("bravo", "Bravo", "c")
_A_STALE = _pg("alpha", "Alpha", "x")
_CARD_OK = 'card "S"\nroot = Page("S", [Header("Hi")])'
_DEEP_C = f'page charlie "C"\n$x = {"- " * 2000}1\nroot = Page("C", [Header("h")])'


@pytest.mark.parametrize(
    ("first", "second", "target", "err"),
    [
        (_B_CHANGE, _A_STALE, "alpha", "is at version 2, not 1"),
        (
            _B_CHANGE,
            'page charlie "C"\nroot = Nope("x")',
            "charlie",
            "root must be a Page",
        ),  # noqa: E501
        (_CARD_OK, _A_STALE, "alpha", "is at version 2, not 1"),
        ("delete page bravo", _A_STALE, "alpha", "is at version 2, not 1"),
        (_B_CHANGE, "move ghost to 1", "ghost", "page ghost not found"),
        (_B_CHANGE, _DEEP_C, "charlie", "at most 250 operators"),
    ],
)
async def test_write_script_atomic_rollback(
    service: MiniAppService,
    user: MiniAppUser,
    first: str,
    second: str,
    target: str,
    err: str,
) -> None:
    await _seed_two(service, user)
    res = await service.tool_write(user, f"{first}\n{second}", base_version=1)
    assert (res["status"], res["saved"]) == ("error", False)
    assert [r["status"] for r in res["results"]] == ["not_saved", "error"]
    assert (
        res["results"][-1]["target"] == target
        and err in res["results"][-1]["errors"][0]
    )  # noqa: E501
    assert await _vers(service, user) == {"alpha": 2, "bravo": 1}
    assert await service.store.list_cards(user.chat_user_id) == []
    assert await service.store.get_page(user.chat_user_id, "charlie") is None


async def test_write_long_valid_expression_chain_as_page_and_card(
    service: MiniAppService, user: MiniAppUser
) -> None:
    chain = ["v0 = 1"] + [f"v{i} = v{i - 1} + 1" for i in range(1, 180)]
    body = "\n".join([*chain, 'root = Page("Chain", [Stat("Sum", v179)])'])
    page_res = await service.tool_write(user, f'page chain "Chain"\n{body}', None)
    assert page_res["status"] == "ok"
    assert await service.store.get_page(user.chat_user_id, "chain") is not None
    card_res = await service.tool_write(user, f'card "Chain"\n{body}', None)
    assert card_res["status"] == "ok"
    assert (
        await service.store.get_card(
            user.chat_user_id, card_res["results"][0]["card_id"]
        )
        is not None
    )
