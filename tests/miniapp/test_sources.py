from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import create_autospec, patch

import pytest

import blacki.surfaces.miniapp.sources as src_module
from blacki.container import AppContainer
from blacki.features.declarative_db.storage import SqliteDeclarativeDbStorage
from blacki.features.health.config import GOOGLE_HEALTH_ARCHIVE_CONSENT_VERSION
from blacki.features.user_files.service import StoredUserFile, UserFileService
from blacki.surfaces.miniapp.sources import (
    RESOLVERS,
    SOURCES,
    MiniAppUser,
    SourceContext,
    SourceParam,
    SourceSpec,
    _civil,
    _local,
    _num,
    _owner_clause,
    _read_archive,
    _today,
    _ts,
    _window,
    resolve,
    validate_params,
)
from blacki.surfaces.miniapp.store import MiniAppStore

from .conftest import (
    archive_row,
    connect_archive,
    seed_meal,
    seed_template,
    setup_archive_db,
)


def _d(day: date) -> dict[str, int]:
    return {"year": day.year, "month": day.month, "day": day.day}


def _civ(day: date) -> dict[str, Any]:
    return {"sampleTime": {"civilTime": {"date": _d(day)}}}


def _stage(s: str, e: str, kind: str) -> dict[str, str]:
    return {"startTime": s, "endTime": e, "type": kind}


def _row(stream: str, name: str, key: str, body: dict[str, Any], d: str) -> Any:
    return archive_row(stream, {"name": name, key: body}, f"d_{name}", last_seen=d)


def test_user_and_helpers() -> None:
    u = MiniAppUser(12345)
    assert (u.telegram_user_id, u.chat_user_id, u.sender_id) == (
        12345,
        "telegram-chat-12345",
        "12345",
    )
    assert isinstance(_today(), date) and (_window(7)[1] - _window(7)[0]).days == 6
    assert _owner_clause(MiniAppUser(42)) == (
        "(user_id = ? OR user_id LIKE ?)",
        ("telegram-chat-42", "telegram-chat-42-thread-%"),
    )
    assert _civil({"year": 2026, "month": 5, "day": 12}) == date(2026, 5, 12)
    assert _ts("2026-05-12T10:30:00Z").tzinfo is not None
    loc1 = _local("2026-05-12T10:30:00Z", "3600s")
    loc2 = _local("2026-05-12T10:30:00Z", None)
    assert (loc1 - loc2).total_seconds() == 3600
    assert (_num(10), _num("12.5")) == (10.0, 12.5)
    assert (_num("invalid"), _num(None), _num(float("nan"))) == (None, None, None)


_PARAM_CASES = [
    ("health.days", {"unknown": 123}, None, "has no setting 'unknown'"),
    ("tracker", {}, None, "needs 'template'"),
    ("health.days", {}, {"days": 7}, None),
    ("health.days", {"days": "7"}, None, "must be a whole number"),
    ("health.days", {"days": 0}, None, "must be a whole number"),
    ("health.days", {"days": 32}, None, "must be a whole number"),
    ("health.days", {"days": 10}, {"days": 10}, None),
    ("health.daily", {"metric": "bad", "days": 30}, None, "must be one of"),
    (
        "health.daily",
        {"metric": "steps", "days": 30},
        {"metric": "steps", "days": 30},
        None,
    ),  # noqa: E501
    ("tracker", {"template": "Bad!"}, None, "must be a lowercase name"),
    ("tracker", {"template": "my_q"}, {"template": "my_q", "limit": 50}, None),
]


@pytest.mark.parametrize(("src", "raw", "expected", "err"), _PARAM_CASES)
def test_validate_params(
    src: str, raw: dict[str, Any], expected: dict[str, Any] | None, err: str | None
) -> None:
    out, errors = validate_params(src, raw)
    if err:
        assert any(err in e for e in errors)
    else:
        assert (errors, out) == ([], expected)


def test_validate_optional_none_param(monkeypatch: pytest.MonkeyPatch) -> None:
    spec = SourceSpec("custom.test", "T", {"opt": SourceParam("int")}, None)
    monkeypatch.setitem(SOURCES, "custom.test", spec)
    out, errs = validate_params("custom.test", {})
    assert (errs, "opt" in out) == ([], False)


def test_read_archive(tmp_path: Path) -> None:
    tcx = (
        '<Activity Sport="Running"><Id>2026-05-10T08:00:00Z</Id>'
        "<TotalTimeSeconds>1800</TotalTimeSeconds>"
        "<DistanceMeters>5000</DistanceMeters><Calories>300</Calories></Activity>"
    )
    w_body = {**_civ(date(2026, 5, 10)), "weightGrams": 75000}
    rows = [
        archive_row("weight", {"name": "w1", "weight": w_body}, "d1", owner="o1"),
        archive_row("weight", "invalid json", "d2", owner="o1"),
        archive_row("exercise", {"exercise": "ex1"}, "d3", owner="o1"),
        archive_row("exercise", {"exercise": "ex2", "tcx": tcx}, "d4", owner="o1"),
    ]
    db = setup_archive_db(tmp_path / "archive.db", rows)
    res = _read_archive(str(db), "o1", "acc1", ["weight", "exercise"])
    assert [r["name"] for r in res["weight"]] == ["w1"]
    assert [r["exercise"] for r in res["exercise"]] == ["ex2"]


_CONSENT_OLD = GOOGLE_HEALTH_ARCHIVE_CONSENT_VERSION - 1


@pytest.mark.parametrize(
    ("conn_opts", "expected"),
    [
        (None, "not_connected"),
        ({"status": "error_revoked", "db_path": None}, "error_revoked"),
        ({"consent": _CONSENT_OLD, "db_path": None}, "archive_consent_required"),
        ({"db_path": None}, "unavailable"),
        ({"db_path": "/nonexistent/archive.db"}, "unavailable"),
    ],
)
async def test_archive_status_branches(
    app_container: AppContainer,
    source_ctx: SourceContext,
    conn_opts: dict[str, Any] | None,
    expected: str,
) -> None:
    if conn_opts is not None:
        connect_archive(app_container, **conn_opts)
    assert (await resolve(source_ctx, "health.sleep", {"days": 7}))[
        "status"
    ] == expected


@pytest.mark.parametrize(
    ("src", "params"),
    [
        ("health.daily", {"metric": "steps", "days": 7}),
        ("health.daily", {"metric": "hrv", "days": 7}),
        ("health.days", {"days": 7}),
        ("body.weighins", {"days": 7}),
    ],
)
async def test_not_ready_sources(
    source_ctx: SourceContext, src: str, params: dict[str, Any]
) -> None:
    source_ctx._archive_status = "not_connected"
    assert (await resolve(source_ctx, src, params))["status"] == "not_connected"


async def test_health_daily_sleep_and_days(
    tmp_path: Path, app_container: AppContainer, source_ctx: SourceContext
) -> None:
    today = _today()
    d, dd = today.isoformat(), _d(today)
    iv_main = {"startTime": f"{d}T22:00:00Z", "endTime": f"{d}T06:00:00Z"}
    iv_short = {"startTime": f"{d}T00:00:00Z", "endTime": f"{d}T06:00:00Z"}
    iv_step = {"startTime": f"{d}T08:00:00Z", "startUtcOffset": "0s"}
    hrv_s = "daily-heart-rate-variability"
    hrv_k = "dailyHeartRateVariability"
    hrv_f = "averageHeartRateVariabilityMilliseconds"
    stages = [
        _stage(f"{d}T00:00:00Z", f"{d}T01:00:00Z", "DEEP"),
        _stage(f"{d}T01:00:00Z", f"{d}T03:00:00Z", "LIGHT"),
        _stage(f"{d}T03:00:00Z", f"{d}T05:00:00Z", "REM"),
        _stage(f"{d}T05:00:00Z", f"{d}T05:30:00Z", "AWAKE"),
        _stage("bad", "bad", "UNKNOWN"),
    ]
    rows = [
        archive_row(
            "steps",
            {
                "name": "s1",
                "steps": {"count": 5000, "interval": {"civilStartTime": {"date": dd}}},
                "dataSource": {"platform": "garmin"},
            },
            "ds1",
            last_seen=d,
        ),
        archive_row(
            "steps",
            {
                "name": "s2",
                "steps": {"count": 6000, "interval": iv_step},
                "dataSource": {"platform": "google"},
            },
            "ds2",
            last_seen=d,
        ),
        _row("steps", "s3", "steps", {}, d),
        _row(hrv_s, "h1", hrv_k, {"date": dd, hrv_f: 65.4}, d),
        _row(hrv_s, "h2", hrv_k, {"date": "bad"}, d),
        _row(hrv_s, "h3", hrv_k, {"date": _d(date(2026, 1, 1)), hrv_f: "bad"}, d),
        _row("sleep", "sl1", "sleep", {"interval": iv_main, "stages": stages}, d),
        _row("sleep", "sl2", "sleep", {"interval": iv_short, "stages": stages[:1]}, d),
        _row("sleep", "sl3", "sleep", {"interval": iv_main, "stages": []}, d),
        _row("sleep", "sl4", "sleep", {"interval": {}}, d),
    ]
    connect_archive(app_container, setup_archive_db(tmp_path / "a.db", rows))

    r_steps = await resolve(source_ctx, "health.daily", {"metric": "steps", "days": 7})
    r_hrv = await resolve(source_ctx, "health.daily", {"metric": "hrv", "days": 7})
    r_sleep = await resolve(source_ctx, "health.sleep", {"days": 7})
    r_days = await resolve(source_ctx, "health.days", {"days": 3})
    assert r_steps["rows"] == [{"date": d, "value": 6000.0}]
    assert r_hrv["rows"] == [{"date": d, "value": 65.4}]
    assert len(r_sleep["rows"]) == 1 and r_sleep["rows"][0]["asleep"] == 300
    today_row = next(r for r in r_days["rows"] if r["date"] == d)
    assert len(r_days["rows"]) == 3 and (today_row["hrv"], today_row["steps"]) == (
        65.4,
        6000,
    )  # noqa: E501


async def test_body_weighins(
    tmp_path: Path, app_container: AppContainer, source_ctx: SourceContext
) -> None:
    today = _today()
    d = today.isoformat()
    rows = [
        _row("body-fat", "f1", "bodyFat", {**_civ(today), "percentage": 15.2}, d),
        _row("body-fat", "f2", "bodyFat", {}, d),
        _row("weight", "w1", "weight", {**_civ(today), "weightGrams": 78200}, d),
        _row(
            "weight",
            "wo",
            "weight",
            {**_civ(date(2020, 1, 1)), "weightGrams": 70000},
            d,
        ),  # noqa: E501
        _row("weight", "w2", "weight", {}, d),
    ]
    connect_archive(app_container, setup_archive_db(tmp_path / "w.db", rows))
    res = await resolve(source_ctx, "body.weighins", {"days": 30})
    assert res["rows"] == [{"date": d, "kg": 78.2, "fat": 15.2}]


async def test_food_and_meals(
    tmp_path: Path,
    app_container: AppContainer,
    miniapp_store: MiniAppStore,
    user: MiniAppUser,
    source_ctx: SourceContext,
) -> None:
    d = _today().isoformat()
    nut = {
        "foodDisplayName": "Apple",
        "interval": {
            "civilStartTime": {
                "date": _d(date(2026, 1, 1)),
                "time": {"hours": 12, "minutes": 30},
            }  # noqa: E501
        },
        "energy": {"kcal": 95},
        "nutrients": [
            {"nutrient": "PROTEIN", "quantity": {"grams": 0.5}},
            {"nutrient": "TOTAL_CARBOHYDRATE", "quantity": {"grams": 25}},
            {"nutrient": "TOTAL_FAT", "quantity": {"grams": 0.3}},
        ],
    }
    rows = [
        _row("nutrition-log", "n1", "nutritionLog", nut, "2026-01-01"),
        _row("nutrition-log", "n2", "nutritionLog", {}, "2026-01-01"),
    ]
    connect_archive(app_container, setup_archive_db(tmp_path / "f.db", rows))
    await seed_meal(
        app_container.conn,
        user.chat_user_id,
        d,
        clock="13:45:00",
        desc="Chicken Rice",
        kcal=650,
        protein=45,
        carbs=70,
        fat=15,
    )
    r_days = await resolve(source_ctx, "food.days", {"days": 14})
    r_meals = await resolve(source_ctx, "food.meals", {"days": 3})
    assert (r_days["rows"][0]["kcal"], r_days["rows"][0]["protein"]) == (650, 45)
    assert (r_meals["rows"][0]["name"], r_meals["rows"][0]["source"]) == (
        "Chicken Rice",
        "blacki",
    )  # noqa: E501

    await app_container.conn.execute("DELETE FROM calorie_logs")
    await seed_meal(
        app_container.conn,
        user.chat_user_id,
        d,
        clock="09:00:00",
        desc="Coffee",
        kcal=5,
        protein=None,
        carbs=None,
        fat=None,
        meal_type="breakfast",
    )
    ctx2 = SourceContext(user=user, container=app_container, store=miniapp_store)
    assert (await resolve(ctx2, "food.days", {"days": 1}))["rows"][0]["protein"] is None


async def test_food_summary_uses_recent_logged_dates(
    app_container: AppContainer, user: MiniAppUser, source_ctx: SourceContext
) -> None:
    dates = [(_today() - timedelta(days=n)).isoformat() for n in (60, 59, 25, 15)]
    for day in dates:
        await seed_meal(app_container.conn, user.chat_user_id, day, protein=None)
    await seed_meal(app_container.conn, "someone-else", _today().isoformat())
    assert not (await resolve(source_ctx, "food.days", {"days": 14}))["rows"]
    recent = (await resolve(source_ctx, "food.logged_days", {"days": 14}))["rows"]
    assert [r["date"] for r in recent] == dates[1:]
    assert recent[-1]["protein"] is None
    latest = (await resolve(source_ctx, "food.logged_days", {"days": 2}))["rows"]
    meals = (await resolve(source_ctx, "food.meals", {"days": 2}))["rows"]
    assert [r["date"] for r in latest] == [m["date"] for m in meals] == dates[-2:]


async def test_full_meal_log_keeps_latest_day(
    app_container: AppContainer, user: MiniAppUser, source_ctx: SourceContext
) -> None:
    earlier = (_today() - timedelta(days=5)).isoformat()
    await seed_meal(app_container.conn, user.chat_user_id, earlier, kcal=12)
    await app_container.conn.execute(
        """
        WITH RECURSIVE n(i) AS (VALUES(1) UNION ALL SELECT i+1 FROM n WHERE i<400)
        INSERT INTO calorie_logs (
            user_id, logged_date, logged_at, description, calories, meal_type
        )
        SELECT user_id, logged_date, logged_at, description, calories, meal_type
        FROM calorie_logs CROSS JOIN n
        """
    )
    await seed_meal(
        app_container.conn, user.chat_user_id, _today().isoformat(), kcal=325
    )
    summary = await resolve(source_ctx, "food.logged_days", {"days": 1})
    log = await resolve(source_ctx, "food.meals", {"days": 1})
    assert summary["rows"][0]["kcal"] == log["rows"][0]["kcal"] == 325


async def test_training_sessions_and_weekly(
    tmp_path: Path,
    app_container: AppContainer,
    user: MiniAppUser,
    source_ctx: SourceContext,
) -> None:
    d = _today().isoformat()
    tcx = (
        f'<Activity Sport="Running"><Id>{d}T07:15:00Z</Id>'
        "<TotalTimeSeconds>2400</TotalTimeSeconds>"
        "<DistanceMeters>8000</DistanceMeters><Calories>520</Calories></Activity>"
    )
    rows = [
        archive_row("exercise", {"exercise": "ex1", "tcx": tcx}, "dx1", last_seen=d),
        archive_row(
            "exercise", {"exercise": "ex2", "tcx": "no id"}, "dx2", last_seen=d
        ),
        archive_row(
            "exercise", {"exercise": "ex3", "tcx": "<Id>bad</Id>"}, "dx3", last_seen=d
        ),  # noqa: E501
    ]
    connect_archive(app_container, setup_archive_db(tmp_path / "t.db", rows))
    metrics = json.dumps({"duration_min": 50, "kcal": 350, "km": 0})
    await app_container.conn.executemany(
        "INSERT INTO workout_sessions "
        "(user_id, workout_date, created_at, split_name, metrics) VALUES (?, ?, ?, ?, ?)",  # noqa: E501
        [
            (user.chat_user_id, d, f"{d}T18:00:00", "push day", metrics),
            (user.chat_user_id, d, f"{d}T19:00:00", "legs", "bad json"),
        ],
    )
    await app_container.conn.commit()

    assert (
        len((await resolve(source_ctx, "training.sessions", {"days": 7}))["rows"]) == 3
    )  # noqa: E501
    assert (
        len((await resolve(source_ctx, "training.weekly", {"weeks": 4}))["rows"]) == 4
    )
    with patch.object(
        src_module,
        "_training_sessions",
        return_value={"rows": [{"date": "2000-01-01", "minutes": 10, "kcal": 50}]},
    ):
        assert (await resolve(source_ctx, "training.weekly", {"weeks": 1}))[
            "status"
        ] == "ok"  # noqa: E501


async def test_files_targets_tracker_cards_and_exception(
    app_container: AppContainer,
    miniapp_store: MiniAppStore,
    user: MiniAppUser,
    source_ctx: SourceContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    svc_mock = create_autospec(UserFileService, spec_set=True)
    file_item = StoredUserFile(
        "f123",
        "report.pdf",
        "document",
        "application/pdf",
        1024,
        "2026-05-10T12:00:00Z",
        None,  # noqa: E501
    )
    svc_mock.list_files.return_value = [file_item]
    monkeypatch.setattr(
        "blacki.features.user_files.service.get_user_file_service", lambda: svc_mock
    )  # noqa: E501
    assert (await resolve(source_ctx, "files.list", {}))["rows"][0]["id"] == "f123"
    svc_mock.list_files.side_effect = RuntimeError("down")
    assert (await resolve(source_ctx, "files.list", {}))["status"] == "unavailable"

    await miniapp_store.set_pref(
        user.chat_user_id, "targets", {"calories_kcal": 2200, "protein_g": 160}
    )
    t = (await resolve(source_ctx, "targets", {}))["rows"][0]
    assert (t["calories_kcal"], t["protein_g"], t["steps"]) == (2200, 160, None)

    assert (
        "No saved"
        in (await resolve(source_ctx, "tracker", {"template": "none", "limit": 10}))[
            "error"
        ]
    )  # noqa: E501
    await seed_template(app_container.conn, user.chat_user_id, "del_t", "DELETE", "foo")
    assert (
        "must be SELECT"
        in (await resolve(source_ctx, "tracker", {"template": "del_t", "limit": 10}))[
            "error"
        ]
    )  # noqa: E501
    decl = create_autospec(SqliteDeclarativeDbStorage, spec_set=True)
    app_container._declarative_db_storage = decl
    await seed_template(app_container.conn, user.chat_user_id, "sel_t", "SELECT", "foo")
    decl.execute_query_template.side_effect = ValueError("Query failed")
    assert (await resolve(source_ctx, "tracker", {"template": "sel_t", "limit": 10}))[
        "error"
    ] == "Query failed"  # noqa: E501
    decl.execute_query_template.side_effect = None
    decl.execute_query_template.return_value = [{"col": 1}, {"col": 2}]
    assert (await resolve(source_ctx, "tracker", {"template": "sel_t", "limit": 1}))[
        "rows"
    ] == [{"col": 1}]  # noqa: E501

    c1 = await miniapp_store.create_card(
        user.chat_user_id, title="C1", source="s1", ir={}
    )  # noqa: E501
    await miniapp_store.set_card_pinned(user.chat_user_id, c1, True)
    await miniapp_store.create_card(user.chat_user_id, title="C2", source="s2", ir={})
    assert len((await resolve(source_ctx, "cards.recent", {}))["rows"]) == 2
    assert [
        r["id"] for r in (await resolve(source_ctx, "cards.pinned", {}))["rows"]
    ] == [c1]  # noqa: E501

    monkeypatch.setitem(SOURCES, "boom", SourceSpec("boom", "Boom", {}, None))

    async def _explode(_c: Any, _p: Any) -> Any:
        raise ZeroDivisionError("boom")

    monkeypatch.setitem(RESOLVERS, "boom", _explode)
    res_boom = await resolve(source_ctx, "boom", {})
    assert (res_boom["status"], res_boom["error"]) == (
        "error",
        "This data could not be loaded",
    )  # noqa: E501
