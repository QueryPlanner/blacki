from __future__ import annotations

import pytest

import blacki.surfaces.miniapp.compiler as comp
from blacki.surfaces.miniapp.catalog import (
    BUILTIN_PAGES,
    ActionSpec,
    ComponentSpec,
    FunctionSpec,
    Param,
)
from blacki.surfaces.miniapp.compiler import CompileError, _Ctx, _deref, compile_program
from blacki.surfaces.miniapp.lang import Literal, Ref, Statement, parse
from blacki.surfaces.miniapp.store import builtin_source


def _p(item: str, prefix: str = "") -> str:
    return (
        f'{prefix}\nroot = Page("T", [{item}])'
        if prefix
        else f'root = Page("T", [{item}])'
    )  # noqa: E501


def test_compile_all_builtin_pages() -> None:
    for page_id in BUILTIN_PAGES:
        ir = compile_program(parse(builtin_source(page_id)))
        assert ir["version"] == 1 and ir["title"] and ir["root"]["type"] == "Page"


def test_compile_valid_page_card_and_components() -> None:
    src = """
    $goal = 120
    $dyn = Or(Round(1.234, 1), 100)
    $flag = true
    $txt = "initial"
    $opt = "A"
    sleep_q = Query("health.sleep", {days: 14})
    targets = Query("targets")
    items = [sec1, oct1, bars, tbl, btn, sl, stp, tog, ch, stat1]
    root = Page("Recovery", items, subtitle: "Sub")
    sec1 = Section("Sleep", [stages, Grid([Text("Hello **world**")])])
    stages = SleepStages(nights: 7)
    oct1 = OctaveWeek()
    bars = StackedBars(sleep_q, "date", [Series("deep", "Deep")])
    tbl = Table(sleep_q, [Column("date", "Date")], limit: 10)
    btn = Button("Click", @AskBlacki("Why is HRV low?"))
    sl = Slider($goal, "Goal", -50, 250, step: 5, unit: "m")
    stp = Stepper($goal, "Step", step: 10, unit: "m")
    tog = Toggle($flag, "Enable")
    ch = Choice($opt, ["A", "B"])
    stat1 = Stat("Avg", Avg(sleep_q.asleep), unit: "m", tone: "default", note: "n")
    """
    ir = compile_program(parse(src))
    assert (ir["version"], ir["title"], ir["root"]["type"]) == (1, "Recovery", "Page")
    assert "sleep_q" in ir["queries"] and {"goal", "dyn"} <= set(ir["vars"])

    card_ir = compile_program(
        parse('root = Page("Card", [Button("Pin", @Pin())])'), kind="card"
    )
    assert card_ir["title"] == "Card"

    more = """
    $val = 50
    targets = Query("targets")
    root = Page("More", [
        Callout("Notice", tone: "info"),
        Compare([Side("Before", ["A"]), Side("After", ["B"])]),
        Empty("Empty", "No data", action: Button("Go", @Navigate(page: "health"))),
        RestTimer(seconds: 60),
        SetLogger("Bench", [[60, 8], [70.5, 6]]),
        Steps(["Step 1", "Step 2"]),
        Button("Set", @Set($val, 100)),
        Button("Log", @Log("log_water", {ml: 250})),
        Button("Save", @SaveTarget("protein_g", $val)),
        RangeBar("HRV", 65, 20, 120, 40, 80, unit: "ms"),
        Line(targets, "calories_kcal", "protein_g", min: 0, max: 500),
        Link("Health", "health"),
    ])
    """
    assert compile_program(parse(more))["root"]["type"] == "Page"


def test_compile_unused_shorthand_inline_query_and_negate() -> None:
    prog = parse(
        'unused_sec = Section("U", [Text("Hi")])\n'
        "$unused_var = 10\n"
        'unused_q = Query("health.days")\n'
        'root = Page("T", [Text("C")])'
    )
    ir = compile_program(prog, keep_all_queries=False)
    assert {"unused_sec", "$unused_var", "unused_q"} <= set(ir["unused"])
    assert "unused_q" not in ir["queries"]
    assert "unused_q" in compile_program(prog, keep_all_queries=True)["queries"]

    # Field shorthand Ref + inline Query + Negate in _expr
    ir2 = compile_program(
        parse(
            'q = Query("health.days")\n'
            "$x = -(Latest(q.steps))\n"
            'root = Page("T", [KeyBars(Query("health.sleep"), date, asleep), Stat("S", $x)])'  # noqa: E501
        )
    )
    assert "_q1" in ir2["queries"]
    assert ir2["root"]["props"]["children"][0]["props"]["x"] == "date"
    assert ir2["vars"]["x"]["init"]["k"] == "neg"


_ERROR_CASES = [
    ("x = 1", "there is no root line"),
    ('root = Text("Hi")', r"root must be a Page\(\.\.\.\)"),
    (_p('Text("Hi")', "$a = 10\n$b = $a + 5"), r"\$b can't start from another"),
    (_p('Text("Hi")', "$a = 10\n$c = -($a)"), r"\$c can't start from another"),
    (_p('Text("Hi")', "$a = 10\n$d = Round($a)"), r"\$d can't start from another"),
    (_p('Text("Hi")', f'$a = "{"x" * 125}"'), r"\$a text is too long"),
    (_p('Text("Hi")', 'q = Query(source: "health.sleep")'), "write queries as"),
    (_p('Text("Hi")', 'q = Query("unknown.src")'), "unknown data source 'unknown.src'"),
    (_p('Text("Hi")', 'q = Query("health.sleep", 14)'), "must be an object"),
    (_p('Text("Hi")', 'q = Query("health.sleep", {days: 999})'), "whole number 1..90"),
    (
        _p('Text("Hi")', "\n".join(f'q{i} = Query("health.days")' for i in range(9))),
        "at most 8 data sources",
    ),
    (
        _p(
            'OctaveWeek(), Text("Hi")',
            "\n".join(f'q{i} = Query("health.days")' for i in range(8)),
        ),  # noqa: E501
        "at most 8 data sources",
    ),
    (_p("missing"), "'missing' is not defined"),
    (_p("a", "a = b\nb = a"), "'a' refers to itself"),
    (_p("sec", "sec = 123"), "expected a part such as Stat"),
    (_p("Statx()"), "unknown part 'Statx'; did you mean Stat?"),
    (_p('Tabs([Stat("S", 1)])'), "Stat can't go here; expected Tab"),
    (_p('Text("Hi", "extra")'), "Text takes at most 1 settings"),
    (_p('Text("Hi", bad: 1)'), "Text has no setting 'bad'"),
    (_p('Text("Hi", text: "Dup")'), "Text setting 'text' is given twice"),
    (_p("Text()"), "Text needs 'text'"),
    (_p("Text(123)"), "Text text must be text in quotes"),
    (_p(f'Header("{"a" * 90}")'), "longer than 80 characters"),
    (_p('Text("<script>")'), r"can't contain < or >; only \*\*bold\*\* is allowed"),
    (_p('Slider($g, "G", "bad", 200)', "$g = 100"), "must be a number"),
    (_p("MealLog(days: 99)"), "MealLog days must be between 1 and 14"),
    (_p('Empty("T", 123)'), "Empty text must be text in quotes"),
    (_p('Callout("Hi", tone: "bad")'), "must be one of info, success, warning"),
    (_p("Steps(123)"), "must be a list of text"),
    (_p("Steps([])"), "needs 1 to 8 items"),
    (_p("Steps([123])"), "items must be short text"),
    (_p('Button("N", @Navigate("BAD!"))'), 'must be a page id like "health"'),
    (_p('SetLogger("Bench", 123)'), r"must be a list like \[\[60, 8\], \[70, 6\]\]"),
    (_p('SetLogger("Bench", [[600, 8]])'), r"kg 0\.\.500 and reps 1\.\.100"),
    (_p('Table("not_q", [Column("date", "A")])'), "must name a Query"),
    (_p('KeyBars(Query("unknown.src"), "x", "y")'), "unknown data source"),
    (_p('HealthTrends(Query("health.sleep"))'), "HealthTrends needs Query"),
    (
        _p('Table(q, [Column("bad", "B")])', 'q = Query("health.sleep")'),
        "not in this data",
    ),  # noqa: E501
    (
        _p('KeyBars(q, 123, "asleep")', 'q = Query("health.sleep")'),
        "field name in quotes",
    ),  # noqa: E501
    (
        _p('KeyBars(q, "bad", "asleep")', 'q = Query("health.sleep")'),
        "not in this data",
    ),  # noqa: E501
    (_p('Slider(100, "G", 50, 200)'), r"must be a page value like \$goal"),
    (_p('Section("S", 123)'), r"must be a list like \[a, b\]"),
    (_p(", ".join('Text("x")' for _ in range(15))), "holds at most 12 parts"),
    (_p('Text("Hi")', f'$v = Or("{"x" * 205}", "fb")'), "text value is too long"),
    (_p('Stat("S", $undeclared + 1)'), r"\$undeclared is not declared"),
    (_p('Stat("S", missing + 1)'), "'missing' is not defined"),
    (_p('Stat("S", q)', 'q = Query("health.days")'), "q is data; use Count"),
    (_p('Stat("S", x)', "x = y\ny = x"), "'x' refers to itself"),
    (_p('Stat("S", q.steps)', 'q = Query("health.days")'), "use Latest"),
    (_p('Stat("S", Text("Hi"))'), "Text is a part, not a value"),
    (_p('Stat("S", Rounds(1))'), "unknown function 'Rounds'; did you mean Round?"),
    (_p('Stat("S", Round(1, digits: 2))'), "Round takes no named settings"),
    (_p('Stat("S", Round())'), "write Round"),
    (_p('Stat("S", Round(1.23, 5))'), "Round digits must be 0 to 3"),
    (_p('Stat("S", Or(1))'), "write Or"),
    (_p('Stat("S", Avg())'), "Avg takes data and an optional condition"),
    (_p('Stat("S", Avg(123))'), "Avg needs data like"),
    (_p('Stat("S", Avg(not_q.steps))', "not_q = 123"), "'not_q' is not a Query"),
    (_p('Stat("S", Avg(q))', 'q = Query("health.days")'), "Avg needs a field"),
    (_p('Stat("S", Avg(q.nope))', 'q = Query("health.days")'), "'nope' is not in q"),
    (
        _p('Stat("S", Percent(q))', 'q = Query("health.days")'),
        "Percent needs a condition",
    ),  # noqa: E501
    (_p('Stat("S", [1, 2])'), "this can't be used as a value"),
    (_p('Button("B", Navigate("health"))'), r"an action starts with @"),
    (
        _p('Button("B", @Navigates("health"))'),
        "unknown action @Navigates; did you mean @Navigate?",
    ),  # noqa: E501
    (_p('Button("B", @Pin())'), "@Pin only works on cards"),
    (_p('Button("B", @Navigate("health", "extra"))'), "@Navigate takes at most 1"),
    (_p('Button("B", @Navigate())'), "@Navigate needs 'page'"),
    (_p('Button("B", @Set($undef, 10))'), r"@Set var must be a declared \$value"),
    (_p('Button("B", @Log("t", 123))'), r"@Log values must be an object"),
    (_p('Button("B", @Log("t", {"BAD-C": 1}))'), "@Log column 'BAD-C' must be"),
    (_p('Button("B", @AskBlacki(""))'), "@AskBlacki text must be literal text"),
    (
        _p('Button("B", @Log("BAD T", {ml: 1}))'),
        "@Log template must be a lowercase name",
    ),  # noqa: E501
]


@pytest.mark.parametrize(("src", "match"), _ERROR_CASES)
def test_compile_errors(src: str, match: str) -> None:
    with pytest.raises(CompileError, match=match):
        compile_program(parse(src))


def test_compiler_limits_and_synthetic_specs(monkeypatch: pytest.MonkeyPatch) -> None:
    # Null literal var
    prog = parse('$a = 1\nroot = Page("T", [Text("Hi")])')
    prog.statements["$a"] = Statement("a", Literal(1, None), 1, is_var=True)
    with pytest.raises(CompileError, match="must start as a number"):
        compile_program(prog)

    # Error cap at 25
    bad = "\n".join(f"r{i} = Text({i})" for i in range(30))
    with pytest.raises(CompileError) as exc:
        compile_program(parse(f'root = Page("T", [Text("Hi")])\n{bad}'))
    assert len(exc.value.errors) == 25

    # Deref loop > 50
    chain = "\n".join(f"a{i} = a{i + 1}" for i in range(60)) + "\na60 = a0"
    assert isinstance(_deref(_Ctx(parse(chain), "page"), Ref(1, "a0")), Ref)

    # Depth > MAX_DEPTH and nodes > MAX_NODES
    nested = 'Text("deep")'
    for _ in range(9):
        nested = f"Stack([{nested}])"
    with pytest.raises(CompileError, match="nested too deeply"):
        compile_program(parse(_p(nested)))

    four = ", ".join('Text("x")' for _ in range(4))
    inner = ", ".join(f"Stack([{four}])" for _ in range(10))
    outer = ", ".join(f"Stack([{inner}])" for _ in range(10))
    with pytest.raises(CompileError, match="at most 300 parts"):
        compile_program(parse(_p(outer)))

    # Missing Page spec (_BailError on root)
    with monkeypatch.context() as mp:
        mp.setattr(
            comp,
            "COMPONENTS",
            {k: v for k, v in comp.COMPONENTS.items() if k != "Page"},
        )
        with pytest.raises(CompileError, match="unknown part 'Page'"):
            compile_program(parse(_p('Text("Hi")')))

    # Synthetic specs for uncovered param, function, and action branches
    extras = {
        "BadImp": ComponentSpec(
            "BadImp",
            "D",
            "d",
            (),
            implicit_source="health.sleep",
            implicit_params={"days": "999"},  # noqa: E501
        ),
        "DBool": ComponentSpec(
            "DBool", "C", "d", (Param("flag", "bool", required=True),)
        ),  # noqa: E501
        "DPred": ComponentSpec(
            "DPred",
            "D",
            "d",
            (
                Param("cond", "predicate", of="data", required=True),
                Param("data", "query", required=True),
            ),  # noqa: E501
        ),
        "DUnk": ComponentSpec(
            "DUnk", "D", "d", (Param("u", "unknown_kind", required=True),)
        ),  # noqa: E501
    }
    monkeypatch.setattr(comp, "COMPONENTS", {**comp.COMPONENTS, **extras})
    monkeypatch.setattr(
        comp, "FUNCTIONS", {**comp.FUNCTIONS, "DFn": FunctionSpec("DFn", "d", "s")}
    )
    monkeypatch.setattr(
        comp,
        "ACTIONS",
        {**comp.ACTIONS, "DAct": ActionSpec("DAct", "d", (Param("opt", "text"),))},
    )

    for src, match in (
        (_p("BadImp()"), "whole number 1..90"),
        (_p("DBool(123)"), "must be true or false"),
        (_p("DPred(1 == 1, bad)", "bad = 123"), "must name a Query"),
        (_p("DUnk(1)"), "unsupported kind"),
        (_p('Stat("S", DFn())'), "DFn can't be used here"),
    ):
        with pytest.raises(CompileError, match=match):
            compile_program(parse(src))

    assert (
        compile_program(parse(_p("DBool(true)")))["root"]["props"]["children"][0][
            "props"
        ]["flag"]
        is True
    )  # noqa: E501
    ir_any = compile_program(
        parse(_p("DPred(any_f > 10, q)", 'q = Query("tracker", {template: "water"})'))
    )
    assert ir_any["root"]["props"]["children"][0]["props"]["cond"]["l"]["f"] == "any_f"
    assert (
        compile_program(parse(_p('Button("B", @DAct())')))["root"]["props"]["children"][
            0
        ]["props"]["action"]["args"]
        == {}
    )  # noqa: E501
