"""The Mini App component catalog: every part Blacki may place on a page.

One definition drives three things: the compiler's validation, the reference
text Blacki reads (``reference_text``), and the manifest the browser renderer
is checked against. Parts carry content, data bindings and limits only. There
are no style fields; ``tone`` is the only visual choice and the user's theme
decides what each tone looks like.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

TONES = ("default", "hot", "inverse", "info", "success", "warning")
CALLOUT_TONES = ("info", "success", "warning")
TARGET_KINDS = (
    "calories_kcal",
    "protein_g",
    "steps",
    "sleep_minutes",
    "water_ml",
    "weekly_training_minutes",
)
BUILTIN_PAGES = ("today", "health", "food", "training", "files")
AGENT_HOME_PAGE = "foryou"


@dataclass(frozen=True)
class Param:
    """One setting of a component, function or action."""

    name: str
    kind: str
    required: bool = False
    default: Any = None
    options: tuple[str, ...] = ()
    min: float | None = None
    max: float | None = None
    max_len: int = 160
    max_items: int = 12
    of: str = "data"
    allowed: tuple[str, ...] = ()
    doc: str = ""


@dataclass(frozen=True)
class ComponentSpec:
    name: str
    group: str
    doc: str
    params: tuple[Param, ...] = ()
    example: str = ""
    implicit_source: str | None = None
    implicit_params: dict[str, str] = field(default_factory=dict)

    def param(self, name: str) -> Param | None:
        return next((p for p in self.params if p.name == name), None)


def _p(name: str, kind: str, **kw: Any) -> Param:
    return Param(name, kind, **kw)


def _r(name: str, kind: str, **kw: Any) -> Param:
    return Param(name, kind, required=True, **kw)


def _t(name: str, max_len: int = 160) -> Param:
    return Param(name, "text", required=True, max_len=max_len)


def _i(name: str, default: int, mn: int, mx: int) -> Param:
    return Param(name, "int", default=default, min=mn, max=mx)


def _ch(name: str, allowed: str, max_items: int) -> Param:
    return Param(
        name, "children", required=True, allowed=(allowed,), max_items=max_items
    )  # noqa: E501


_CH = _r("children", "children", doc="parts to show")
_DATA, _X, _Y = _r("data", "query"), _r("x", "field"), _r("y", "field")
_VAR, _VAL, _UNIT = (
    _r("var", "var"),
    _r("value", "value"),
    _p("unit", "text", max_len=10),
)  # noqa: E501
_FMT = _p(
    "format", "enum", default="text", options=("text", "number", "date", "minutes")
)  # noqa: E501
_TONE = _p("tone", "enum", default="default", options=TONES)
_CTONE = _p("tone", "enum", default="info", options=CALLOUT_TONES)
_STYLE = _p("style", "enum", default="primary", options=("primary", "quiet"))
_KIND = _p(
    "kind", "enum", default="all", options=("all", "images", "documents", "audio")
)  # noqa: E501
_STEP = _p("step", "number", default=1)


def _num(name: str) -> Param:
    return _r(name, "number")


_RAW_COMPONENTS: list[tuple[str, list[tuple[Any, ...]]]] = [
    (
        "Layout",
        [
            (
                "Page",
                "The whole page. Every page and card has one, as root.",
                (_t("title", 60), _CH, _p("subtitle", "text", max_len=200)),
                'root = Page("Recovery", [intro, chart], subtitle: "Last 14 nights")',
            ),  # noqa: E501
            (
                "Section",
                "A titled block of parts.",
                (_t("title", 60), _CH),
                'sleepBlock = Section("Sleep", [stages, avgSleep])',
            ),  # noqa: E501
            (
                "Stack",
                "Parts one under another.",
                (_CH,),
                "group = Stack([header, chart])",
            ),  # noqa: E501
            (
                "Grid",
                "Parts side by side; becomes one column on narrow screens.",
                (_CH, _i("columns", 2, 1, 3)),
                "stats = Grid([hrvStat, rhrStat], columns: 2)",
            ),  # noqa: E501
            (
                "Tabs",
                "Switch between views. Children must be Tab parts.",
                (_ch("tabs", "Tab", 5),),
                'views = Tabs([Tab("HRV", [hrvBars]), Tab("Heart", [rhrLine])])',
            ),  # noqa: E501
            ("Tab", "One tab inside Tabs.", (_t("label", 24), _CH)),
        ],
    ),
    (
        "Text",
        [
            (
                "Header",
                "A title with one optional sentence.",
                (_t("title", 80), _p("text", "text", max_len=200)),
                'intro = Header("Short nights and HRV", "Move the cutoff to explore.")',
            ),  # noqa: E501
            (
                "Text",
                "A paragraph. Only **bold** formatting is allowed.",
                (_r("text", "rich", max_len=800),),
                'why = Text("Deep sleep was **76 min**, a little under your average.")',
            ),  # noqa: E501
            (
                "Callout",
                "A short note that stands out.",
                (_r("text", "rich", max_len=240), _CTONE),
                'note = Callout("Two nights are missing.", tone: "warning")',
            ),  # noqa: E501
            (
                "Empty",
                "What to show when there is nothing yet.",
                (
                    _t("title", 60),
                    _t("text", 200),
                    _p("action", "child", allowed=("Button",)),
                ),
                'none = Empty("No water yet", "Tell Blacki how much you drank.")',
            ),  # noqa: E501
            (
                "Steps",
                "A numbered sequence: how something works, or what to do.",
                (_r("items", "texts", max_items=8, max_len=200),),
                'how = Steps(["Wind down at 23:00", "Lights out by 23:30", "Same wake time"])',  # noqa: E501
            ),
            (
                "Compare",
                "Two or three columns side by side. Children are Side parts.",
                (_ch("sides", "Side", 3),),
                'cmp = Compare([Side("Before", ["6:10 asleep"]), Side("After", ["7:20 asleep"])])',  # noqa: E501
            ),
            (
                "Side",
                "One column inside Compare.",
                (_t("title", 40), _r("items", "texts", max_items=6, max_len=120)),
            ),  # noqa: E501
        ],
    ),
    (
        "Data",
        [
            (
                "Stat",
                "One number or short value with a label.",
                (_t("label", 60), _VAL, _UNIT, _TONE, _p("note", "text", max_len=120)),
                'avgDeep = Stat("Average deep sleep", Avg(sleep.deep), unit: "min", tone: "hot")',  # noqa: E501
            ),
            (
                "StatRow",
                "Two to four Stat parts in a row.",
                (_ch("stats", "Stat", 4),),
                "row = StatRow([avgDeep, shortNights])",
            ),  # noqa: E501
            (
                "KeyBars",
                "A series as key-shaped bars. Rows matching highlight use the accent.",
                (
                    _DATA,
                    _X,
                    _Y,
                    _p("highlight", "predicate"),
                    _i("height", 180, 80, 320),
                ),
                'bars = KeyBars(sleep, "date", "asleep", highlight: asleep >= $cutoff)',
            ),  # noqa: E501
            (
                "StackedBars",
                "Bars split into parts. Children are Series parts.",
                (_DATA, _X, _ch("series", "Series", 4)),
                'stages = StackedBars(sleep, "date", [Series("deep", "Deep"), Series("rem", "REM")])',  # noqa: E501
            ),
            ("Series", "One part of StackedBars.", (_t("field", 40), _t("label", 24))),
            (
                "Line",
                "A trend over time.",
                (_DATA, _X, _Y, _p("min", "number"), _p("max", "number")),
                'weight = Line(body, "date", "kg")',
            ),  # noqa: E501
            (
                "Ring",
                "Progress toward a goal, 0 to 100.",
                (_VAL, _t("label", 80)),
                'hit = Ring(Percent(food, protein >= $goal), "of days reached the goal")',  # noqa: E501
            ),
            (
                "RangeBar",
                "A value shown inside a normal or target band.",
                (
                    _t("label", 60),
                    _VAL,
                    _num("min"),
                    _num("max"),
                    _num("low"),
                    _num("high"),
                    _UNIT,
                ),
                'spo2Band = RangeBar("Blood oxygen", Latest(spo2.value), 85, 100, 95, 100, unit: "%")',  # noqa: E501
            ),
            (
                "Table",
                "Rows and columns for exact values. Children are Column parts.",
                (_DATA, _ch("columns", "Column", 6), _i("limit", 7, 1, 50)),
                'nights = Table(sleep, [Column("date", "Night", format: "date"), Column("asleep", "Asleep", format: "minutes")])',  # noqa: E501
            ),
            (
                "Column",
                "One column of a Table.",
                (_t("field", 40), _t("label", 24), _FMT),
            ),
            (
                "List",
                "Records as rows with a key marker.",
                (
                    _DATA,
                    _r("title", "field"),
                    _p("value", "field"),
                    _p("subtitle", "field"),
                    _UNIT,
                    _i("limit", 6, 1, 20),
                ),
                'recent = List(sessions, "date", value: "minutes", unit: "min")',
            ),  # noqa: E501
        ],
    ),
    (
        "Inputs",
        [
            (
                "Slider",
                "Pick a number in a range. Changes a page value only.",
                (_VAR, _t("label", 40), _num("min"), _num("max"), _STEP, _UNIT),
                'cut = Slider($cutoff, "Short night under", 300, 480, step: 15, unit: "min")',  # noqa: E501
            ),
            (
                "Choice",
                "Pick one of a few options. Changes a page value only.",
                (_VAR, _r("options", "texts", max_items=5, max_len=24)),
                'view = Choice($view, ["Week", "Month"])',
            ),  # noqa: E501
            (
                "Toggle",
                "On or off. Changes a page value only.",
                (_VAR, _t("label", 40)),
                'weekends = Toggle($weekends, "Include weekends")',
            ),  # noqa: E501
            (
                "Stepper",
                "Nudge a number up or down. Changes a page value only.",
                (_VAR, _t("label", 40), _STEP, _UNIT),
                'glasses = Stepper($glasses, "Glasses of water", unit: "glasses")',
            ),  # noqa: E501
        ],
    ),
    (
        "Actions",
        [
            (
                "Button",
                "Runs one action when tapped. Saving actions only run on this tap.",
                (_t("label", 28), _r("action", "action"), _STYLE),
                'save = Button("Save goal", @SaveTarget("protein_g", $goal))',
            ),  # noqa: E501
            (
                "Link",
                "A link to another page in the app.",
                (_t("label", 40), _r("page", "page")),
                'more = Link("See all sleep", "health")',
            ),  # noqa: E501
        ],
    ),
    (
        "Widgets",
        [
            (
                "HealthTrends",
                "Compare 7 or 28 complete days and inspect the daily readings.",
                (_DATA,),
                'trends = HealthTrends(Query("health.history"))',
            ),
            (
                "OctaveWeek",
                "The last 7 days as piano keys; tap a day for its numbers.",
                (),
                "week = OctaveWeek()",
                "health.days",
                {"days": "7"},
            ),  # noqa: E501
            (
                "SleepStages",
                "Nightly sleep split into stages; tap a night.",
                (_i("nights", 14, 7, 30),),
                "stages = SleepStages(nights: 14)",
                "health.sleep",
                {"days": "nights"},
            ),  # noqa: E501
            (
                "FoodSummary",
                "Show the latest logged date and average calories across logged days.",
                (_DATA,),
                'figures = FoodSummary(Query("food.logged_days"))',
            ),
            (
                "MealLog",
                "Logged meals grouped by day, with edit and delete (delete asks first).",  # noqa: E501
                (_i("days", 3, 1, 14),),
                "meals = MealLog(days: 3)",
                "food.meals",
                {"days": "days"},
            ),  # noqa: E501
            (
                "SetLogger",
                "Log sets with weight and rep steppers; Save writes the workout.",
                (_t("exercise", 60), _r("sets", "sets", max_items=10)),
                'squat = SetLogger("Back squat", [[60, 8], [70, 6], [75, 5]])',
            ),  # noqa: E501
            (
                "RestTimer",
                "A countdown between sets with an adjustable length.",
                (_i("seconds", 90, 30, 300),),
                "rest = RestTimer(seconds: 90)",
            ),  # noqa: E501
            (
                "FileList",
                "Your stored files with search and delete (asks first).",
                (_KIND,),
                'files = FileList(kind: "all")',
                "files.list",
            ),  # noqa: E501
            (
                "CardFeed",
                "Cards Blacki made from your chats, newest first.",
                (),
                "feed = CardFeed()",
                "cards.recent",
            ),  # noqa: E501
            (
                "PinnedCards",
                "Cards you pinned, shown on this page.",
                (),
                "pinned = PinnedCards()",
                "cards.pinned",
            ),  # noqa: E501
        ],
    ),
]
COMPONENTS: dict[str, ComponentSpec] = {
    row[0]: ComponentSpec(row[0], grp, *row[1:])
    for grp, rows in _RAW_COMPONENTS
    for row in rows
}


@dataclass(frozen=True)
class FunctionSpec:
    name: str
    doc: str
    signature: str


FUNCTIONS: dict[str, FunctionSpec] = {
    f[0]: FunctionSpec(*f)
    for f in (
        (
            "Query",
            "Name a data source. Only as a whole statement.",
            'sleep = Query("health.sleep", {days: 14})',
        ),  # noqa: E501
        (
            "Count",
            "Rows, optionally only those matching a condition.",
            "Count(sleep)  or  Count(sleep, asleep < $cutoff)",
        ),  # noqa: E501
        (
            "Avg",
            "Average of a field.",
            "Avg(sleep.deep)  or  Avg(sleep.deep, asleep >= 360)",
        ),  # noqa: E501
        ("Sum", "Total of a field.", "Sum(food.kcal)"),
        ("Min", "Smallest value of a field.", "Min(hrv.value)"),
        ("Max", "Largest value of a field.", "Max(hrv.value)"),
        ("Latest", "The most recent row's value.", "Latest(hrv.value)"),
        (
            "Percent",
            "Percent of rows matching a condition, 0 to 100.",
            "Percent(food, protein >= $goal)",
        ),  # noqa: E501
        ("Round", "Round a number.", "Round(Avg(sleep.asleep) / 60, 1)"),
        (
            "Or",
            "The first value that isn't empty.",
            "Or(Latest(targets.protein_g), 140)",
        ),
    )
}

REDUCERS = {"Count", "Avg", "Sum", "Min", "Max", "Latest", "Percent"}


@dataclass(frozen=True)
class ActionSpec:
    name: str
    doc: str
    params: tuple[Param, ...]
    saves: bool = False
    example: str = ""


ACTIONS: dict[str, ActionSpec] = {
    a.name: a
    for a in (
        ActionSpec(
            "Set", "Set a page value.", (_VAR, _VAL), example='@Set($view, "Month")'
        ),  # noqa: E501
        ActionSpec(
            "Navigate",
            "Open another page.",
            (_r("page", "page"),),
            example='@Navigate("health")',
        ),  # noqa: E501
        ActionSpec(
            "AskBlacki",
            "Send a message to Blacki in the Telegram chat after the user confirms.",
            (_t("text", 300),),
            example='@AskBlacki("Why was Monday\'s HRV low?")',
        ),
        ActionSpec("Pin", "Pin this card to Today (cards only).", ()),
        ActionSpec(
            "SaveTarget",
            "Save a daily target to the user's settings.",
            (_r("kind", "enum", options=TARGET_KINDS), _VAL),
            saves=True,
            example='@SaveTarget("protein_g", $goal)',
        ),
        ActionSpec(
            "Log",
            "Add a row through one of the user's saved INSERT query templates.",
            (_t("template", 64), _r("values", "values")),
            saves=True,
            example='@Log("log_water", {ml: $ml})',
        ),
    )
}


def manifest() -> dict[str, Any]:
    """A machine-readable view of the catalog for the browser renderer."""
    return {
        "components": sorted(COMPONENTS),
        "actions": sorted(ACTIONS),
        "functions": sorted(FUNCTIONS),
        "tones": list(TONES),
    }


def _param_doc(p: Param) -> str:
    bits = (
        [f"list of {'/'.join(p.allowed)}"]
        if p.allowed
        else ["|".join(p.options)]
        if p.options
        else [p.kind]
    )
    if p.min is not None and p.max is not None:
        bits.append(f"{p.min:g}..{p.max:g}")
    if p.default is not None:
        bits.append(f"default {p.default}")
    return f"{p.name}{'' if p.required else '?'}: {', '.join(bits)}"


def reference_text() -> str:
    """The catalog as compact text for Blacki."""
    lines = ["COMPONENTS (positional settings in order; '?' = optional, give by name)"]
    for spec in COMPONENTS.values():
        params = "; ".join(_param_doc(p) for p in spec.params) or "no settings"
        lines.append(f"- {spec.name} [{spec.group}] {spec.doc} :: {params}")
        if spec.example:
            lines.append(f"    e.g. {spec.example}")
    lines.append("FUNCTIONS")
    lines.extend(f"- {f.name}: {f.doc}  e.g. {f.signature}" for f in FUNCTIONS.values())
    lines.append("ACTIONS (write with @; saving actions only run when the user taps)")
    for a in ACTIONS.values():
        params = "; ".join(_param_doc(p) for p in a.params) or "no settings"
        lines.append(f"- @{a.name}: {a.doc} :: {params}")
    lines.append(f"TONES: {', '.join(TONES)}")
    return "\n".join(lines)
