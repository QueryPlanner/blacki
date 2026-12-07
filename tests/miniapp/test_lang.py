from __future__ import annotations

import inspect
import sys

import pytest

from blacki.surfaces.miniapp.compiler import compile_program
from blacki.surfaces.miniapp.lang import (
    MAX_EXPRESSION_OPERATORS,
    MAX_SOURCE_BYTES,
    BinaryOp,
    Call,
    Expr,
    FieldAccess,
    LangError,
    ListExpr,
    Literal,
    Negate,
    ObjectExpr,
    Program,
    Ref,
    Statement,
    Token,
    VarRef,
    _Parser,
    format_expr,
    parse,
)


def test_program_manipulation_and_eof() -> None:
    p = Program()
    p.set(Statement("title", Literal(1, "Hello"), 1))
    p.set(Statement("count", Literal(2, 42), 2, is_var=True))
    assert p.order == ["title", "$count"]
    p.set(Statement("title", Literal(3, "World"), 3))
    assert p.order == ["title", "$count"] and 'title = "World"' in p.to_source()
    assert "$count = 42" in p.to_source()
    assert (p.remove("title"), p.remove("nope"), p.order) == (True, False, ["$count"])

    assert "x" in parse("x = 1").statements and not parse("").statements
    toks = [
        Token("newline", "\n", 1),
        Token("name", "x", 2),
        Token("op", "=", 2),
        Token("number", "1", 2),
        Token("eof", "", 2),
    ]
    assert "x" in _Parser(toks).program().statements


@pytest.mark.parametrize(
    ("node", "expected"),
    [
        (Literal(1, None), "null"),
        (Literal(1, True), "true"),
        (Literal(1, False), "false"),
        (Literal(1, 'hello\n"world\\'), r'"hello\n\"world\\"'),
        (Literal(1, 3.14), "3.14"),
        (ListExpr(1, (Literal(1, 1), Literal(1, 2))), "[1, 2]"),
        (ObjectExpr(1, (("a", Literal(1, 1)), ("b", Literal(1, 2)))), "{a: 1, b: 2}"),
        (Ref(1, "myRef"), "myRef"),
        (VarRef(1, "myVar"), "$myVar"),
        (
            Call(1, "Func", (Literal(1, 1),), (("k", Literal(1, "v")),)),
            'Func(1, k: "v")',
        ),  # noqa: E501
        (Call(1, "Act", (), (("opt", Literal(1, True)),), True), "@Act(opt: true)"),
        (FieldAccess(1, Ref(1, "row"), "field"), "row.field"),
        (BinaryOp(1, "+", Literal(1, 1), Literal(1, 2)), "1 + 2"),
        (
            BinaryOp(
                1, "*", BinaryOp(1, "+", Literal(1, 1), Literal(1, 2)), Literal(1, 3)
            ),
            "(1 + 2) * 3",
        ),  # noqa: E501
        (Negate(1, BinaryOp(1, "+", Literal(1, 1), Literal(1, 2))), "-(1 + 2)"),
        (Negate(1, Literal(1, 5)), "-5"),
    ],
)
def test_format_expr(node: Expr, expected: str) -> None:
    assert format_expr(node) == expected


def test_tokenize_and_parse_valid() -> None:
    src = """
    # Full valid program
    $goal = 120
    root = Page("My Page", [card1], subtitle: "A note")
    card1 = Card("Card Title", [t1])
    t1 = Text("Hello \\n \\t \\" \\\\ world")
    calc = -row.val + (2 * 3 - 4 / 2)
    cmp1 = (a <= b) != (c >= d)
    cmp2 = (e < f) == (g > h)
    act = @RunAction(a, b: 2)
    obj = {x: 1, "y": 2}
    empty_obj = {}
    lst = [1, 2]
    empty_lst = []
    call_no_args = Query()
    bool_t = true
    bool_f = false
    null_v = null
    float_num = 12_3.45_6
    use_var = $goal
    """
    prog = parse(src)
    expected = {
        "$goal",
        "root",
        "card1",
        "t1",
        "calc",
        "cmp1",
        "cmp2",
        "act",
        "obj",
        "empty_obj",
        "lst",
        "empty_lst",
        "call_no_args",
        "bool_t",
        "bool_f",
        "null_v",
        "float_num",
        "use_var",
    }
    assert expected <= set(prog.statements)


@pytest.mark.parametrize(
    ("src", "match"),
    [
        ("x = 1\n" + " " * (MAX_SOURCE_BYTES + 10), "larger than 16 KB"),
        ('x = "unclosed\n', "missing its closing quote"),
        ('x = "unclosed', "missing its closing quote"),
        (r'x = "bad \z"', r"unknown escape \\z"),
        ("x = 1.2.3", "bad number 1.2.3"),
        ("x = 1.", "bad number 1."),
        ("x = %", "unexpected character"),
        ("x = [1, 2", "a bracket is never closed"),
        ("123 = 456", "a line must start with a name"),
        ("x + 1", "expected '=' but found"),
        ("x = 1 extra", "unexpected 'extra' after the expression"),
        ("\n".join(f"st_{i} = {i}" for i in range(205)), "more than 200 statements"),
        ("x = " + "(" * 40 + "1" + ")" * 40, "expression is nested too deeply"),
        ("x = a.123", "expected a field name after '.'"),
        ("x = $123", r"expected a page value name after '\$'"),
        ("x = @123", "expected an action name after '@'"),
        ("x = {1: 2}", "object keys must be names"),
        ("x = Func(a: 1, a: 2)", "setting 'a' is given twice"),
        ("x = Func(a: 1, 2)", "put named settings after the others"),
        ("x = =", "unexpected"),
        ("x = +", "unexpected"),
    ],
)
def test_tokenize_and_parse_errors(src: str, match: str) -> None:
    with pytest.raises(LangError, match=match):
        parse(src)


@pytest.mark.parametrize(
    ("tail", "match"),
    [
        ([Token("newline", "\n", 1)], "unexpected end of line"),
        (
            [Token("op", "$", 1), Token("number", "123", 1)],
            r"page value name after '\$'",
        ),  # noqa: E501
        ([Token("op", "@", 1), Token("number", "123", 1)], "action name after '@'"),
    ],
)
def test_parser_synthetic_tokens(tail: list[Token], match: str) -> None:
    toks = [Token("name", "x", 1), Token("op", "=", 1), *tail, Token("eof", "", 1)]
    with pytest.raises(LangError, match=match):
        _Parser(toks).program()


@pytest.mark.parametrize(
    "expr",
    ["- " * 200 + "1", " + ".join(["1"] * 201), "- " * MAX_EXPRESSION_OPERATORS + "1"],
    ids=["unary-200", "sum-200", "unary-at-budget"],
)
def test_operator_chains_within_budget(expr: str) -> None:
    prog = parse(f'x = {expr}\nroot = Page("T", [Text("Hi")])')
    assert prog.to_source() and "root" in compile_program(prog)


@pytest.mark.parametrize(
    "expr",
    [
        "- " * (MAX_EXPRESSION_OPERATORS + 1) + "1",
        " + ".join(["1"] * (MAX_EXPRESSION_OPERATORS + 2)),
        "a" + ".b" * (MAX_EXPRESSION_OPERATORS + 1),
        "- " * 2000 + "1",
        " + ".join(["1"] * 3000),
    ],
)
def test_operator_chains_over_budget(expr: str) -> None:
    with pytest.raises(
        LangError, match=f"at most {MAX_EXPRESSION_OPERATORS} operators"
    ):
        parse(f"x = {expr}")


def test_parse_converts_real_recursion_error() -> None:
    nested = "(" * 30 + "1" + ")" * 30
    orig = sys.getrecursionlimit()
    sys.setrecursionlimit(len(inspect.stack(0)) + 60)
    try:
        with pytest.raises(LangError, match="expression is nested too deeply") as info:
            parse(f"x = {nested}")
    finally:
        sys.setrecursionlimit(orig)
    assert isinstance(info.value.__cause__, RecursionError)
