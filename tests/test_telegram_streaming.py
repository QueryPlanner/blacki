import pytest

from blacki.surfaces.telegram.streaming import _get_open_entities, split_long_message


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("hello *world", ["*"]),
        ("hello *world*", []),
        ("hello *world _and_", ["*"]),
        ("hello *world _and", ["*", "_"]),
        ("hello *world `and", ["*", "`"]),
        ("hello *world ```and", ["*", "```"]),
        ("hello *world ```and*", ["*", "```"]),
        ("hello \\*world", []),
        ("hello ||spoiler", ["||"]),
        ("hello __underline", ["__"]),
        ("```code```", []),
        ("```code `inline` ```", []),
        ("`inline ``` code`", []),
        ("`inline`", []),
        ("__underline__", []),
        ("||spoiler||", []),
        ("~strikethrough~", []),
    ],
)
def test_get_open_entities(text: str, expected: list[str]) -> None:
    assert _get_open_entities(text) == expected


@pytest.mark.parametrize(
    ("text", "limit", "expected"),
    [
        ("hello world that is very long", 15, ["hello world", "that is very", "long"]),
        (
            "hello *bold text that is very long*",
            20,
            ["hello *bold text*", "*that is very long*"],
        ),
        (
            "hello *bold _and italic_ text*",
            20,
            ["hello *bold _and_*", "*_italic_ text*"],
        ),
        (
            "hello ```python code block that is very long```",
            30,
            ["hello ```python code block```", "```that is very long```"],
        ),
        (
            "*bold" + "A" * 40,
            20,
            ["*boldAAAAAAAAAAAAAA*", "*AAAAAAAAAAAAAAAAAA*", "*AAAAAAAA"],
        ),
        (
            "*boldA    BBBBBBBBBB " + "C" * 10,
            20,
            ["*boldA*", "*BBBBBBBBBB*", "*CCCCCCCCCC"],
        ),
        ("*_~A", 2, ["*_", "~A"]),
        (r"aaaa\*bbbb", 5, ["aaaa", r"\*bbb", "b"]),
    ],
)
def test_split_long_message(text: str, limit: int, expected: list[str]) -> None:
    chunks = split_long_message(text, limit=limit)
    assert chunks == expected
    assert all(len(c) <= limit for c in chunks)
    assert all(not c.endswith("\\") for c in chunks)
