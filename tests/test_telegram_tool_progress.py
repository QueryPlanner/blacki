"""Tests for Telegram tool progress label generation and MarkdownV2 validity."""

from typing import Any

import pytest

from blacki.surfaces.telegram.formatting import MARKDOWN_SPECIAL_CHARS
from blacki.surfaces.telegram.progress import describe_tool


def validate_markdown_v2(text: str) -> None:
    """Validate that text adheres strictly to Telegram MarkdownV2 syntax."""
    assert text, "MarkdownV2 text must not be empty"
    assert "**" not in text, f"Empty bold entity found in: {text!r}"

    i, in_bold = 0, False
    while i < len(text):
        char = text[i]
        if char == "\\":
            assert i + 1 < len(text), f"Dangling escape at end of: {text!r}"
            assert text[i + 1] in MARKDOWN_SPECIAL_CHARS, (
                f"Invalid escaped character {text[i + 1]!r} in: {text!r}"
            )
            i += 2
            continue
        if char == "*":
            in_bold = not in_bold
        elif char in MARKDOWN_SPECIAL_CHARS:
            raise AssertionError(
                f"Unescaped MarkdownV2 character {char!r} at index {i} in: {text!r}"
            )
        i += 1

    assert not in_bold, f"Unclosed bold entity in: {text!r}"


EXACT_TOOL_PHRASES: list[tuple[str, dict[str, Any], str]] = [
    (
        "web_search",
        {"query": "high protein foods"},
        "Searching the web for *high protein foods*…",
    ),
    (
        "exa_search",
        {"query": "python 3.13 features"},
        "Searching the web for *python 3\\.13 features*…",
    ),
    ("brave_search", {}, "Searching the web…"),
    ("exa_search", {"num_results": 5}, "Searching the web…"),
    ("brave_search", {"query": "   "}, "Searching the web…"),
    (
        "brave_search",
        {"query": "protein_rich *food* [quick] & vitamins_d3!"},
        "Searching the web for "
        "*protein\\_rich \\*food\\* \\[quick\\] & vitamins\\_d3\\!*…",
    ),
    ("brave_search", {"query": "a" * 80}, f"Searching the web for *{'a' * 59}…*…"),
    (
        "schedule_reminder",
        {"message": "Take vitamins at 9am"},
        "Scheduling reminder for *Take vitamins at 9am*…",
    ),
    ("schedule_reminder", {}, "Scheduling reminder…"),
    ("schedule_reminder", {"message": ""}, "Scheduling reminder…"),
    ("list_reminders", {"include_sent": False}, "Listing reminders…"),
    ("cancel_reminder", {"reminder_id": 42}, "Cancelling reminder…"),
    (
        "log_meal",
        {"description": "Oatmeal with blueberries", "estimated_calories": 350},
        "Logging meal: *Oatmeal with blueberries*…",
    ),
    ("log_meal", {}, "Logging meal…"),
    ("log_meal", {"description": "\t \n"}, "Logging meal…"),
    ("get_calorie_summary", {"days": 7}, "Checking calorie summary…"),
    (
        "edit_meal",
        {"entry_id": 1, "description": "Greek yogurt"},
        "Updating meal: *Greek yogurt*…",
    ),
    ("delete_meal", {"entry_id": 1}, "Deleting meal entry…"),
    (
        "set_calorie_goal",
        {"daily_calories": 2500},
        "Setting calorie goal to *2500* kcal…",
    ),
    (
        "set_training_program",
        {"program_name": "Hypertrophy Block A"},
        "Setting training program to *Hypertrophy Block A*…",
    ),
    ("get_todays_training", {}, "Checking today's training…"),
    (
        "log_training",
        {"session_type": "Upper Body Strength"},
        "Logging training for *Upper Body Strength*…",
    ),
    (
        "advance_training_cycle",
        {"program_name": "PPL"},
        "Advancing training cycle for *PPL*…",
    ),
    (
        "get_training_history",
        {"exercise_name": "bench_press"},
        "Checking training history for *bench\\_press*…",
    ),
    ("get_training_history", {}, "Checking training history…"),
    ("get_training_metrics", {}, "Fetching training metrics…"),
    ("update_training_metrics", {}, "Updating training metrics…"),
    ("delete_workout", {"session_id": 3}, "Deleting workout…"),
    ("log_workout", {"split_day": "Legs"}, "Logging workout for *Legs*…"),
    ("get_last_workout", {"split_day": "Push"}, "Checking last workout for *Push*…"),
    (
        "set_workout_split",
        {"split_name": "Upper/Lower"},
        "Setting workout split to *Upper/Lower*…",
    ),
    ("get_todays_workout", {}, "Checking today's workout…"),
    ("create_custom_table", {"table_name": "books"}, "Creating table *books*…"),
    ("delete_custom_table", {"table_name": "books"}, "Deleting table *books*…"),
    (
        "create_query_template",
        {"template_name": "find_unread"},
        "Creating query template *find\\_unread*…",
    ),
    (
        "execute_query_template",
        {"template_name": "find_unread"},
        "Running query template *find\\_unread*…",
    ),
    ("list_custom_tables_and_templates", {}, "Listing custom tables and queries…"),
    (
        "sandbox_run_command",
        {"command": "pytest -v"},
        "Running *pytest \\-v* in sandbox…",
    ),
    ("sandbox_run_command", {"command": "   "}, "Running command in sandbox…"),
    (
        "sandbox_execute_code",
        {"language": "python"},
        "Executing *python* code in sandbox…",
    ),
    ("sandbox_write_file", {"path": "test.py"}, "Writing file *test\\.py* in sandbox…"),
    ("sandbox_read_file", {"path": "test.py"}, "Reading file *test\\.py* in sandbox…"),
    ("sandbox_list_files", {"path": "src/"}, "Listing files in *src/* in sandbox…"),
    (
        "sandbox_send_file_to_user",
        {"path": "report.pdf"},
        "Sending file *report\\.pdf* from sandbox…",
    ),
    (
        "sandbox_view_image",
        {"path": "photo.png"},
        "Viewing image *photo\\.png* from sandbox…",
    ),
    (
        "get_current_weather",
        {"location": "London"},
        "Checking current weather for *London*…",
    ),
    ("get_current_weather", {"location": " "}, "Checking current weather…"),
    (
        "get_weather_forecast",
        {"location": "Tokyo"},
        "Fetching weather forecast for *Tokyo*…",
    ),
    ("get_health_summary", {"days": 7}, "Fetching health summary…"),
    ("query_health_data", {"metric": "steps"}, "Querying stored health records…"),
    (
        "save_memory",
        {"text": "User prefers vegetarian meals"},
        "Saving memory: *User prefers vegetarian meals*…",
    ),
    ("save_memory", {"text": " "}, "Saving to memory…"),
    ("search_memory", {"query": "preferences"}, "Searching memory for *preferences*…"),
    ("get_all_memories", {}, "Retrieving all memories…"),
    ("get_memory", {}, "Retrieving memory…"),
    ("update_memory", {}, "Updating memory…"),
    ("delete_memory", {}, "Deleting memory…"),
    ("preload_memory", {}, "Loading memories…"),
    ("send_text_to_speech", {"text": "Hello!"}, "Generating speech…"),
    ("load_skill", {"name": "explore_repo"}, "Loading skill *explore\\_repo*…"),
    ("load_skill", {}, "Loading skill…"),
    ("load_skill", {"name": " "}, "Loading skill…"),
    ("gmail_search_messages", {"query": "invoices"}, "Searching Gmail for *invoices*…"),
    ("gmail_search_messages", {}, "Searching Gmail…"),
    ("gmail_get_thread", {}, "Reading email…"),
    ("gmail_create_draft", {}, "Drafting email…"),
    ("gmail_list_drafts", {}, "Checking drafts…"),
    ("gmail_modify_thread_labels", {}, "Updating Gmail labels…"),
    ("log_calories", {"some_arg": "val"}, "Working on log calories…"),
    ("fetch_spotify_playlist", {}, "Working on fetch spotify playlist…"),
    ("some.mcp.tool-v2", {}, "Working on some mcp tool v2…"),
]


@pytest.mark.parametrize(("tool_name", "args", "expected"), EXACT_TOOL_PHRASES)
def test_describe_tool_exact_and_valid_markdown_v2(
    tool_name: str, args: dict[str, Any], expected: str
) -> None:
    result = describe_tool(tool_name, args)
    assert result == expected
    validate_markdown_v2(result)

    complex_args = {
        k: (f"special._*[]()~`>#+-=|{{}}.! {v}" if isinstance(v, str) else v)
        for k, v in args.items()
    }
    validate_markdown_v2(describe_tool(tool_name, complex_args))
    validate_markdown_v2(describe_tool(tool_name, dict.fromkeys(args, "   ")))
    validate_markdown_v2(describe_tool(tool_name, {}))


def test_elapsed_collapse_text_and_gmail_fallback() -> None:
    validate_markdown_v2("✓ Worked for 2m 5s")
    assert (
        describe_tool("gmail_custom_action", {})
        == "Working with Gmail (custom action)…"
    )
