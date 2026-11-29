"""Human-readable tool progress descriptions for Telegram status updates."""

from __future__ import annotations

from typing import Any

from blacki.telegram.formatting import escape_markdown_plain
from blacki.tools.action_identity import meal_action_name

_MAX_ARG_LENGTH = 60


def _format_salient_arg(value: Any) -> str:
    """Format and escape a salient argument for MarkdownV2 insertion.

    Truncates values longer than 60 characters with '…' (U+2026). Escapes all
    MarkdownV2 control characters using ``escape_markdown_plain``.
    Returns an empty string if the value is empty or whitespace-only.

    Args:
        value: The argument value to format.

    Returns:
        MarkdownV2-escaped and length-bounded string.
    """
    if value is None:
        return ""
    text = str(value).strip()
    if not text:
        return ""
    if len(text) > _MAX_ARG_LENGTH:
        text = text[: _MAX_ARG_LENGTH - 1] + "…"
    return escape_markdown_plain(text)


def _humanize_symbol(symbol: str) -> str:
    """Convert an internal symbol into human words (e.g. 'mcp.tool-name')."""
    cleaned = (
        symbol.replace("_", " ").replace("-", " ").replace(".", " ").strip().lower()
    )
    normalized = " ".join(cleaned.split())
    return escape_markdown_plain(normalized)


# Tool name -> (salient argument, phrase with that argument, phrase without it).
_ARGUMENT_PHRASES: dict[str, tuple[str, str, str]] = {
    "web_search": ("query", "Searching the web for *{}*…", "Searching the web…"),
    "brave_search": ("query", "Searching the web for *{}*…", "Searching the web…"),
    "exa_search": ("query", "Searching the web for *{}*…", "Searching the web…"),
    "schedule_reminder": (
        "message",
        "Scheduling reminder for *{}*…",
        "Scheduling reminder…",
    ),
    "log_meal": ("description", "Logging meal: *{}*…", "Logging meal…"),
    "edit_meal": ("description", "Updating meal: *{}*…", "Updating meal…"),
    "set_calorie_goal": (
        "daily_calories",
        "Setting calorie goal to *{}* kcal…",
        "Setting calorie goal…",
    ),
    "set_training_program": (
        "program_name",
        "Setting training program to *{}*…",
        "Setting training program…",
    ),
    "log_training": (
        "session_type",
        "Logging training for *{}*…",
        "Logging training…",
    ),
    "advance_training_cycle": (
        "program_name",
        "Advancing training cycle for *{}*…",
        "Advancing training cycle…",
    ),
    # Legacy workout tools
    "log_workout": ("split_day", "Logging workout for *{}*…", "Logging workout…"),
    "get_last_workout": (
        "split_day",
        "Checking last workout for *{}*…",
        "Checking last workout…",
    ),
    "set_workout_split": (
        "split_name",
        "Setting workout split to *{}*…",
        "Setting workout split…",
    ),
    "create_custom_table": ("table_name", "Creating table *{}*…", "Creating table…"),
    "delete_custom_table": ("table_name", "Deleting table *{}*…", "Deleting table…"),
    "create_query_template": (
        "template_name",
        "Creating query template *{}*…",
        "Creating query template…",
    ),
    "execute_query_template": (
        "template_name",
        "Running query template *{}*…",
        "Running query template…",
    ),
    "sandbox_run_command": (
        "command",
        "Running *{}* in sandbox…",
        "Running command in sandbox…",
    ),
    "sandbox_execute_code": (
        "language",
        "Executing *{}* code in sandbox…",
        "Executing code in sandbox…",
    ),
    "sandbox_write_file": (
        "path",
        "Writing file *{}* in sandbox…",
        "Writing file in sandbox…",
    ),
    "sandbox_read_file": (
        "path",
        "Reading file *{}* in sandbox…",
        "Reading file in sandbox…",
    ),
    "sandbox_list_files": (
        "path",
        "Listing files in *{}* in sandbox…",
        "Listing files in sandbox…",
    ),
    "sandbox_send_file_to_user": (
        "path",
        "Sending file *{}* from sandbox…",
        "Sending file from sandbox…",
    ),
    "sandbox_view_image": (
        "path",
        "Viewing image *{}* from sandbox…",
        "Viewing image from sandbox…",
    ),
    "get_current_weather": (
        "location",
        "Checking current weather for *{}*…",
        "Checking current weather…",
    ),
    "get_weather_forecast": (
        "location",
        "Fetching weather forecast for *{}*…",
        "Fetching weather forecast…",
    ),
    "save_memory": ("text", "Saving memory: *{}*…", "Saving to memory…"),
    "search_memory": ("query", "Searching memory for *{}*…", "Searching memory…"),
    "load_skill": ("name", "Loading skill *{}*…", "Loading skill…"),
}

_PLAIN_PHRASES: dict[str, str] = {
    "list_reminders": "Listing reminders…",
    "cancel_reminder": "Cancelling reminder…",
    "get_calorie_summary": "Checking calorie summary…",
    "delete_meal": "Deleting meal entry…",
    "get_todays_training": "Checking today's training…",
    "get_training_metrics": "Fetching training metrics…",
    "update_training_metrics": "Updating training metrics…",
    "delete_workout": "Deleting workout…",
    "get_todays_workout": "Checking today's workout…",
    "list_custom_tables_and_templates": "Listing custom tables and queries…",
    "query_health_data": "Querying stored health records…",
    "get_health_summary": "Fetching health summary…",
    "get_all_memories": "Retrieving all memories…",
    "get_memory": "Retrieving memory…",
    "update_memory": "Updating memory…",
    "delete_memory": "Deleting memory…",
    "preload_memory": "Loading memories…",
    "send_text_to_speech": "Generating speech…",
}


def describe_tool(tool_name: str, args: dict[str, Any]) -> str:
    """Generate a human-readable present-participle progress phrase for a tool call.

    Produces strictly valid Telegram MarkdownV2 formatted strings with bold emphasis
    markers where salient arguments are present.

    Args:
        tool_name: Name of the tool being executed.
        args: Keyword arguments passed to the tool.

    Returns:
        A MarkdownV2-ready status description ending in '…'.
    """
    tool_name = meal_action_name(tool_name, args)

    if tool_name in _ARGUMENT_PHRASES:
        arg_name, with_arg, without_arg = _ARGUMENT_PHRASES[tool_name]
        value = _format_salient_arg(args.get(arg_name))
        return with_arg.format(value) if value else without_arg
    if tool_name in _PLAIN_PHRASES:
        return _PLAIN_PHRASES[tool_name]

    if tool_name == "get_training_history":
        if history := _format_salient_arg(
            args.get("exercise_name") or args.get("program_name")
        ):
            return f"Checking training history for *{history}*…"
        return "Checking training history…"

    if tool_name.startswith("gmail_"):
        action = tool_name.removeprefix("gmail_")
        if action == "search_messages":
            if query := _format_salient_arg(args.get("query")):
                return f"Searching Gmail for *{query}*…"
            return "Searching Gmail…"
        if action in ("get_thread", "get_message"):
            return "Reading email…"
        if action == "create_draft":
            return "Drafting email…"
        if action in ("list_drafts", "get_draft"):
            return "Checking drafts…"
        if "label" in action:
            return "Updating Gmail labels…"
        return f"Working with Gmail ({_humanize_symbol(action)})…"

    return f"Working on {_humanize_symbol(tool_name)}…"
