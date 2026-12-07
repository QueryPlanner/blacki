"""MarkdownV2 formatting utilities for Telegram messages."""

import re
import unicodedata

MARKDOWN_SPECIAL_CHARS = frozenset("_*[]()~`>#+-=|{}.!\\")

HEADING_PATTERN = re.compile(r"^(#{1,6})\s+(.+)$", re.MULTILINE)
BULLET_PATTERN = re.compile(r"^(\s*)[*\-+]\s+", re.MULTILINE)
TABLE_SEPARATOR_CELL_PATTERN = re.compile(r"^:?-+:?$")


def format_for_telegram(text: str) -> str:
    """Format text for Telegram MarkdownV2, converting markdown to native format."""
    original_text = text
    text = _convert_markdown_tables(text)
    text = _convert_headings_to_bold(text)
    text = _convert_bullets(text)
    text = _convert_bold(text)
    text = _escape_remaining(text)
    if get_open_markdown_entities(text):
        return escape_markdown_plain(original_text)
    return text


def escape_markdown_plain(text: str) -> str:
    """Escape every MarkdownV2 control character without preserving entities."""
    return "".join(
        f"\\{char}" if char in MARKDOWN_SPECIAL_CHARS else char for char in text
    )


def _preceding_backslashes(text: str, index: int) -> int:
    count = 0
    pos = index - 1
    while pos >= 0 and text[pos] == "\\":
        count += 1
        pos -= 1
    return count


def get_open_markdown_entities(text: str) -> list[str]:
    """Return unclosed MarkdownV2 entities while respecting escaped markers."""
    open_entities: list[str] = []

    def toggle(marker: str) -> None:
        if open_entities and open_entities[-1] == marker:
            open_entities.pop()
        else:
            open_entities.append(marker)

    i = 0
    while i < len(text):
        if text[i] == "\\":
            i += 2
            continue
        if text[i : i + 3] == "```":
            if "`" not in open_entities:
                toggle("```")
            i += 3
            continue
        if text[i] == "`":
            if "```" not in open_entities:
                toggle("`")
            i += 1
            continue
        if "```" in open_entities or "`" in open_entities:
            i += 1
            continue
        if text[i : i + 2] in ("__", "||"):
            toggle(text[i : i + 2])
            i += 2
            continue
        if text[i] in ("*", "_", "~"):
            toggle(text[i])
        i += 1

    return open_entities


def _convert_headings_to_bold(text: str) -> str:
    return HEADING_PATTERN.sub(lambda match: f"**{match.group(2)}**", text)


def _convert_bullets(text: str) -> str:
    return BULLET_PATTERN.sub(lambda match: f"{match.group(1)}• ", text)


def _convert_markdown_tables(text: str) -> str:
    """Convert GitHub-style Markdown tables to Telegram code blocks."""
    if "|" not in text:
        return text

    lines = text.splitlines()
    newline = "\r\n" if "\r\n" in text else "\n"
    has_trailing_newline = text.endswith(("\n", "\r"))
    converted: list[str] = []
    in_code_block = False
    index = 0

    while index < len(lines):
        line = lines[index]
        if line.lstrip().startswith("```"):
            converted.append(line)
            in_code_block = not in_code_block
            index += 1
            continue

        if not in_code_block and index + 1 < len(lines):
            header = _split_table_row(line)
            separator = _split_table_row(lines[index + 1])
            if (
                header
                and separator
                and len(header) == len(separator)
                and all(
                    TABLE_SEPARATOR_CELL_PATTERN.fullmatch(cell.strip())
                    for cell in separator
                )
            ):
                rows = [header]
                index += 2
                while index < len(lines):
                    row = _split_table_row(lines[index])
                    if row is None:
                        break
                    rows.append(row)
                    index += 1
                converted.extend(["```", *_render_table(rows), "```"])
                continue

        converted.append(line)
        index += 1

    result = newline.join(converted)
    return result + newline if has_trailing_newline else result


def _split_table_row(line: str) -> list[str] | None:
    """Split a Markdown table row without treating escaped/code pipes as delimiters."""
    cells: list[str] = []
    current: list[str] = []
    code_delimiter_length: int | None = None
    has_pipe = False
    index = 0

    while index < len(line):
        character = line[index]
        if character == "`":
            run_start = index
            while index < len(line) and line[index] == "`":
                index += 1
            run_length = index - run_start
            current.extend("`" * run_length)
            if code_delimiter_length is None:
                code_delimiter_length = run_length
            elif run_length == code_delimiter_length:
                code_delimiter_length = None
            continue

        if (
            character == "|"
            and code_delimiter_length is None
            and _preceding_backslashes(line, index) % 2 == 0
        ):
            cells.append("".join(current).strip())
            current = []
            has_pipe = True
            index += 1
            continue

        current.append(character)
        index += 1

    if not has_pipe:
        return None

    cells.append("".join(current).strip())
    if line.lstrip().startswith("|") and cells:
        cells.pop(0)
    if _has_unescaped_trailing_pipe(line) and cells:
        cells.pop()
    return cells or None


def _has_unescaped_trailing_pipe(line: str) -> bool:
    stripped = line.rstrip()
    return (
        stripped.endswith("|")
        and _preceding_backslashes(stripped, len(stripped) - 1) % 2 == 0
    )


def _render_table(rows: list[list[str]]) -> list[str]:
    """Render table rows as padded text suitable for a Telegram code block."""
    column_count = max(len(row) for row in rows)
    normalized_rows = [
        [cell.replace(r"\|", "|") for cell in row] + [""] * (column_count - len(row))
        for row in rows
    ]
    widths = [
        max(1, max(_display_width(row[col]) for row in normalized_rows))
        for col in range(column_count)
    ]

    def render_row(row: list[str]) -> str:
        return " | ".join(
            cell + " " * max(0, width - _display_width(cell))
            for cell, width in zip(row, widths, strict=True)
        ).rstrip()

    return [
        render_row(normalized_rows[0]),
        "-+-".join("-" * width for width in widths),
        *(render_row(row) for row in normalized_rows[1:]),
    ]


def _display_width(text: str) -> int:
    """Return the approximate monospace display width of Unicode text."""
    return sum(
        2 if unicodedata.east_asian_width(ch) in {"W", "F"} else 1
        for ch in text
        if not (
            unicodedata.combining(ch) or unicodedata.category(ch) in {"Cf", "Mn", "Me"}
        )
    )


def _find_closing_bold(text: str, start: int) -> int | None:
    j = start
    in_code_block = False
    in_inline_code = False
    while j + 1 < len(text):
        if text[j : j + 3] == "```":
            in_code_block = not in_code_block
            j += 3
        elif text[j] == "`" and not in_code_block:
            in_inline_code = not in_inline_code
            j += 1
        elif not in_code_block and not in_inline_code and text[j : j + 2] == "**":
            return j
        else:
            j += 1
    return None


def _convert_bold(text: str) -> str:
    """Convert **bold** to *bold* for Telegram; unclosed ** becomes \\*\\*."""
    result: list[str] = []
    i = 0
    in_code_block = False
    in_inline_code = False

    while i < len(text):
        if text[i : i + 3] == "```":
            in_code_block = not in_code_block
            result.append("```")
            i += 3
        elif text[i] == "`" and not in_code_block:
            in_inline_code = not in_inline_code
            result.append("`")
            i += 1
        elif not in_code_block and not in_inline_code and text[i : i + 2] == "**":
            close = _find_closing_bold(text, i + 2)
            if close is not None:
                result.append(f"*{text[i + 2 : close]}*")
                i = close + 2
            else:
                result.append("\\*\\*")
                i += 2
        else:
            result.append(text[i])
            i += 1

    return "".join(result)


def _escape_remaining(text: str) -> str:
    """Escape remaining special characters, preserving code blocks and escapes."""
    result: list[str] = []
    i = 0
    in_code_block = False
    in_inline_code = False

    while i < len(text):
        if text[i : i + 3] == "```":
            in_code_block = not in_code_block
            result.append("```")
            i += 3
            continue
        if text[i] == "`" and not in_code_block:
            in_inline_code = not in_inline_code
            result.append("`")
            i += 1
            continue
        if text[i] == "*" and not in_code_block and not in_inline_code:
            result.append("*")
            i += 1
            continue
        if ((in_code_block or in_inline_code) and text[i] == "\\") or (
            in_code_block and text[i] == "`"
        ):
            result.append("\\")
        if (
            not in_code_block
            and not in_inline_code
            and text[i] in MARKDOWN_SPECIAL_CHARS
        ):
            if text[i : i + 2] == "\\*":
                result.append("\\*")
                i += 2
                continue
            result.append("\\")
        result.append(text[i])
        i += 1

    return "".join(result)
