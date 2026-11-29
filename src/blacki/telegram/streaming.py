"""Helpers for Telegram message chunking and edit responses."""

from .api import TelegramApiError
from .formatting import get_open_markdown_entities

TELEGRAM_MESSAGE_LIMIT = 4096
MESSAGE_NOT_MODIFIED_ERROR = "message is not modified"


def is_message_not_modified_error(error: TelegramApiError) -> bool:
    """Return True if the error indicates the Telegram message was not modified."""
    if error.error_code != 400:
        return False

    error_message = str(error).lower()
    return MESSAGE_NOT_MODIFIED_ERROR in error_message


_get_open_entities = get_open_markdown_entities


def split_long_message(text: str, limit: int = TELEGRAM_MESSAGE_LIMIT) -> list[str]:
    """Split a long message into Telegram-safe chunks.

    Args:
        text: The text to split.
        limit: Maximum characters per chunk (default: 4096).

    Returns:
        List of text chunks, each within the character limit.
    """
    if len(text) <= limit:
        return [text] if text else []

    chunks: list[str] = []
    remaining = text.strip()

    while remaining:
        if len(remaining) <= limit:
            chunks.append(remaining)
            break

        split_index = _find_chunk_boundary(remaining, limit)
        chunk = remaining[:split_index].rstrip()
        entities = _get_open_entities(chunk)
        closing_tags = "".join(reversed(entities))

        while len(chunk) + len(closing_tags) > limit:
            if len(closing_tags) >= limit:
                split_index = limit
                chunk = remaining[:split_index].rstrip()
                entities = []
                closing_tags = ""
                break

            max_allowed = limit - len(closing_tags)
            new_split_index = _find_chunk_boundary(remaining, max_allowed)

            if new_split_index >= split_index or new_split_index == max_allowed:
                split_index = max_allowed
            else:
                split_index = new_split_index

            chunk = remaining[:split_index].rstrip()
            entities = _get_open_entities(chunk)
            closing_tags = "".join(reversed(entities))

        chunk_with_closing = chunk + closing_tags
        chunks.append(chunk_with_closing)

        opening_tags = "".join(entities)
        remaining = opening_tags + remaining[split_index:].lstrip()

    return chunks


def _find_chunk_boundary(text: str, limit: int) -> int:
    for separator in ("\n\n", "\n", " "):
        split_index = text.rfind(separator, 0, limit + 1)
        if split_index > 0:
            return _avoid_escape_pair_split(text, split_index)

    return _avoid_escape_pair_split(text, limit)


def _avoid_escape_pair_split(text: str, split_index: int) -> int:
    """Keep a Markdown escape backslash with the character that follows it."""
    backslashes = 0
    position = split_index - 1
    while position >= 0 and text[position] == "\\":
        backslashes += 1
        position -= 1

    if backslashes % 2 == 1 and split_index > 1:
        return split_index - 1
    return split_index
