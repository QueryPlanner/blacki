"""Helpers for Telegram message chunking and edit responses."""

from .api import TelegramApiError
from .formatting import _preceding_backslashes, get_open_markdown_entities

TELEGRAM_MESSAGE_LIMIT = 4096
MESSAGE_NOT_MODIFIED_ERROR = "message is not modified"
_get_open_entities = get_open_markdown_entities


def is_message_not_modified_error(error: TelegramApiError) -> bool:
    """Return True if the error indicates the Telegram message was not modified."""
    return error.error_code == 400 and MESSAGE_NOT_MODIFIED_ERROR in str(error).lower()


def split_long_message(text: str, limit: int = TELEGRAM_MESSAGE_LIMIT) -> list[str]:
    """Split a long message into Telegram-safe chunks."""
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
                entities, closing_tags = [], ""
                break

            max_allowed = limit - len(closing_tags)
            new_split = _find_chunk_boundary(remaining, max_allowed)
            split_index = (
                max_allowed
                if new_split >= split_index or new_split == max_allowed
                else new_split
            )
            chunk = remaining[:split_index].rstrip()
            entities = _get_open_entities(chunk)
            closing_tags = "".join(reversed(entities))

        chunks.append(chunk + closing_tags)
        remaining = "".join(entities) + remaining[split_index:].lstrip()

    return chunks


def _find_chunk_boundary(text: str, limit: int) -> int:
    for separator in ("\n\n", "\n", " "):
        split_index = text.rfind(separator, 0, limit + 1)
        if split_index > 0:
            return _avoid_escape_pair_split(text, split_index)
    return _avoid_escape_pair_split(text, limit)


def _avoid_escape_pair_split(text: str, split_index: int) -> int:
    """Keep a Markdown escape backslash with the character that follows it."""
    if _preceding_backslashes(text, split_index) % 2 == 1 and split_index > 1:
        return split_index - 1
    return split_index
