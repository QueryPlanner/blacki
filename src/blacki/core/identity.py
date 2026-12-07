"""Shared Telegram-to-user identity normalization helpers."""

from __future__ import annotations

import re

_TELEGRAM_HEALTH_USER_PATTERN = re.compile(
    r"^telegram-chat-(?P<chat_id>-?\d+)(?:-thread-\d+)?$"
)
_TELEGRAM_HEALTH_CHAT_PATTERN = re.compile(r"^telegram-chat-(?P<chat_id>-?\d+)$")


def health_user_id_for_telegram_user(user_id: str) -> str | None:
    """Collapse a Telegram topic identity to its private-chat health identity."""
    match = _TELEGRAM_HEALTH_USER_PATTERN.fullmatch(user_id)
    if match is None:
        return None
    return f"telegram-chat-{match.group('chat_id')}"


def telegram_chat_id_for_health_user(user_id: str) -> int | None:
    """Extract a chat ID only from a topic-independent health identity."""
    match = _TELEGRAM_HEALTH_CHAT_PATTERN.fullmatch(user_id)
    return int(match.group("chat_id")) if match else None


def is_private_health_user_id(health_user_id: str) -> bool:
    """Return True only for a positive (private-chat) Telegram health identity."""
    chat_id = telegram_chat_id_for_health_user(health_user_id)
    return chat_id is not None and chat_id > 0
