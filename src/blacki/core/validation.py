"""Startup validation for configuration."""

import os
import re

from .exceptions import (
    InvalidTokenFormatError,
    MissingAPIKeyError,
    TelegramAuthError,
)
from .openai_identity import openai_configured


def validate_telegram_token(token: str | None) -> None:
    """Validate Telegram bot token format."""
    if not token:
        raise TelegramAuthError("TELEGRAM_BOT_TOKEN is not set")
    if not re.match(r"^\d+:[A-Za-z0-9_-]+$", token):
        raise InvalidTokenFormatError(
            "TELEGRAM_BOT_TOKEN", "123456:ABC-DEF1234ghIkl-zyx57W2v1u123ew11"
        )


def validate_api_keys() -> None:
    """Validate that at least one model credential is configured."""
    if not openai_configured() and not os.getenv("GOOGLE_API_KEY"):
        raise MissingAPIKeyError()


def validate_configuration(
    telegram_enabled: bool, telegram_token: str | None
) -> list[str]:
    """Validate startup configuration and return non-critical warnings."""
    validate_api_keys()
    if telegram_enabled:
        validate_telegram_token(telegram_token)
    if not os.getenv("ROOT_AGENT_MODEL"):
        return [
            "⚠️  ROOT_AGENT_MODEL is not set. Using default model.\n"
            "   Set ROOT_AGENT_MODEL in .env for explicit model selection.\n"
            "   Example: ROOT_AGENT_MODEL=gpt-6.1-terra"
        ]
    return []
