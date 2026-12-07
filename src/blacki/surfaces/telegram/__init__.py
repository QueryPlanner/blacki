"""Telegram bot configuration module."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class TelegramConfig(BaseModel):
    """Configuration for Telegram bot integration."""

    telegram_enabled: bool = Field(default=False, alias="TELEGRAM_ENABLED")
    telegram_bot_token: str | None = Field(default=None, alias="TELEGRAM_BOT_TOKEN")
    telegram_access_code: str | None = Field(default=None, alias="TELEGRAM_ACCESS_CODE")

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    def is_configured(self) -> bool:
        """Return whether the Telegram bot is enabled and has a bot token."""
        return self.telegram_enabled and self.telegram_bot_token is not None

    @property
    def access_control_enabled(self) -> bool:
        """Return whether new-user access control is configured."""
        return bool(self.telegram_access_code)
