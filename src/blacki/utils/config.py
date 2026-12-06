"""Environment configuration models for application settings."""

import json
import os
import sys
from typing import Literal, TypeVar

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, ValidationError

T = TypeVar("T", bound=BaseModel)


def initialize_environment(
    model_class: type[T],
    override_dotenv: bool = True,
    print_config: bool = True,
) -> T:
    """Load, validate, and optionally print environment configuration."""
    load_dotenv(override=override_dotenv)
    try:
        env = model_class.model_validate(os.environ)
    except ValidationError as e:
        print("\n❌ Environment validation failed:\n")
        print(e)
        sys.exit(1)
    if print_config and hasattr(env, "print_config"):
        env.print_config()
    return env


class ServerEnv(BaseModel):
    """Environment configuration for local server development and deployment."""

    agent_name: str = Field(..., alias="AGENT_NAME")
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = Field(
        default="INFO", alias="LOG_LEVEL"
    )
    serve_web_interface: bool = Field(default=False, alias="SERVE_WEB_INTERFACE")
    agent_dir: str = Field(default="src", alias="AGENT_DIR")
    reload_agents: bool = Field(default=False, alias="RELOAD_AGENTS")
    agent_engine: str | None = Field(default=None, alias="AGENT_ENGINE")
    sqlite_path: str | None = Field(default=None, alias="SQLITE_PATH")
    openai_api_key: str | None = Field(default=None, alias="OPENAI_API_KEY")
    allow_origins: str = Field(
        default='["http://127.0.0.1", "http://127.0.0.1:8080"]', alias="ALLOW_ORIGINS"
    )
    host: str = Field(default="127.0.0.1", alias="HOST")
    port: int = Field(default=8080, alias="PORT")
    telegram_enabled: bool = Field(default=False, alias="TELEGRAM_ENABLED")
    telegram_bot_token: str | None = Field(default=None, alias="TELEGRAM_BOT_TOKEN")
    telegram_access_code: str | None = Field(default=None, alias="TELEGRAM_ACCESS_CODE")

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    def print_config(self) -> None:
        """Print server configuration for user verification."""
        rows = [
            ("AGENT_NAME:           ", self.agent_name),
            ("AGENT_DIR:            ", self.agent_dir),
            ("LOG_LEVEL:            ", self.log_level),
            ("SERVE_WEB_INTERFACE:  ", self.serve_web_interface),
            ("RELOAD_AGENTS:        ", self.reload_agents),
            ("AGENT_ENGINE:         ", self.agent_engine),
            ("SQLITE_PATH:         ", self.sqlite_path),
            (
                "OPENAI_API_KEY:       ",
                "********" if self.openai_api_key else "[not set]",
            ),
            ("HOST:                 ", self.host),
            ("PORT:                 ", self.port),
            ("ALLOW_ORIGINS:        ", self.allow_origins),
            ("TELEGRAM_ENABLED:     ", self.telegram_enabled),
            (
                "TELEGRAM_BOT_TOKEN:   ",
                "********" if self.telegram_bot_token else "[not set]",
            ),
            (
                "TELEGRAM_ACCESS_CODE: ",
                "********" if self.telegram_access_code else "[not set]",
            ),
        ]
        print("\n\n✅ Environment variables loaded for server:\n")
        for label, value in rows:
            print(f"{label} {value}")
        print()

    @property
    def agent_engine_uri(self) -> str | None:
        """Agent Engine URI with protocol prefix."""
        return f"agentengine://{self.agent_engine}" if self.agent_engine else None

    @property
    def session_uri(self) -> str | None:
        """Session service URI (Agent Engine or in-memory)."""
        return self.agent_engine_uri

    @property
    def allow_origins_list(self) -> list[str]:
        """Parse allow_origins JSON string to list."""
        try:
            origins = json.loads(self.allow_origins)
            if not isinstance(origins, list) or not all(
                isinstance(o, str) for o in origins
            ):
                raise ValueError("ALLOW_ORIGINS must be a JSON array of strings")
            return origins
        except json.JSONDecodeError as e:
            raise ValueError(f"Failed to parse ALLOW_ORIGINS as JSON: {e}") from e

    @property
    def is_telegram_configured(self) -> bool:
        """True if Telegram is enabled and has a bot token."""
        return self.telegram_enabled and self.telegram_bot_token is not None
