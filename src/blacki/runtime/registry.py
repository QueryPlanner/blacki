"""Tool registry for building agent tools from explicit configuration."""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from blacki.core.paths import application_data_directory, skills_directory

if TYPE_CHECKING:
    from blacki.features.gmail.config import GmailConfig

logger = logging.getLogger(__name__)


@dataclass
class ToolConfig:
    """Configuration for building agent tools."""

    exa_api_key: str | None = None
    brave_search_api_key: str | None = None
    sqlite_path: str | None = None
    sandbox_enabled: bool = False
    skills_dir: Path | None = None
    weather_enabled: bool = True
    legacy_workout_tools_enabled: bool = False
    kokoro_tts_base_url: str | None = None
    google_health_enabled: bool = False
    gmail_config: GmailConfig | None = field(default=None, repr=False)
    r2_files_enabled: bool = False
    browser_takeover_enabled: bool = False


def _load_optional(
    loader: Callable[[], list[Any]],
    failure_msg: str,
    *,
    caught: tuple[type[Exception], ...] = (ImportError,),
) -> list[Any]:
    try:
        return loader()
    except caught as exc:
        logger.warning(failure_msg, exc)
        return []


def build_tools(
    config: ToolConfig, *, include_user_scoped_tools: bool = False
) -> list[Any]:
    """Build tools based on explicit configuration."""
    tools: list[Any] = []

    if config.exa_api_key or config.brave_search_api_key:
        tools.extend(_build_search_tools(config))

    if config.sqlite_path:
        tools.extend(_build_reminder_tools())
        tools.extend(_build_calorie_tools())
        tools.extend(_build_workout_tools(config.legacy_workout_tools_enabled))
        tools.extend(_build_declarative_db_tools())
        logger.info("Database-backed tools enabled")

    if config.sandbox_enabled:
        tools.extend(_build_sandbox_tools())
        logger.info("Sandbox tools enabled")

    if config.skills_dir:
        tools.extend(
            _build_skill_tools(
                config.skills_dir,
                config=config,
                include_user_scoped_tools=include_user_scoped_tools,
            )
        )

    if config.weather_enabled:
        tools.extend(_build_weather_tools())
        logger.info("Weather tools enabled")

    if include_user_scoped_tools:
        if config.kokoro_tts_base_url:
            tools.extend(_build_tts_tools(base_url=config.kokoro_tts_base_url))
        if config.google_health_enabled:
            tools.extend(_build_health_tools())
        if config.r2_files_enabled:
            tools.extend(_build_user_file_tools())
        if config.sandbox_enabled and config.browser_takeover_enabled:
            tools.extend(_build_browser_takeover_tools())
        tools.extend(_build_miniapp_tools())

    return tools


def _build_miniapp_tools() -> list[Any]:
    def _load() -> list[Any]:
        from blacki.surfaces.miniapp.tools import miniapp_read, miniapp_write

        logger.info("Mini App tools enabled for the Telegram root agent")
        return [miniapp_read, miniapp_write]

    return _load_optional(_load, "Mini App tools disabled: %s")


def _build_search_tools(config: ToolConfig) -> list[Any]:
    def _load() -> list[Any]:
        from blacki.features.search.tools import create_web_search_tool

        return [
            create_web_search_tool(
                exa_enabled=bool(config.exa_api_key),
                brave_enabled=bool(config.brave_search_api_key),
            )
        ]

    return _load_optional(_load, "Failed to load web search tool: %s")


def _build_reminder_tools() -> list[Any]:
    def _load() -> list[Any]:
        from blacki.features.reminders.tools import (
            cancel_reminder,
            list_reminders,
            schedule_reminder,
        )

        return [schedule_reminder, list_reminders, cancel_reminder]

    return _load_optional(_load, "Failed to load Reminder tools: %s")


def _build_calorie_tools() -> list[Any]:
    def _load() -> list[Any]:
        from blacki.features.meals.tools import create_meal_tools

        return create_meal_tools()

    return _load_optional(_load, "Failed to load Calorie tools: %s")


def _build_workout_tools(include_legacy: bool = False) -> list[Any]:
    def _load() -> list[Any]:
        from blacki.features.workouts.tools import (
            advance_training_cycle,
            delete_workout,
            get_last_workout,
            get_todays_training,
            get_todays_workout,
            get_training_history,
            get_training_metrics,
            log_training,
            log_workout,
            set_training_program,
            set_workout_split,
            update_training_metrics,
        )

        tools = [
            set_training_program,
            get_todays_training,
            log_training,
            advance_training_cycle,
            get_training_history,
            get_training_metrics,
            update_training_metrics,
            delete_workout,
        ]
        if include_legacy:
            tools += [
                log_workout,
                get_last_workout,
                set_workout_split,
                get_todays_workout,
            ]
        return tools

    return _load_optional(_load, "Failed to load Workout tools: %s")


def _build_sandbox_tools() -> list[Any]:
    def _load() -> list[Any]:
        from blacki.features.sandbox.agent_browser import agent_browser
        from blacki.features.sandbox.code_tools import sandbox_execute_code
        from blacki.features.sandbox.image_tools import sandbox_view_image
        from blacki.features.sandbox.tools import (
            sandbox_list_files,
            sandbox_read_file,
            sandbox_run_command,
            sandbox_send_file_to_user,
            sandbox_write_file,
        )

        return [
            sandbox_run_command,
            sandbox_write_file,
            sandbox_read_file,
            sandbox_list_files,
            sandbox_send_file_to_user,
            sandbox_execute_code,
            sandbox_view_image,
            agent_browser,
        ]

    return _load_optional(_load, "Failed to load Sandbox tools: %s")


def _build_skill_tools(
    skills_dir: Path,
    *,
    config: ToolConfig | None = None,
    include_user_scoped_tools: bool = False,
) -> list[Any]:
    """Build skill tools from a directory."""
    resolved_config = config or ToolConfig()

    def _load() -> list[Any]:
        from google.adk.skills.models import Skill
        from google.adk.tools.base_toolset import BaseToolset

        from blacki.runtime.skills import McpSkillToolset, load_skill_from_dir

        loaded: list[tuple[Skill, BaseToolset | None]] = []
        for skill_name in ("explore_repo",):
            if skill := load_skill_from_dir(skills_dir / skill_name):
                logger.info("%s skill enabled", skill_name)
                loaded.append((skill, None))

        if include_user_scoped_tools and resolved_config.gmail_config is not None:
            from blacki.features.gmail import (
                GmailConfigurationError,
                GmailCredentialError,
            )
            from blacki.features.gmail.tools import create_gmail_toolset

            try:
                gmail_toolset = create_gmail_toolset(
                    config=resolved_config.gmail_config
                )
                if gmail_skill := load_skill_from_dir(skills_dir / "gmail"):
                    logger.info("Gmail API skill enabled for the root agent")
                    loaded.append((gmail_skill, gmail_toolset))
            except (GmailCredentialError, GmailConfigurationError) as exc:
                logger.warning("Gmail API disabled: %s", exc)

        if include_user_scoped_tools and (
            miniapp_skill := load_skill_from_dir(skills_dir / "miniapp")
        ):
            logger.info("Mini App skill enabled for the root agent")
            loaded.append((miniapp_skill, None))

        return [McpSkillToolset(skills=loaded)] if loaded else []

    return _load_optional(_load, "Failed to load skills toolset: %s")


def _build_weather_tools() -> list[Any]:
    def _load() -> list[Any]:
        from blacki.features.weather.tools import (
            get_current_weather,
            get_weather_forecast,
        )

        return [get_current_weather, get_weather_forecast]

    return _load_optional(_load, "Failed to load Weather tools: %s")


def _build_tts_tools(*, base_url: str) -> list[Any]:
    def _load() -> list[Any]:
        from blacki.features.speech.tools import (
            KokoroTtsConfig,
            create_list_speech_voices_tool,
            create_send_text_to_speech_tool,
        )

        config = KokoroTtsConfig(base_url=base_url)
        logger.info("Kokoro TTS tools enabled for the Telegram root agent")
        return [
            create_send_text_to_speech_tool(config),
            create_list_speech_voices_tool(config),
        ]

    return _load_optional(
        _load, "Kokoro TTS disabled: %s", caught=(ImportError, ValueError)
    )


def _build_user_file_tools() -> list[Any]:
    def _load() -> list[Any]:
        from blacki.features.user_files.tools import create_user_file_tools

        logger.info("Durable R2 file tools enabled for the Telegram root agent")
        return create_user_file_tools()

    return _load_optional(
        _load, "Durable R2 file tools disabled: %s", caught=(ImportError, ValueError)
    )


def _build_browser_takeover_tools() -> list[Any]:
    def _load() -> list[Any]:
        from blacki.features.browser_takeover.tools import start_browser_takeover

        logger.info("Private browser takeover tool enabled for the Telegram root agent")
        return [start_browser_takeover]

    return _load_optional(_load, "Private browser takeover tool disabled: %s")


def _build_health_tools() -> list[Any]:
    def _load() -> list[Any]:
        from blacki.features.health.tools import get_health_summary, query_health_data

        logger.info("Google Health summary tool enabled for the Telegram root agent")
        return [get_health_summary, query_health_data]

    return _load_optional(_load, "Google Health tool disabled: %s")


def _build_declarative_db_tools() -> list[Any]:
    def _load() -> list[Any]:
        from blacki.features.declarative_db.tools import (
            create_custom_table,
            create_query_template,
            delete_custom_table,
            execute_query_template,
            list_custom_tables_and_templates,
        )

        return [
            create_custom_table,
            delete_custom_table,
            create_query_template,
            execute_query_template,
            list_custom_tables_and_templates,
        ]

    return _load_optional(_load, "Failed to load Declarative DB tools: %s")


def build_tool_config_from_env() -> ToolConfig:
    """Build tool configuration from environment variables."""
    default_sqlite_path = str(application_data_directory() / "tools.db")
    sqlite_path = os.getenv("SQLITE_PATH", "").strip() or default_sqlite_path
    from blacki.features.gmail.config import GmailConfig
    from blacki.features.gmail.errors import GmailConfigurationError

    gmail_config = None
    try:
        gmail_config = GmailConfig.from_environment()
    except GmailConfigurationError as exc:
        logger.warning("Gmail API disabled: %s", exc)
    from blacki.features.browser_takeover import BrowserTakeoverConfig

    def text(name: str) -> str | None:
        return os.getenv(name, "").strip() or None

    def flag(name: str) -> bool:
        return os.getenv(name, "false").strip().lower() in ("true", "1", "yes")

    return ToolConfig(
        exa_api_key=text("EXA_API_KEY"),
        brave_search_api_key=text("BRAVE_SEARCH_API_KEY"),
        sqlite_path=sqlite_path,
        sandbox_enabled=flag("SANDBOX_ENABLED"),
        skills_dir=skills_directory(),
        legacy_workout_tools_enabled=flag("LEGACY_WORKOUT_TOOLS_ENABLED"),
        kokoro_tts_base_url=text("KOKORO_TTS_BASE_URL"),
        google_health_enabled=_google_health_configured(),
        gmail_config=gmail_config,
        r2_files_enabled=flag("R2_FILES_ENABLED"),
        browser_takeover_enabled=BrowserTakeoverConfig.from_environment() is not None,
    )


def _google_health_configured() -> bool:
    """Return whether the optional Google Health configuration is complete."""
    from blacki.features.health.config import google_health_configured_from_environment

    return google_health_configured_from_environment()
