"""Tests for the tool registry."""

from pathlib import Path
from typing import Any
from unittest.mock import create_autospec, patch

import pytest
from cryptography.fernet import Fernet
from google.adk.tools.mcp_tool.mcp_toolset import McpToolset

from blacki.features.gmail.config import GmailConfig
from blacki.runtime.registry import (
    ToolConfig,
    _build_calorie_tools,
    _build_declarative_db_tools,
    _build_reminder_tools,
    _build_sandbox_tools,
    _build_skill_tools,
    _build_workout_tools,
    build_tool_config_from_env,
    build_tools,
)
from blacki.runtime.skills import McpSkillToolset

_SKILLS_DIR = Path(__file__).parent.parent / "src" / "blacki" / "skills"


def _gmail_config() -> GmailConfig:
    return GmailConfig(
        client_id="client-id",
        client_secret="client-secret",
        redirect_uri="https://example.test/integrations/gmail/callback",
        token_encryption_key=Fernet.generate_key().decode(),
    )


def _tool_names(tools: list[Any]) -> set[str]:
    return {getattr(t, "name", getattr(t, "__name__", "")) for t in tools}


def test_tool_config_defaults_and_custom_values() -> None:
    default = ToolConfig()
    assert default.exa_api_key is None and default.brave_search_api_key is None
    assert default.sqlite_path is None and default.sandbox_enabled is False
    assert default.skills_dir is None and default.legacy_workout_tools_enabled is False
    assert default.kokoro_tts_base_url is None and default.gmail_config is None
    assert default.browser_takeover_enabled is False

    custom = ToolConfig(
        exa_api_key="exa-key",
        brave_search_api_key="test-key",
        sqlite_path="/tmp/blacki.db",
        sandbox_enabled=True,
        skills_dir=Path("/tmp/skills"),
        legacy_workout_tools_enabled=True,
        kokoro_tts_base_url="http://kokoro.internal:8880",
        gmail_config=_gmail_config(),
    )
    assert custom.exa_api_key == "exa-key" and custom.brave_search_api_key == "test-key"
    assert custom.sandbox_enabled is True and custom.gmail_config is not None


@pytest.mark.parametrize(
    ("exa_key", "brave_key"), [("k", None), (None, "k"), ("k", "k")]
)
def test_build_tools_search_and_core_combinations(
    exa_key: str | None, brave_key: str | None
) -> None:
    tools = build_tools(ToolConfig(exa_api_key=exa_key, brave_search_api_key=brave_key))
    assert tools[0].name == "web_search" and len(tools) == 3


def test_build_tools_core_and_sandbox_order() -> None:
    assert len(build_tools(ToolConfig())) == 2
    assert build_tools(ToolConfig(weather_enabled=False)) == []
    assert len(build_tools(ToolConfig(sqlite_path="/tmp/blacki.db"))) > 7
    assert len(build_tools(ToolConfig(sandbox_enabled=True))) == 10

    sandbox_only = build_tools(ToolConfig(sandbox_enabled=True, weather_enabled=False))
    assert [t.__name__ for t in sandbox_only[:7]] == [
        "sandbox_run_command",
        "sandbox_write_file",
        "sandbox_read_file",
        "sandbox_list_files",
        "sandbox_send_file_to_user",
        "sandbox_execute_code",
        "sandbox_view_image",
    ]
    assert [t.__name__ for t in sandbox_only].count("sandbox_list_files") == 1

    full = build_tools(
        ToolConfig(
            exa_api_key="e",
            brave_search_api_key="b",
            sqlite_path="/tmp/blacki.db",
            sandbox_enabled=True,
            skills_dir=_SKILLS_DIR,
        )
    )
    assert len(full) > 15


@pytest.mark.parametrize(
    ("config_kwargs", "expected_root_names"),
    [
        (
            {"kokoro_tts_base_url": "http://kokoro.internal:8880"},
            {"send_text_to_speech", "list_speech_voices"},
        ),
        (
            {"r2_files_enabled": True},
            {"list_user_files", "restore_user_file", "delete_user_file"},
        ),
        (
            {"sandbox_enabled": True, "browser_takeover_enabled": True},
            {"start_browser_takeover"},
        ),
        ({"google_health_enabled": True}, {"get_health_summary", "query_health_data"}),
        ({}, {"miniapp_read", "miniapp_write"}),
    ],
)
def test_user_scoped_tools_are_private_root_only(
    config_kwargs: dict[str, Any], expected_root_names: set[str]
) -> None:
    cfg = ToolConfig(weather_enabled=False, **config_kwargs)
    root = _tool_names(build_tools(cfg, include_user_scoped_tools=True))
    worker = _tool_names(build_tools(cfg, include_user_scoped_tools=False))
    default = _tool_names(build_tools(cfg))
    assert expected_root_names <= root
    assert worker.isdisjoint(expected_root_names)
    assert default.isdisjoint(expected_root_names)


def test_gmail_and_miniapp_skills_are_root_only() -> None:
    cfg = ToolConfig(
        skills_dir=_SKILLS_DIR, weather_enabled=False, gmail_config=_gmail_config()
    )
    with patch(
        "blacki.features.gmail.tools.create_gmail_toolset", autospec=True
    ) as create:
        create.return_value = create_autospec(McpToolset, spec_set=True, instance=True)
        root = build_tools(cfg, include_user_scoped_tools=True)
        worker = build_tools(cfg, include_user_scoped_tools=False)
        default = build_tools(cfg)

    root_skills = next(t for t in root if isinstance(t, McpSkillToolset))._skills
    worker_skills = next(t for t in worker if isinstance(t, McpSkillToolset))._skills
    default_skills = next(t for t in default if isinstance(t, McpSkillToolset))._skills
    assert {"gmail", "miniapp"} <= set(root_skills)
    assert {"gmail", "miniapp"}.isdisjoint(worker_skills)
    assert "gmail" not in default_skills
    create.assert_called_once()


def test_degraded_optional_tools_fail_closed(caplog: pytest.LogCaptureFixture) -> None:
    from blacki.features.gmail import GmailCredentialError

    with patch(
        "blacki.features.user_files.tools.create_user_file_tools",
        side_effect=ValueError("invalid R2 settings"),
    ):
        tools = build_tools(
            ToolConfig(weather_enabled=False, r2_files_enabled=True),
            include_user_scoped_tools=True,
        )
    assert "list_user_files" not in _tool_names(tools)
    assert "Durable R2 file tools disabled" in caplog.text

    tts_tools = build_tools(
        ToolConfig(weather_enabled=False, kokoro_tts_base_url="file:///tmp/kokoro"),
        include_user_scoped_tools=True,
    )
    assert _tool_names(tts_tools) == {"miniapp_read", "miniapp_write"}
    assert "Kokoro TTS disabled" in caplog.text

    gmail_cfg = ToolConfig(
        skills_dir=_SKILLS_DIR, weather_enabled=False, gmail_config=_gmail_config()
    )
    with patch(
        "blacki.features.gmail.tools.create_gmail_toolset",
        side_effect=GmailCredentialError("authenticate first"),
    ):
        g_tools = build_tools(gmail_cfg, include_user_scoped_tools=True)
    assert (
        "gmail"
        not in next(t for t in g_tools if isinstance(t, McpSkillToolset))._skills
    )
    assert "Gmail API disabled" in caplog.text

    with (
        patch("blacki.runtime.skills.load_skill_from_dir", return_value=None),
        patch(
            "blacki.features.gmail.tools.create_gmail_toolset",
            return_value=create_autospec(McpToolset, spec_set=True, instance=True),
        ) as create,
    ):
        no_skill = build_tools(gmail_cfg, include_user_scoped_tools=True)
    assert not any(isinstance(t, McpSkillToolset) for t in no_skill)
    create.assert_called_once()

    with patch.dict("sys.modules", {"blacki.features.search.tools": None}):
        assert build_tools(ToolConfig(exa_api_key="k", weather_enabled=False)) == []


def test_build_tool_config_from_env() -> None:
    with patch.dict("os.environ", {}, clear=True):
        empty = build_tool_config_from_env()
    assert empty.exa_api_key is None and empty.brave_search_api_key is None
    assert empty.sqlite_path is not None and empty.sqlite_path.endswith(".adk/tools.db")
    assert empty.sandbox_enabled is False and empty.skills_dir is not None
    assert empty.skills_dir.name == "skills" and empty.gmail_config is None
    assert empty.browser_takeover_enabled is False and empty.kokoro_tts_base_url is None

    valid_key = Fernet.generate_key().decode()
    with patch.dict(
        "os.environ",
        {
            "EXA_API_KEY": "  exa-key  ",
            "BRAVE_SEARCH_API_KEY": "  brave-key  ",
            "SQLITE_PATH": "/tmp/blacki.db",
            "SANDBOX_ENABLED": "yes",
            "LEGACY_WORKOUT_TOOLS_ENABLED": "true",
            "KOKORO_TTS_BASE_URL": " http://100.77.130.71:8880 ",
            "BROWSER_TAKEOVER_PUBLIC_URL": "https://blacki.example.ts.net/browser-takeover",
            "GOOGLE_HEALTH_CLIENT_ID": "id",
            "GOOGLE_HEALTH_CLIENT_SECRET": "secret",
            "GOOGLE_HEALTH_TOKEN_ENCRYPTION_KEY": valid_key,
        },
        clear=True,
    ):
        full = build_tool_config_from_env()
    assert (full.exa_api_key, full.brave_search_api_key) == ("exa-key", "brave-key")
    assert full.sqlite_path == "/tmp/blacki.db" and full.sandbox_enabled is True
    assert full.legacy_workout_tools_enabled is True
    assert full.kokoro_tts_base_url == "http://100.77.130.71:8880"
    assert full.browser_takeover_enabled is True and full.google_health_enabled is True
    assert full.gmail_config is not None and full.gmail_config.client_id == "id"

    with patch.dict(
        "os.environ",
        {
            "EXA_API_KEY": "   ",
            "BRAVE_SEARCH_API_KEY": "",
            "SANDBOX_ENABLED": "0",
            "LEGACY_WORKOUT_TOOLS_ENABLED": "false",
            "GOOGLE_HEALTH_CLIENT_ID": "id",
            "GOOGLE_HEALTH_CLIENT_SECRET": "secret",
            "GOOGLE_HEALTH_TOKEN_ENCRYPTION_KEY": "invalid",
        },
        clear=True,
    ):
        bad = build_tool_config_from_env()
    assert bad.exa_api_key is None and bad.brave_search_api_key is None
    assert bad.sandbox_enabled is False and bad.legacy_workout_tools_enabled is False
    assert bad.gmail_config is None


def test_individual_tool_builders() -> None:
    assert len(_build_reminder_tools()) == 3
    assert {t.name for t in _build_calorie_tools()} == {"meals", "describe_action"}
    w_default = _build_workout_tools()
    assert len(w_default) == 8 and "log_training" in _tool_names(w_default)
    assert "log_workout" not in _tool_names(w_default)
    w_legacy = _build_workout_tools(include_legacy=True)
    assert len(w_legacy) == 12 and "log_workout" in _tool_names(w_legacy)
    s_tools = _build_sandbox_tools()
    assert len(s_tools) == 8 and "sandbox_view_image" in _tool_names(s_tools)
    assert _build_skill_tools(Path("/nonexistent/skills")) == []
    skill_tools = _build_skill_tools(_SKILLS_DIR)
    assert len(skill_tools) == 1 and "gemini_cli" not in skill_tools[0]._skills
    db_tools = _build_declarative_db_tools()
    assert _tool_names(db_tools) == {
        "create_custom_table",
        "delete_custom_table",
        "create_query_template",
        "execute_query_template",
        "list_custom_tables_and_templates",
    }
