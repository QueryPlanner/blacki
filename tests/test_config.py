# mypy: disable-error-code="no-untyped-def"
"""Comprehensive unit tests for config module."""

from typing import Any
from unittest.mock import MagicMock

import pytest
from pydantic import ValidationError

from blacki.utils.config import ServerEnv, initialize_environment


class TestServerEnv:
    def test_valid_defaults_and_ignores_extra_fields(
        self, valid_server_env: dict[str, str]
    ) -> None:
        env = ServerEnv.model_validate(
            {**valid_server_env, "EXTRA_VAR": "extra", "PATH": "/usr/bin"}
        )
        assert env.agent_name == "test-agent"
        assert env.log_level == "INFO"
        assert env.serve_web_interface is False
        assert env.reload_agents is False
        assert env.agent_engine is None
        assert env.sqlite_path is None
        assert env.openai_api_key is None
        assert env.allow_origins == '["http://127.0.0.1", "http://127.0.0.1:8080"]'
        assert env.host == "127.0.0.1"
        assert env.port == 8080
        assert not hasattr(env, "EXTRA_VAR")
        assert not hasattr(env, "PATH")

    def test_missing_required_field_raises_validation_error(self) -> None:
        with pytest.raises(ValidationError) as exc_info:
            ServerEnv.model_validate({})
        assert any(e["loc"] == ("AGENT_NAME",) for e in exc_info.value.errors())

    @pytest.mark.parametrize(
        ("overrides", "expected"),
        [
            (
                {"TELEGRAM_ENABLED": "true", "TELEGRAM_BOT_TOKEN": "test-token-123"},
                True,
            ),
            ({"TELEGRAM_ENABLED": "true"}, False),
            (
                {"TELEGRAM_ENABLED": "false", "TELEGRAM_BOT_TOKEN": "test-token-123"},
                False,
            ),
        ],
    )
    def test_is_telegram_configured(
        self,
        valid_server_env: dict[str, str],
        overrides: dict[str, str],
        expected: bool,
    ) -> None:
        env = ServerEnv.model_validate({**valid_server_env, **overrides})
        assert env.is_telegram_configured is expected

    def test_optional_fields_with_values(
        self, valid_server_env: dict[str, str]
    ) -> None:
        env = ServerEnv.model_validate(
            {
                **valid_server_env,
                "AGENT_NAME": "custom-agent",
                "LOG_LEVEL": "DEBUG",
                "SERVE_WEB_INTERFACE": "true",
                "RELOAD_AGENTS": "true",
                "AGENT_ENGINE": "test-engine-id",
                "SQLITE_PATH": "/tmp/blacki.db",
                "OPENAI_API_KEY": "sk-test",
                "ALLOW_ORIGINS": '["http://localhost:3000"]',
                "HOST": "0.0.0.0",  # noqa: S104
                "PORT": "9000",
            }
        )
        assert (
            env.agent_name,
            env.log_level,
            env.serve_web_interface,
            env.reload_agents,
        ) == ("custom-agent", "DEBUG", True, True)
        assert (env.agent_engine, env.sqlite_path, env.openai_api_key) == (
            "test-engine-id",
            "/tmp/blacki.db",
            "sk-test",
        )
        assert (env.allow_origins, env.host, env.port) == (
            '["http://localhost:3000"]',
            "0.0.0.0",  # noqa: S104
            9000,
        )

    @pytest.mark.parametrize(
        ("overrides", "expected_engine_uri", "expected_session_uri"),
        [
            ({}, None, None),
            ({"AGENT_ENGINE": "id1"}, "agentengine://id1", "agentengine://id1"),
            ({"SQLITE_PATH": "/tmp/b.db"}, None, None),
            (
                {"SQLITE_PATH": "/tmp/b.db", "AGENT_ENGINE": "id1"},
                "agentengine://id1",
                "agentengine://id1",
            ),
        ],
    )
    def test_uri_properties(
        self,
        valid_server_env: dict[str, str],
        overrides: dict[str, str],
        expected_engine_uri: str | None,
        expected_session_uri: str | None,
    ) -> None:
        env = ServerEnv.model_validate({**valid_server_env, **overrides})
        assert env.agent_engine_uri == expected_engine_uri
        assert env.session_uri == expected_session_uri

    def test_allow_origins_list_valid_and_invalid(
        self, valid_server_env: dict[str, str]
    ) -> None:
        env = ServerEnv.model_validate(
            {
                **valid_server_env,
                "ALLOW_ORIGINS": '["http://localhost:3000", "http://localhost:8080"]',
            }
        )
        assert env.allow_origins_list == [
            "http://localhost:3000",
            "http://localhost:8080",
        ]

        for raw, match in [
            ("not valid json", "Failed to parse ALLOW_ORIGINS"),
            ('{"key": "value"}', "must be a JSON array of strings"),
            ("[123, 456]", "must be a JSON array of strings"),
        ]:
            bad = ServerEnv.model_validate({**valid_server_env, "ALLOW_ORIGINS": raw})
            with pytest.raises(ValueError, match=match):
                _ = bad.allow_origins_list

    @pytest.mark.parametrize(
        ("overrides", "expected_tokens"),
        [
            ({}, ["test-agent", "AGENT_NAME", "LOG_LEVEL"]),
            ({"SQLITE_PATH": "/tmp/blacki.db"}, ["SQLITE_PATH"]),
        ],
    )
    def test_print_config(
        self,
        valid_server_env: dict[str, str],
        capsys: pytest.CaptureFixture[str],
        overrides: dict[str, str],
        expected_tokens: list[str],
    ) -> None:
        ServerEnv.model_validate({**valid_server_env, **overrides}).print_config()
        out = capsys.readouterr().out
        for token in expected_tokens:
            assert token in out


class TestInitializeEnvironment:
    def test_success_and_options(
        self,
        valid_server_env: dict[str, str],
        set_environment: Any,
        mock_load_dotenv: MagicMock,
        mock_print_config: Any,
    ) -> None:
        set_environment(valid_server_env)
        with mock_print_config(ServerEnv) as mock_print:
            env = initialize_environment(ServerEnv)
        mock_load_dotenv.assert_called_once_with(override=True)
        mock_print.assert_called_once()
        assert env.agent_name == "test-agent"

        mock_load_dotenv.reset_mock()
        with mock_print_config(ServerEnv) as mock_print:
            initialize_environment(ServerEnv, override_dotenv=False, print_config=False)
        mock_load_dotenv.assert_called_once_with(override=False)
        mock_print.assert_not_called()

    def test_validation_failure_prints_errors_and_exits(
        self,
        capsys: pytest.CaptureFixture[str],
        mock_load_dotenv: MagicMock,
        mock_sys_exit: MagicMock,
    ) -> None:
        with pytest.raises(SystemExit):
            initialize_environment(ServerEnv, print_config=False)
        mock_sys_exit.assert_called_once_with(1)
        assert "Environment validation failed" in capsys.readouterr().out


class TestEdgeCases:
    def test_boolean_field_parsing(self, valid_server_env: dict[str, str]) -> None:
        for truthy in [
            "true",
            "True",
            "TRUE",
            "1",
            "yes",
            "Yes",
            "on",
            "On",
            "t",
            "y",
            "Y",
        ]:
            assert (
                ServerEnv.model_validate(
                    {**valid_server_env, "RELOAD_AGENTS": truthy}
                ).reload_agents
                is True
            )
        for falsy in [
            "false",
            "False",
            "FALSE",
            "0",
            "no",
            "No",
            "off",
            "Off",
            "f",
            "n",
            "N",
        ]:
            assert (
                ServerEnv.model_validate(
                    {**valid_server_env, "RELOAD_AGENTS": falsy}
                ).reload_agents
                is False
            )
        for invalid in [
            "",
            "maybe",
            "2",
            "yep",
            "nope",
            "enabled",
            "disabled",
            "ok",
            "sure",
            "nah",
        ]:
            with pytest.raises(ValidationError) as exc_info:
                ServerEnv.model_validate(
                    {**valid_server_env, "SERVE_WEB_INTERFACE": invalid}
                )
            assert any(e["type"] == "bool_parsing" for e in exc_info.value.errors())
