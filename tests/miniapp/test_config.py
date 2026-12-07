from __future__ import annotations

import pytest

from blacki.surfaces.miniapp.config import MiniAppConfig, MiniAppConfigurationError

_ENV_KEYS = (
    "MINIAPP_PORT",
    "MINIAPP_HOST",
    "MINIAPP_PUBLIC_URL",
    "MINIAPP_DEV_TELEGRAM_USER_ID",
    "MINIAPP_ALLOW_DEV_SIGN_IN",
    "MINIAPP_INIT_DATA_MAX_AGE_SECONDS",
)


@pytest.mark.parametrize("legacy_flag", [None, "false", "0"])
def test_from_environment_always_on(
    monkeypatch: pytest.MonkeyPatch, legacy_flag: str | None
) -> None:
    if legacy_flag is None:
        monkeypatch.delenv("MINIAPP_ENABLED", raising=False)
    else:
        monkeypatch.setenv("MINIAPP_ENABLED", legacy_flag)
    monkeypatch.delenv("MINIAPP_PORT", raising=False)
    assert MiniAppConfig.from_environment().port == 8090


def test_from_environment_defaults_custom_and_public_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for k in _ENV_KEYS:
        monkeypatch.delenv(k, raising=False)
    cfg = MiniAppConfig.from_environment()
    assert (cfg.host, cfg.port, cfg.public_url, cfg.dev_telegram_user_id) == (
        "127.0.0.1",
        8090,
        None,
        None,
    )
    assert (cfg.init_data_max_age_seconds, cfg.session_ttl_seconds) == (900, 7200)
    assert not cfg.dev_shortcut_enabled and cfg.launch_url is None

    # Stray user id without explicit opt-in flag stays disabled
    monkeypatch.setenv("MINIAPP_DEV_TELEGRAM_USER_ID", "123456")
    cfg_no_opt = MiniAppConfig.from_environment()
    assert (
        cfg_no_opt.dev_telegram_user_id == 123456
        and not cfg_no_opt.dev_shortcut_enabled
    )  # noqa: E501

    # Custom settings + dev shortcut enabled
    for k, v in (
        ("MINIAPP_HOST", "::1"),
        ("MINIAPP_PORT", "8888"),
        ("MINIAPP_INIT_DATA_MAX_AGE_SECONDS", "300"),
        ("MINIAPP_ALLOW_DEV_SIGN_IN", "true"),
    ):
        monkeypatch.setenv(k, v)
    cfg2 = MiniAppConfig.from_environment()
    assert (cfg2.host, cfg2.port, cfg2.init_data_max_age_seconds) == ("::1", 8888, 300)
    assert cfg2.dev_shortcut_enabled is True and cfg2.launch_url is None

    # Public URL sets launch_url and disables dev shortcut
    monkeypatch.setenv("MINIAPP_PUBLIC_URL", "https://miniapp.example.com/")
    cfg3 = MiniAppConfig.from_environment()
    assert cfg3.public_url == "https://miniapp.example.com"
    assert cfg3.launch_url == "https://miniapp.example.com/miniapp/"
    assert cfg3.dev_shortcut_enabled is False


@pytest.mark.parametrize(
    ("host", "expected"),
    [
        ("127.0.0.1", True),
        ("::1", True),
        ("localhost", True),
        ("0.0.0.0", False),  # noqa: S104
        ("10.0.0.5", False),
        ("miniapp.internal", False),
    ],
)
def test_dev_sign_in_loopback_gate(host: str, expected: bool) -> None:
    cfg = MiniAppConfig(host=host, dev_telegram_user_id=123456, allow_dev_sign_in=True)
    if expected:
        cfg.validate()
    assert cfg.dev_shortcut_enabled is expected


@pytest.mark.parametrize(
    ("env_vars", "err_msg"),
    [
        ({"MINIAPP_PORT": "invalid"}, "MINIAPP_PORT must be an integer"),
        ({"MINIAPP_PORT": "80"}, "between 1024 and 65535"),
        ({"MINIAPP_PORT": "70000"}, "between 1024 and 65535"),
        ({"MINIAPP_INIT_DATA_MAX_AGE_SECONDS": "50"}, "between 60 and 86400"),
        ({"MINIAPP_INIT_DATA_MAX_AGE_SECONDS": "90000"}, "between 60 and 86400"),
        ({"MINIAPP_PUBLIC_URL": "http://insecure.com"}, "must be an https URL"),
        ({"MINIAPP_PUBLIC_URL": "https://"}, "must be an https URL"),
        ({"MINIAPP_PUBLIC_URL": "https://u:p@example.com"}, "credentials, a query"),
        ({"MINIAPP_PUBLIC_URL": "https://example.com?q=1"}, "credentials, a query"),
        ({"MINIAPP_PUBLIC_URL": "https://example.com#f"}, "credentials, a query"),
        ({"MINIAPP_ALLOW_DEV_SIGN_IN": "true"}, "needs MINIAPP_DEV_TELEGRAM_USER_ID"),
        (
            {
                "MINIAPP_ALLOW_DEV_SIGN_IN": "true",
                "MINIAPP_DEV_TELEGRAM_USER_ID": "123456",
                "MINIAPP_HOST": "0.0.0.0",  # noqa: S104
            },
            "needs MINIAPP_HOST to be a loopback address",
        ),
    ],
)
def test_validation_errors(
    monkeypatch: pytest.MonkeyPatch, env_vars: dict[str, str], err_msg: str
) -> None:
    for k, v in env_vars.items():
        monkeypatch.setenv(k, v)
    with pytest.raises(MiniAppConfigurationError, match=err_msg):
        MiniAppConfig.from_environment()
