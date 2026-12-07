"""Tests for browser takeover configuration."""

import pytest

from blacki.features.browser_takeover.config import (
    BrowserTakeoverConfig,
    BrowserTakeoverConfigurationError,
)


def test_config_is_optional(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("BROWSER_TAKEOVER_PUBLIC_URL", raising=False)
    assert BrowserTakeoverConfig.from_environment() is None


def test_valid_https_config(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(
        "BROWSER_TAKEOVER_PUBLIC_URL", "https://blacki.example.ts.net/browser-takeover/"
    )
    monkeypatch.setenv("BROWSER_TAKEOVER_TTL_SECONDS", "420")
    monkeypatch.setenv("BROWSER_TAKEOVER_STREAM_PORT", "9323")
    config = BrowserTakeoverConfig.from_environment()
    assert config is not None
    assert (
        config.public_url,
        config.public_origin,
        config.secure_cookie,
        config.ttl_seconds,
        config.stream_port,
    ) == (
        "https://blacki.example.ts.net/browser-takeover",
        "https://blacki.example.ts.net",
        True,
        420,
        9323,
    )


@pytest.mark.parametrize(
    ("url", "expected_origin"),
    [
        ("https://example.test:443/browser-takeover", "https://example.test"),
        ("https://example.test:8443/browser-takeover", "https://example.test:8443"),
        ("https://[2001:db8::1]:443/browser-takeover", "https://[2001:db8::1]"),
        ("http://localhost:80/browser-takeover", "http://localhost"),
    ],
)
def test_public_origin_omits_only_default_ports(url: str, expected_origin: str) -> None:
    config = BrowserTakeoverConfig(url)
    config.validate()
    assert config.public_origin == expected_origin


def test_public_origin_and_loopback_http() -> None:
    with pytest.raises(BrowserTakeoverConfigurationError, match="must contain a host"):
        _ = BrowserTakeoverConfig("https:///browser-takeover").public_origin
    config = BrowserTakeoverConfig("http://127.0.0.1:8080/browser-takeover")
    config.validate()
    assert config.secure_cookie is False


@pytest.mark.parametrize(
    ("url", "message"),
    [
        ("http://example.test/browser-takeover", "must use HTTPS"),
        ("https:///browser-takeover", "absolute URL"),
        ("https://:443/browser-takeover", "absolute URL"),
        ("https://example.test:notaport/browser-takeover", "valid host and port"),
        ("https://example.test:0/browser-takeover", "valid port"),
        ("https://user:pass@example.test/browser-takeover", "without credentials"),
        ("https://example.test/browser-takeover?x=1", "query or fragment"),
        ("https://example.test/takeover", "must end with /browser-takeover"),
    ],
)
def test_unsafe_urls_are_rejected(url: str, message: str) -> None:
    with pytest.raises(BrowserTakeoverConfigurationError, match=message):
        BrowserTakeoverConfig(url).validate()


@pytest.mark.parametrize(
    ("ttl", "port"),
    [(59, 9223), (901, 9223), (300, 80), (300, 70000)],
)
def test_unsafe_limits_are_rejected(ttl: int, port: int) -> None:
    with pytest.raises(BrowserTakeoverConfigurationError):
        BrowserTakeoverConfig(
            "https://example.test/browser-takeover", ttl_seconds=ttl, stream_port=port
        ).validate()


def test_non_integer_environment_values_are_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(
        "BROWSER_TAKEOVER_PUBLIC_URL", "https://example.test/browser-takeover"
    )
    monkeypatch.setenv("BROWSER_TAKEOVER_TTL_SECONDS", "five")
    with pytest.raises(BrowserTakeoverConfigurationError, match="must be integers"):
        BrowserTakeoverConfig.from_environment()
