"""Configuration for the private browser takeover endpoint."""

from __future__ import annotations

import os
from dataclasses import dataclass
from urllib.parse import urlsplit


class BrowserTakeoverConfigurationError(ValueError):
    """Raised when browser takeover configuration is unsafe or incomplete."""


def format_origin(scheme: str, host: str, port: int | None) -> str:
    """Format a normalized HTTP(S) origin omitting default ports."""
    scheme_l = scheme.lower()
    host_l = f"[{host.lower()}]" if ":" in host else host.lower()
    is_default = (scheme_l == "https" and port == 443) or (
        scheme_l == "http" and port == 80
    )
    suffix = "" if port is None or is_default else f":{port}"
    return f"{scheme_l}://{host_l}{suffix}"


@dataclass(frozen=True)
class BrowserTakeoverConfig:
    """Validated browser takeover configuration."""

    public_url: str
    ttl_seconds: int = 300
    stream_port: int = 9223

    @classmethod
    def from_environment(cls) -> BrowserTakeoverConfig | None:
        """Build configuration when the optional takeover URL is present."""
        public_url = os.getenv("BROWSER_TAKEOVER_PUBLIC_URL", "").strip()
        if not public_url:
            return None
        try:
            ttl = int(os.getenv("BROWSER_TAKEOVER_TTL_SECONDS", "300"))
            port = int(os.getenv("BROWSER_TAKEOVER_STREAM_PORT", "9223"))
        except ValueError as exc:
            raise BrowserTakeoverConfigurationError(
                "Browser takeover TTL and stream port must be integers"
            ) from exc
        config = cls(
            public_url=public_url.rstrip("/"), ttl_seconds=ttl, stream_port=port
        )
        config.validate()
        return config

    def validate(self) -> None:
        """Reject public URLs and limits that could expose a browser session."""
        parsed = urlsplit(self.public_url)
        try:
            hostname, port = parsed.hostname, parsed.port
        except ValueError as exc:
            raise BrowserTakeoverConfigurationError(
                "BROWSER_TAKEOVER_PUBLIC_URL must contain a valid host and port"
            ) from exc
        loopback_http = parsed.scheme == "http" and hostname in {
            "127.0.0.1",
            "localhost",
        }
        checks = (
            (
                parsed.scheme != "https" and not loopback_http,
                "BROWSER_TAKEOVER_PUBLIC_URL must use HTTPS",
            ),
            (
                not parsed.netloc
                or hostname is None
                or bool(parsed.username or parsed.password),
                "BROWSER_TAKEOVER_PUBLIC_URL must be an absolute URL "
                "without credentials",
            ),
            (port == 0, "BROWSER_TAKEOVER_PUBLIC_URL must use a valid port"),
            (
                bool(parsed.query or parsed.fragment),
                "BROWSER_TAKEOVER_PUBLIC_URL cannot contain a query or fragment",
            ),
            (
                parsed.path != "/browser-takeover",
                "BROWSER_TAKEOVER_PUBLIC_URL must end with /browser-takeover",
            ),
            (
                not 60 <= self.ttl_seconds <= 900,
                "BROWSER_TAKEOVER_TTL_SECONDS must be between 60 and 900",
            ),
            (
                not 1024 <= self.stream_port <= 65535,
                "BROWSER_TAKEOVER_STREAM_PORT must be between 1024 and 65535",
            ),
        )
        for failed, message in checks:
            if failed:
                raise BrowserTakeoverConfigurationError(message)

    @property
    def public_origin(self) -> str:
        """Return the exact origin allowed to redeem takeover tokens."""
        parsed = urlsplit(self.public_url)
        if parsed.hostname is None:
            raise BrowserTakeoverConfigurationError(
                "BROWSER_TAKEOVER_PUBLIC_URL must contain a host"
            )
        return format_origin(parsed.scheme, parsed.hostname, parsed.port)

    @property
    def secure_cookie(self) -> bool:
        """Require Secure cookies outside loopback development."""
        return urlsplit(self.public_url).scheme == "https"
