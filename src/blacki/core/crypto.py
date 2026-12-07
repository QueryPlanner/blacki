"""Shared refresh-token encryption primitives."""

from __future__ import annotations

from cryptography.fernet import Fernet, InvalidToken


class TokenEncryptionError(ValueError):
    """Raised when an encrypted refresh token cannot be protected or opened."""


class TokenCipher:
    """Encrypt and decrypt refresh tokens with a Fernet key from a secret store."""

    def __init__(self, key: str) -> None:
        try:
            self._fernet = Fernet(key.encode("ascii"))
        except (ValueError, TypeError, UnicodeEncodeError) as exc:
            raise TokenEncryptionError(
                "GOOGLE_HEALTH_TOKEN_ENCRYPTION_KEY is invalid"
            ) from exc

    def encrypt(self, value: str) -> str:
        """Return an encrypted representation of a refresh token."""
        if not value:
            raise TokenEncryptionError("Cannot encrypt an empty refresh token")
        return self._fernet.encrypt(value.encode("utf-8")).decode("ascii")

    def decrypt(self, value: str) -> str:
        """Return a refresh token from its encrypted representation."""
        try:
            return self._fernet.decrypt(value.encode("ascii")).decode("utf-8")
        except (InvalidToken, UnicodeDecodeError, UnicodeEncodeError) as exc:
            raise TokenEncryptionError("Stored Google Health token is invalid") from exc
