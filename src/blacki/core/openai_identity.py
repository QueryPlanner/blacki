"""Resolve OpenAI workload identity without reading any credential at startup."""

import os

from openai.auth import WorkloadIdentity, k8s_service_account_token_provider

from .exceptions import ConfigurationError


def workload_identity() -> WorkloadIdentity | None:
    """The SDK's projected JWT provider reopens the path on every exchange."""
    provider = os.getenv("OPENAI_IDENTITY_PROVIDER_ID", "").strip()
    account = os.getenv("OPENAI_SERVICE_ACCOUNT_ID", "").strip()
    path = os.getenv("OPENAI_SUBJECT_TOKEN_FILE", "").strip()
    if not (provider or account or path):
        return None
    if not (provider and account):
        raise ConfigurationError(
            "Set both OPENAI_IDENTITY_PROVIDER_ID and OPENAI_SERVICE_ACCOUNT_ID."
        )
    if os.getenv("OPENAI_CUSTOM_HEADERS") or os.getenv("OPENAI_ADMIN_KEY"):
        raise ConfigurationError(
            "Remove custom OpenAI headers and admin credentials for workload identity."
        )
    return {
        "identity_provider_id": provider,
        "service_account_id": account,
        "provider": k8s_service_account_token_provider(
            path or "/run/blacki-oidc/token"
        ),
    }


def openai_configured() -> bool:
    return workload_identity() is not None or bool(
        os.getenv("OPENAI_API_KEY", "").strip()
    )
