from typing import Any

from infrastructure.external_auth.providers.base import (
    TIMEOUT_SECONDS,
    AuthProvider,
    DeviceGrant,
    Token,
)
from infrastructure.external_auth.providers.github import GitHubProvider

PROVIDERS = {"github": GitHubProvider}


def build_provider(name: str, **kwargs: Any) -> AuthProvider:
    provider = PROVIDERS.get(name)
    if provider is None:
        raise ValueError(f"unsupported auth provider: {name}")
    return provider(**kwargs)


__all__ = [
    "TIMEOUT_SECONDS",
    "AuthProvider",
    "DeviceGrant",
    "GitHubProvider",
    "PROVIDERS",
    "Token",
    "build_provider",
]
