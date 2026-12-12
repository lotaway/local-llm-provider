from typing import Any

from infrastructure.external_auth.providers.base import (
    TIMEOUT_SECONDS,
    AuthProvider,
    DeviceGrant,
    Token,
)
from infrastructure.external_auth.providers.github import GitHubProvider
from infrastructure.external_auth.providers.figma import FigmaProvider

PROVIDERS = {"github": GitHubProvider, "figma": FigmaProvider}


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
    "FigmaProvider",
    "PROVIDERS",
    "Token",
    "build_provider",
]
