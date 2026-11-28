import re
from typing import Any, Dict
from urllib.parse import urlsplit

import httpx

TIMEOUT_SECONDS = 10.0
AUTH_PARAMETER = re.compile(r'(\w+)\s*=\s*"([^"]*)"')


def parse_www_authenticate(header: str) -> Dict[str, str]:
    if not header:
        return {}
    scheme, _, parameters = header.partition(" ")
    result = {"scheme": scheme.strip().lower()}
    for key, value in AUTH_PARAMETER.findall(parameters):
        result[key.lower()] = value
    return result


def protected_resource_metadata(resource_url: str) -> Dict[str, Any]:
    parts = urlsplit(resource_url)
    base = f"{parts.scheme}://{parts.netloc}"
    response = httpx.get(
        f"{base}/.well-known/oauth-protected-resource", timeout=TIMEOUT_SECONDS
    )
    response.raise_for_status()
    return response.json()


def authorization_server_metadata(issuer: str) -> Dict[str, Any]:
    response = httpx.get(
        f"{issuer.rstrip('/')}/.well-known/oauth-authorization-server",
        timeout=TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    return response.json()
