from typing import Any, Dict, List
from urllib.parse import urljoin

import httpx

from infrastructure.external_auth.providers.base import TIMEOUT_SECONDS


def discover(resource_metadata_url: str) -> Dict[str, Any]:
    if not resource_metadata_url:
        return {}
    resource = _get_json(resource_metadata_url)
    auth_server = _auth_server(resource)
    if not auth_server:
        return {}
    metadata = _auth_server_metadata(auth_server)
    return _normalize(metadata, resource)


def _get_json(url: str) -> Dict[str, Any]:
    response = httpx.get(url, headers={"Accept": "application/json"}, timeout=TIMEOUT_SECONDS)
    response.raise_for_status()
    data = response.json()
    return data if isinstance(data, dict) else {}


def _auth_server(resource: Dict[str, Any]) -> str:
    servers = resource.get("authorization_servers") or []
    if isinstance(servers, list) and servers:
        return str(servers[0] or "")
    return str(resource.get("authorization_server") or "")


def _auth_server_metadata(auth_server: str) -> Dict[str, Any]:
    for path in ("/.well-known/oauth-authorization-server", "/.well-known/openid-configuration"):
        url = urljoin(auth_server.rstrip("/") + "/", path.lstrip("/"))
        try:
            data = _get_json(url)
        except Exception:
            continue
        if data.get("authorization_endpoint") and data.get("token_endpoint"):
            return data
    return {}


def _normalize(metadata: Dict[str, Any], resource: Dict[str, Any]) -> Dict[str, Any]:
    if not metadata:
        return {}
    return {
        "authorization_endpoint": str(metadata.get("authorization_endpoint") or ""),
        "token_endpoint": str(metadata.get("token_endpoint") or ""),
        "revocation_endpoint": str(metadata.get("revocation_endpoint") or ""),
        "device_authorization_endpoint": str(metadata.get("device_authorization_endpoint") or ""),
        "scopes_supported": list(metadata.get("scopes_supported") or []),
        "resource": str(resource.get("resource") or ""),
    }
