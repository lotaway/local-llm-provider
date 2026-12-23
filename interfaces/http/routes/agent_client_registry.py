import math
import os
import time
from typing import Any, Dict, Optional

from fastapi import HTTPException
from pydantic import BaseModel, Field


class ClientRegistrationRequest(BaseModel):
    capabilities: list[str] = Field(default_factory=list)
    client_name: str = ""
    metadata: Dict[str, Any] = Field(default_factory=dict)


class ClientRegistryMixin:
    def register_client(self, client_id: str, identity: Dict[str, Any], req: ClientRegistrationRequest) -> Dict[str, Any]:
        if not client_id or str(identity.get("role") or "") == "admin":
            raise HTTPException(status_code=400, detail="Client registration requires client identity")
        allowed = self._authorized_client_capabilities(client_id, identity)
        requested = [str(c).strip() for c in (req.capabilities or [])]
        if any(not capability or capability == "*" for capability in requested):
            raise HTTPException(status_code=400, detail="Client capabilities must be explicit non-empty values")
        requested = list(dict.fromkeys(requested))
        self._assert_capabilities_authorized(allowed, requested)
        entry = self._build_registration_entry(client_id, req, requested, allowed)
        self._client_registry_set(client_id, entry)
        return dict(entry)

    @staticmethod
    def _assert_capabilities_authorized(allowed: list[str], requested: list[str]) -> None:
        if "*" in allowed:
            return
        denied = [c for c in requested if c not in set(allowed)]
        if denied:
            raise HTTPException(status_code=403, detail=f"capabilities not authorized: {denied}")

    def _build_registration_entry(self, client_id: str, req: ClientRegistrationRequest, requested: list[str], allowed: list[str]) -> Dict[str, Any]:
        now = time.time()
        prev = self._client_registry_get(client_id) or {}
        return {
            "client_id": client_id, "client_name": req.client_name, "capabilities": requested,
            "authorized_capabilities": allowed, "status": "online",
            "registered_at": prev.get("registered_at", now), "updated_at": now, "last_seen_at": now,
            "metadata": dict(req.metadata or {}),
        }

    def heartbeat_client(self, client_id: str) -> Dict[str, Any]:
        now = time.time()
        shared = getattr(self, "shared_client_registry", None)
        if shared is not None:
            status, entry = shared.heartbeat(
                client_id, now, self._client_heartbeat_timeout()
            )
            if status == "missing":
                raise HTTPException(status_code=404, detail="Client not registered")
            if status == "expired":
                raise HTTPException(status_code=409, detail="Client heartbeat expired; re-register required")
            if status != "online" or entry is None:
                raise HTTPException(status_code=409, detail="Client is offline; re-register required")
            return dict(entry)
        entry = self._require_registered_client(client_id)
        self._assert_client_online(client_id, {})
        entry["last_seen_at"] = now
        return dict(entry)

    def disconnect_client(self, client_id: str) -> Dict[str, Any]:
        shared = getattr(self, "shared_client_registry", None)
        if shared is not None:
            entry = shared.disconnect(client_id, time.time())
            if entry is None:
                raise HTTPException(status_code=404, detail="Client not registered")
            return dict(entry)
        entry = self._require_registered_client(client_id)
        entry["status"] = "offline"
        entry["updated_at"] = time.time()
        entry["last_seen_at"] = entry["updated_at"]
        return dict(entry)

    def get_client_registration(self, client_id: str, identity: Dict[str, Any]) -> Dict[str, Any]:
        if str(identity.get("role") or "") == "admin":
            return {"client_id": client_id or "admin", "role": "admin", "authorized_capabilities": ["*"]}
        if not client_id:
            raise HTTPException(status_code=401, detail="Client identity required")
        entry = self._client_registry_get(client_id)
        return {
            "client_id": client_id,
            "role": str(identity.get("role") or "client"),
            "authorized_capabilities": self._authorized_client_capabilities(client_id, identity),
            "registration": dict(entry) if entry else None,
        }

    def _require_registered_client(self, client_id: str) -> Dict[str, Any]:
        if not client_id:
            raise HTTPException(status_code=400, detail="Client identity required")
        entry = self._client_registry_get(client_id)
        if not entry:
            raise HTTPException(status_code=404, detail="Client not registered")
        return entry

    def _authorized_client_capabilities(self, client_id: str, client_identity: Optional[Dict[str, Any]] = None) -> list[str]:
        identity = client_identity or {}
        caps = identity.get("authorized_capabilities")
        if isinstance(caps, list):
            return [str(c) for c in caps]
        if not client_id:
            return []
        try:
            import auth
            for item in auth.load_client_credentials():
                if str(item.get("id") or item.get("client_id") or "") == client_id:
                    return auth._authorized_capabilities(item)
        except Exception:
            return []
        return []

    def _allowed_client_capabilities(self, client_id: str, client_identity: Optional[Dict[str, Any]] = None):
        if not client_id and not client_identity:
            return None
        identity = client_identity or {}
        if str(identity.get("role") or "") == "admin":
            return ["*"]
        entry = self._client_registry_get(client_id)
        if not entry or entry.get("status") != "online":
            return []
        authorized = set(self._authorized_client_capabilities(client_id, identity))
        if "*" in authorized:
            return [str(c) for c in (entry.get("capabilities") or [])]
        return [str(c) for c in (entry.get("capabilities") or []) if str(c) in authorized]

    def _effective_client_capabilities(self, client_id: str, identity: Optional[Dict[str, Any]], requested: list[str]) -> list[str]:
        allowed = self._allowed_client_capabilities(client_id, identity)
        if allowed is None:
            return requested
        if allowed == ["*"]:
            return requested
        self._assert_client_online(client_id, identity)
        if requested:
            unknown = [c for c in requested if c not in set(allowed)]
            if unknown:
                raise HTTPException(status_code=403, detail=f"client capabilities not registered: {unknown}")
            return list(dict.fromkeys(requested))
        return list(allowed)

    def _assert_client_online(self, client_id: str, identity: Optional[Dict[str, Any]]) -> None:
        identity = identity or {}
        if not client_id or str(identity.get("role") or "") == "admin":
            return
        shared = getattr(self, "shared_client_registry", None)
        if shared is not None:
            status, _ = shared.assert_online(client_id, time.time(), self._client_heartbeat_timeout())
            if status == "missing":
                raise HTTPException(status_code=409, detail="Client must register capabilities before starting runs")
            if status == "expired":
                raise HTTPException(status_code=409, detail="Client heartbeat expired; re-register required")
            if status != "online":
                raise HTTPException(status_code=409, detail="Client is offline; re-register required")
            return
        entry = self._client_registry_get(client_id)
        if not entry:
            raise HTTPException(status_code=409, detail="Client must register capabilities before starting runs")
        if entry.get("status") != "online":
            raise HTTPException(status_code=409, detail="Client is offline; re-register required")
        try:
            last_seen = float(entry.get("last_seen_at") or entry.get("updated_at") or 0)
        except (TypeError, ValueError):
            last_seen = 0
        timeout = self._client_heartbeat_timeout()
        if time.time() - last_seen > timeout:
            entry["status"] = "offline"
            entry["updated_at"] = time.time()
            raise HTTPException(status_code=409, detail="Client heartbeat expired; re-register required")

    @staticmethod
    def _client_heartbeat_timeout() -> float:
        try:
            timeout = float(os.getenv("CLIENT_HEARTBEAT_TIMEOUT_SECONDS", "90"))
        except (TypeError, ValueError):
            timeout = 90
        if not math.isfinite(timeout) or timeout <= 0:
            timeout = 90
        return min(max(timeout, 1.0), 3600.0)

    def _client_registry_get(self, client_id: str) -> Optional[Dict[str, Any]]:
        shared = getattr(self, "shared_client_registry", None)
        return shared.get(client_id) if shared is not None else self.client_registry.get(client_id)

    def _client_registry_set(self, client_id: str, entry: Dict[str, Any]) -> None:
        shared = getattr(self, "shared_client_registry", None)
        if shared is not None:
            shared.set(client_id, entry)
        else:
            self.client_registry[client_id] = entry
