from __future__ import annotations

import hashlib
import json
import time
import uuid
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit


_REGISTER_SCRIPT = """
local current = redis.call("GET", KEYS[1])
if current then
    return 0
end
redis.call("SET", KEYS[1], ARGV[1], "PX", ARGV[2], "NX")
return 1
"""

_HEARTBEAT_SCRIPT = """
local current = redis.call("GET", KEYS[1])
if not current then
    return 0
end
local entry = cjson.decode(current)
if entry.token ~= ARGV[1] then
    return -1
end
local now = tonumber(ARGV[2])
local lease_ms = tonumber(ARGV[3])
entry.last_seen_at = now
entry.expires_at = now + lease_ms / 1000
redis.call("SET", KEYS[1], cjson.encode(entry), "PX", lease_ms)
return 1
"""

_RELEASE_SCRIPT = """
local current = redis.call("GET", KEYS[1])
if not current then
    return 0
end
local entry = cjson.decode(current)
if entry.token ~= ARGV[1] then
    return 0
end
return redis.call("DEL", KEYS[1])
"""


@dataclass(frozen=True)
class RuntimeWorkerLease:
    worker_id: str
    base_url: str
    token: str
    lease_seconds: int


class RedisRuntimeWorkerRegistry:
    def __init__(self, client: Any, key_prefix: str = "agent_runtime_worker:"):
        self.client = client
        self.key_prefix = key_prefix.rstrip(":") or "agent_runtime_worker"

    def register(
        self,
        worker_id: str,
        base_url: str,
        lease_seconds: int = 30,
        now: float | None = None,
    ) -> RuntimeWorkerLease:
        worker_id = str(worker_id or "").strip()
        base_url = str(base_url or "").strip().rstrip("/")
        if not worker_id or len(worker_id) > 128:
            raise ValueError("Runtime worker ID is invalid")
        parsed = urlsplit(base_url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc or parsed.username or parsed.password:
            raise ValueError("Runtime worker URL must be an absolute HTTP(S) URL")
        if parsed.path not in {"", "/"}:
            raise ValueError("Runtime worker URL must not include a path")
        if parsed.query or parsed.fragment:
            raise ValueError("Runtime worker URL cannot contain query or fragment")
        if isinstance(lease_seconds, bool) or not isinstance(lease_seconds, int) or lease_seconds < 10:
            raise ValueError("Runtime worker lease must be at least 10 seconds")
        token = uuid.uuid4().hex
        current = time.time() if now is None else float(now)
        entry = {
            "worker_id": worker_id,
            "base_url": base_url,
            "token": token,
            "status": "online",
            "registered_at": current,
            "last_seen_at": current,
            "expires_at": current + lease_seconds,
        }
        payload = json.dumps(entry, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        registered = self.client.eval(
            _REGISTER_SCRIPT,
            1,
            self._key(worker_id),
            payload,
            lease_seconds * 1000,
        )
        if not registered:
            raise RuntimeError("Runtime worker ID is already registered")
        return RuntimeWorkerLease(worker_id, base_url, token, lease_seconds)

    def heartbeat(self, lease: RuntimeWorkerLease, now: float | None = None) -> bool:
        current = time.time() if now is None else float(now)
        result = self.client.eval(
            _HEARTBEAT_SCRIPT,
            1,
            self._key(lease.worker_id),
            lease.token,
            current,
            lease.lease_seconds * 1000,
        )
        return int(result) == 1

    def unregister(self, lease: RuntimeWorkerLease) -> bool:
        result = self.client.eval(
            _RELEASE_SCRIPT,
            1,
            self._key(lease.worker_id),
            lease.token,
        )
        return bool(result)

    def get(self, worker_id: str) -> dict[str, Any] | None:
        value = self.client.get(self._key(worker_id))
        if value is None:
            return None
        entry = json.loads(value)
        if not isinstance(entry, dict) or entry.get("worker_id") != worker_id:
            raise ValueError("Runtime worker registry record is invalid")
        return {
            "worker_id": entry["worker_id"],
            "base_url": entry["base_url"],
            "status": entry.get("status", "online"),
            "registered_at": entry.get("registered_at"),
            "last_seen_at": entry.get("last_seen_at"),
            "expires_at": entry.get("expires_at"),
        }

    def list_online(self) -> list[dict[str, Any]]:
        workers = []
        for key in self.client.scan_iter(match=f"{self.key_prefix}:worker:*"):
            value = self.client.get(key)
            if value is None:
                continue
            entry = json.loads(value)
            if isinstance(entry, dict) and entry.get("status") == "online":
                workers.append({
                    "worker_id": entry.get("worker_id"),
                    "base_url": entry.get("base_url"),
                    "status": "online",
                    "registered_at": entry.get("registered_at"),
                    "last_seen_at": entry.get("last_seen_at"),
                    "expires_at": entry.get("expires_at"),
                })
        return workers

    def _key(self, worker_id: str) -> str:
        digest = hashlib.sha256(str(worker_id).encode("utf-8")).hexdigest()
        return f"{self.key_prefix}:worker:{digest}"
