from __future__ import annotations

import hashlib
import json
from typing import Any


_HEARTBEAT_SCRIPT = """
local current = redis.call("GET", KEYS[1])
if not current then
    return {0, ""}
end
local entry = cjson.decode(current)
if entry.status ~= "online" then
    return {-1, current}
end
local now = tonumber(ARGV[1])
local timeout = tonumber(ARGV[2])
local last_seen = tonumber(entry.last_seen_at or entry.updated_at or 0)
if now - last_seen > timeout then
    entry.status = "offline"
    entry.updated_at = now
    redis.call("SET", KEYS[1], cjson.encode(entry))
    return {-2, cjson.encode(entry)}
end
entry.last_seen_at = now
redis.call("SET", KEYS[1], cjson.encode(entry))
return {1, cjson.encode(entry)}
"""

_ASSERT_ONLINE_SCRIPT = """
local current = redis.call("GET", KEYS[1])
if not current then
    return {0, ""}
end
local entry = cjson.decode(current)
if entry.status ~= "online" then
    return {-1, current}
end
local now = tonumber(ARGV[1])
local timeout = tonumber(ARGV[2])
local last_seen = tonumber(entry.last_seen_at or entry.updated_at or 0)
if now - last_seen > timeout then
    entry.status = "offline"
    entry.updated_at = now
    redis.call("SET", KEYS[1], cjson.encode(entry))
    return {-2, cjson.encode(entry)}
end
return {1, current}
"""

_DISCONNECT_SCRIPT = """
local current = redis.call("GET", KEYS[1])
if not current then
    return ""
end
local entry = cjson.decode(current)
local now = tonumber(ARGV[1])
entry.status = "offline"
entry.updated_at = now
entry.last_seen_at = now
redis.call("SET", KEYS[1], cjson.encode(entry))
return cjson.encode(entry)
"""


class RedisClientRegistry:
    def __init__(self, client: Any, key_prefix: str = "agent_client_registry:"):
        self.client = client
        self.key_prefix = key_prefix.rstrip(":") or "agent_client_registry"

    def get(self, client_id: str) -> dict[str, Any] | None:
        value = self.client.get(self._key(client_id))
        return json.loads(value) if value is not None else None

    def set(self, client_id: str, entry: dict[str, Any]) -> None:
        if not client_id or not isinstance(entry, dict):
            raise ValueError("Client Registry requires a client ID and object entry")
        self.client.set(
            self._key(client_id),
            json.dumps(entry, ensure_ascii=False, separators=(",", ":"), allow_nan=False),
        )

    def heartbeat(self, client_id: str, now: float, timeout: float) -> tuple[str, dict[str, Any] | None]:
        result = self.client.eval(_HEARTBEAT_SCRIPT, 1, self._key(client_id), now, timeout)
        status = int(result[0])
        entry = json.loads(result[1]) if result[1] else None
        return ({1: "online", 0: "missing", -1: "offline", -2: "expired"}.get(status, "invalid"), entry)

    def assert_online(self, client_id: str, now: float, timeout: float) -> tuple[str, dict[str, Any] | None]:
        result = self.client.eval(_ASSERT_ONLINE_SCRIPT, 1, self._key(client_id), now, timeout)
        status = int(result[0])
        entry = json.loads(result[1]) if result[1] else None
        return ({1: "online", 0: "missing", -1: "offline", -2: "expired"}.get(status, "invalid"), entry)

    def disconnect(self, client_id: str, now: float) -> dict[str, Any] | None:
        value = self.client.eval(_DISCONNECT_SCRIPT, 1, self._key(client_id), now)
        return json.loads(value) if value else None

    def count_online(self) -> int:
        count = 0
        for key in self.client.scan_iter(match=f"{self.key_prefix}:client:*"):
            value = self.client.get(key)
            if value is not None and json.loads(value).get("status") == "online":
                count += 1
        return count

    def _key(self, client_id: str) -> str:
        digest = hashlib.sha256(client_id.encode("utf-8")).hexdigest()
        return f"{self.key_prefix}:client:{digest}"
