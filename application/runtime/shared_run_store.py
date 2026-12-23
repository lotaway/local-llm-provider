from __future__ import annotations

import hashlib
import json
from typing import Any


class RunStoreConflict(RuntimeError):
    def __init__(self, run_id: str, expected_version: int, actual_version: int):
        self.run_id = run_id
        self.expected_version = expected_version
        self.actual_version = actual_version
        super().__init__(f"Run Store version conflict for {run_id}: expected {expected_version}, found {actual_version}")


_SAVE_SCRIPT = """
local current = redis.call("GET", KEYS[1])
local version = 0
if current then
    version = tonumber(cjson.decode(current).version) or 0
end
local expected = tonumber(ARGV[1])
if version ~= expected then
    return -(version + 1)
end
local next_version = version + 1
redis.call("SET", KEYS[1], cjson.encode({version = next_version, run_id = ARGV[3], record = cjson.decode(ARGV[2])}))
return next_version
"""

_DELETE_SCRIPT = """
local current = redis.call("GET", KEYS[1])
if not current then
    return 0
end
local version = tonumber(cjson.decode(current).version) or 0
if version ~= tonumber(ARGV[1]) then
    return -(version + 1)
end
redis.call("DEL", KEYS[1])
return 1
"""


class RedisRunStore:
    def __init__(self, client: Any, key_prefix: str = "agent_run_store:"):
        self.client = client
        self.key_prefix = key_prefix.rstrip(":") or "agent_run_store"

    def get(self, run_id: str) -> tuple[int, dict[str, Any]] | None:
        value = self.client.get(self._key(run_id))
        if value is None:
            return None
        envelope = json.loads(value)
        version = int(envelope["version"])
        record = envelope["record"]
        if version < 1 or not isinstance(record, dict):
            raise ValueError("Invalid shared Run Store record")
        return version, record

    def save(self, run_id: str, record: dict[str, Any], expected_version: int = 0) -> int:
        if not run_id or not isinstance(record, dict):
            raise ValueError("Run Store requires a run ID and object record")
        if isinstance(expected_version, bool) or not isinstance(expected_version, int) or expected_version < 0:
            raise ValueError("Run Store expected version must be a non-negative integer")
        payload = json.dumps(record, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        result = int(self.client.eval(_SAVE_SCRIPT, 1, self._key(run_id), expected_version, payload, run_id))
        if result < 1:
            raise RunStoreConflict(run_id, expected_version, -result - 1)
        return result

    def delete(self, run_id: str, expected_version: int) -> bool:
        if isinstance(expected_version, bool) or not isinstance(expected_version, int) or expected_version < 1:
            raise ValueError("Run Store delete requires a positive version")
        result = int(self.client.eval(_DELETE_SCRIPT, 1, self._key(run_id), expected_version))
        if result < 0:
            raise RunStoreConflict(run_id, expected_version, -result - 1)
        return bool(result)

    def list(self) -> list[tuple[str, int, dict[str, Any]]]:
        pattern = f"{self.key_prefix}:run:*"
        records = []
        for key in self.client.scan_iter(match=pattern):
            value = self.client.get(key)
            if value is None:
                continue
            envelope = json.loads(value)
            version = int(envelope["version"])
            record = envelope["record"]
            if version < 1 or not isinstance(record, dict):
                raise ValueError("Invalid shared Run Store record")
            run_id = key.decode() if isinstance(key, bytes) else str(key)
            records.append((str(envelope["run_id"]), version, record))
        return records

    def _key(self, run_id: str) -> str:
        digest = hashlib.sha256(run_id.encode("utf-8")).hexdigest()
        return f"{self.key_prefix}:run:{digest}"


_SHARED_RUN_STORE = None


def get_shared_run_store() -> RedisRunStore:
    global _SHARED_RUN_STORE
    if _SHARED_RUN_STORE is not None:
        return _SHARED_RUN_STORE
    import os
    import redis

    redis_url = os.getenv("REDIS_URL", "").strip()
    if not redis_url:
        raise RuntimeError("REDIS_URL is required when AGENT_RUN_STORE_BACKEND=redis")
    client = redis.Redis.from_url(
        redis_url,
        decode_responses=True,
        socket_connect_timeout=2,
        socket_timeout=2,
    )
    client.ping()
    prefix = os.getenv("AGENT_RUN_STORE_REDIS_PREFIX", "agent_run_store:").strip()
    _SHARED_RUN_STORE = RedisRunStore(client, prefix or "agent_run_store:")
    return _SHARED_RUN_STORE
