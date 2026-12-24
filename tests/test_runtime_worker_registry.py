import json

import pytest

from application.runtime.runtime_worker_registry import RedisRuntimeWorkerRegistry


class FakeRedis:
    def __init__(self):
        self.values = {}

    def get(self, key):
        return self.values.get(key)

    def scan_iter(self, match):
        prefix = match.removesuffix("*")
        return [key for key in self.values if key.startswith(prefix)]

    def eval(self, script, numkeys, key, *args):
        current = self.values.get(key)
        if "redis.call(\"SET\", KEYS[1], ARGV[1], \"PX\"" in script:
            if current is not None:
                return 0
            self.values[key] = args[0]
            return 1
        if "entry.last_seen_at = now" in script:
            if current is None:
                return 0
            entry = json.loads(current)
            token, now, lease_ms = args
            if entry["token"] != token:
                return -1
            entry["last_seen_at"] = float(now)
            entry["expires_at"] = float(now) + float(lease_ms) / 1000
            self.values[key] = json.dumps(entry)
            return 1
        if "entry.token ~= ARGV[1]" in script:
            if current is None:
                return 0
            entry = json.loads(current)
            if entry["token"] != args[0]:
                return 0
            self.values.pop(key)
            return 1
        raise AssertionError("unexpected Redis script")


def test_runtime_worker_registry_registers_and_reads_worker_directory():
    registry = RedisRuntimeWorkerRegistry(FakeRedis())

    lease = registry.register("worker-1", "https://agent-1.internal", lease_seconds=30, now=100)

    worker = registry.get("worker-1")

    assert worker["worker_id"] == "worker-1"
    assert worker["base_url"] == "https://agent-1.internal"
    assert worker["status"] == "online"
    assert worker["last_seen_at"] == 100
    assert registry.list_online() == [worker]
    assert lease.token


def test_runtime_worker_registry_heartbeat_renews_only_current_owner():
    redis = FakeRedis()
    first = RedisRuntimeWorkerRegistry(redis)
    second = RedisRuntimeWorkerRegistry(redis)
    lease = first.register("worker-1", "http://127.0.0.1:8000", lease_seconds=30, now=100)

    assert first.heartbeat(lease, now=110) is True
    assert first.get("worker-1")["expires_at"] == 140

    stale = type(lease)(lease.worker_id, lease.base_url, "stale-token", lease.lease_seconds)

    assert second.heartbeat(stale, now=120) is False
    assert second.get("worker-1")["last_seen_at"] == 110


def test_runtime_worker_registry_prevents_duplicate_worker_identity():
    registry = RedisRuntimeWorkerRegistry(FakeRedis())
    registry.register("worker-1", "http://127.0.0.1:8000")

    with pytest.raises(RuntimeError, match="already registered"):
        registry.register("worker-1", "http://127.0.0.1:8001")


def test_runtime_worker_registry_release_is_token_safe():
    registry = RedisRuntimeWorkerRegistry(FakeRedis())
    lease = registry.register("worker-1", "http://127.0.0.1:8000")
    stale = type(lease)(lease.worker_id, lease.base_url, "stale-token", lease.lease_seconds)

    assert registry.unregister(stale) is False
    assert registry.get("worker-1") is not None
    assert registry.unregister(lease) is True
    assert registry.get("worker-1") is None


@pytest.mark.parametrize("url", ("", "agent-1.internal", "ftp://agent-1.internal", "http://user:pass@agent-1.internal", "http://agent-1.internal/path", "http://agent-1.internal/path?x=1"))
def test_runtime_worker_registry_rejects_unsafe_worker_urls(url):
    registry = RedisRuntimeWorkerRegistry(FakeRedis())

    with pytest.raises(ValueError):
        registry.register("worker-1", url)
