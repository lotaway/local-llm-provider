import json

from application.runtime.client_registry import RedisClientRegistry


class FakeRedis:
    def __init__(self):
        self.values = {}

    def get(self, key):
        return self.values.get(key)

    def set(self, key, value):
        self.values[key] = value

    def eval(self, script, numkeys, key, *args):
        current = self.values.get(key)
        entry = json.loads(current) if current is not None else None
        if "entry.last_seen_at = now" in script:
            now, timeout = map(float, args)
            if entry is None:
                return [0, ""]
            if entry["status"] != "online":
                return [-1, current]
            if now - float(entry.get("last_seen_at") or entry.get("updated_at") or 0) > timeout:
                entry["status"] = "offline"
                entry["updated_at"] = now
                self.values[key] = json.dumps(entry)
                return [-2, json.dumps(entry)]
            entry["last_seen_at"] = now
            self.values[key] = json.dumps(entry)
            return [1, json.dumps(entry)]
        if "local timeout = tonumber(ARGV[2])" in script:
            now, timeout = map(float, args)
            if entry is None:
                return [0, ""]
            if entry["status"] != "online":
                return [-1, current]
            if now - float(entry.get("last_seen_at") or entry.get("updated_at") or 0) > timeout:
                entry["status"] = "offline"
                entry["updated_at"] = now
                self.values[key] = json.dumps(entry)
                return [-2, json.dumps(entry)]
            return [1, current]
        if not entry:
            return ""
        now = float(args[0])
        entry["status"] = "offline"
        entry["updated_at"] = now
        entry["last_seen_at"] = now
        self.values[key] = json.dumps(entry)
        return json.dumps(entry)


def test_client_registry_persists_and_reads_registration():
    registry = RedisClientRegistry(FakeRedis())
    entry = {"client_id": "client-1", "status": "online", "capabilities": ["shell"]}

    registry.set("client-1", entry)

    assert registry.get("client-1") == entry


def test_client_registry_heartbeat_updates_online_client():
    registry = RedisClientRegistry(FakeRedis())
    registry.set("client-1", {
        "client_id": "client-1",
        "status": "online",
        "last_seen_at": 100,
        "updated_at": 100,
    })

    status, entry = registry.heartbeat("client-1", 105, 10)

    assert status == "online"
    assert entry["last_seen_at"] == 105


def test_client_registry_heartbeat_does_not_revive_expired_client():
    registry = RedisClientRegistry(FakeRedis())
    registry.set("client-1", {
        "client_id": "client-1",
        "status": "online",
        "last_seen_at": 100,
        "updated_at": 100,
    })

    status, entry = registry.heartbeat("client-1", 120, 10)

    assert status == "expired"
    assert entry["status"] == "offline"


def test_client_registry_assert_online_marks_expired_client_offline():
    registry = RedisClientRegistry(FakeRedis())
    registry.set("client-1", {
        "client_id": "client-1",
        "status": "online",
        "last_seen_at": 100,
        "updated_at": 100,
    })

    status, entry = registry.assert_online("client-1", 120, 10)

    assert status == "expired"
    assert entry["status"] == "offline"


def test_client_registry_disconnect_is_atomic_and_persisted():
    registry = RedisClientRegistry(FakeRedis())
    registry.set("client-1", {
        "client_id": "client-1",
        "status": "online",
        "last_seen_at": 100,
        "updated_at": 100,
    })

    entry = registry.disconnect("client-1", 110)

    assert entry["status"] == "offline"
    assert registry.get("client-1")["updated_at"] == 110
