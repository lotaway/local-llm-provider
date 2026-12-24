import json

import pytest
from fastapi import HTTPException

from application.runtime.client_registry import RedisClientRegistry
from interfaces.http.routes.agent_client_registry import ClientRegistrationRequest, ClientRegistryMixin


class FakeRedis:
    def __init__(self):
        self.values = {}

    def get(self, key):
        return self.values.get(key)

    def set(self, key, value):
        self.values[key] = value

    def scan_iter(self, match):
        prefix = match.removesuffix("*")
        return [key for key in self.values if key.startswith(prefix)]

    def eval(self, script, numkeys, key, *args):
        current = self.values.get(key)
        entry = json.loads(current) if current is not None else None
        if len(args) == 1 and "entry.status = \"offline\"" in script:
            if not entry:
                return ""
            now = float(args[0])
            entry["status"] = "offline"
            entry["updated_at"] = now
            entry["last_seen_at"] = now
            self.values[key] = json.dumps(entry)
            return json.dumps(entry)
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


class ClientRegistryHarness(ClientRegistryMixin):
    def __init__(self, client):
        self.client_registry = {}
        self.shared_client_registry = RedisClientRegistry(client)


def test_client_registry_mixin_uses_shared_registration_for_capability_checks():
    registry = ClientRegistryHarness(FakeRedis())
    identity = {"role": "client", "authorized_capabilities": ["shell", "filesystem"]}

    entry = registry.register_client(
        "client-1",
        identity,
        ClientRegistrationRequest(capabilities=["shell"]),
    )

    assert entry["status"] == "online"
    assert registry.get_client_registration("client-1", identity)["registration"]["capabilities"] == ["shell"]
    assert registry._allowed_client_capabilities("client-1", identity) == ["shell"]


def test_client_registry_mixin_heartbeat_and_disconnect_are_shared():
    registry = ClientRegistryHarness(FakeRedis())
    identity = {"role": "client", "authorized_capabilities": ["shell"]}
    registry.register_client("client-1", identity, ClientRegistrationRequest(capabilities=["shell"]))

    heartbeat = registry.heartbeat_client("client-1")
    disconnected = registry.disconnect_client("client-1")

    assert heartbeat["last_seen_at"] >= heartbeat["registered_at"]
    assert disconnected["status"] == "offline"
    with pytest.raises(HTTPException) as error:
        registry._assert_client_online("client-1", identity)
    assert error.value.status_code == 409


def test_client_registry_mixin_marks_expired_shared_client_offline(monkeypatch):
    registry = ClientRegistryHarness(FakeRedis())
    registry.shared_client_registry.set("client-1", {
        "client_id": "client-1",
        "status": "online",
        "capabilities": ["shell"],
        "last_seen_at": 100,
        "updated_at": 100,
    })
    monkeypatch.setenv("CLIENT_HEARTBEAT_TIMEOUT_SECONDS", "10")
    monkeypatch.setattr("interfaces.http.routes.agent_client_registry.time.time", lambda: 120)

    with pytest.raises(HTTPException) as error:
        registry._assert_client_online("client-1", {"role": "client"})

    assert error.value.status_code == 409
    assert registry.shared_client_registry.get("client-1")["status"] == "offline"


def test_client_registry_counts_shared_online_clients():
    client = FakeRedis()
    registry = RedisClientRegistry(client)
    registry.set("client-1", {"status": "online"})
    registry.set("client-2", {"status": "offline"})
    registry.set("client-3", {"status": "online"})

    assert registry.count_online() == 2


def test_client_registry_state_is_shared_across_registry_instances():
    redis = FakeRedis()
    first = RedisClientRegistry(redis)
    second = RedisClientRegistry(redis)
    first.set("client-1", {
        "client_id": "client-1",
        "status": "online",
        "capabilities": ["shell"],
        "last_seen_at": 100,
        "updated_at": 100,
    })

    assert second.get("client-1")["capabilities"] == ["shell"]
    status, heartbeat = second.heartbeat("client-1", 105, 10)

    assert status == "online"
    assert first.get("client-1")["last_seen_at"] == 105
    disconnected = second.disconnect("client-1", 110)

    assert disconnected["status"] == "offline"
    assert first.get("client-1")["status"] == "offline"
