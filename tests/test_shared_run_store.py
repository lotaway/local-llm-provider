import json

import pytest

from application.runtime.shared_run_store import RedisRunStore, RunStoreConflict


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
        envelope = json.loads(current) if current is not None else None
        version = int(envelope["version"]) if envelope else 0
        if "next_version" in script:
            expected, payload, run_id = args
            if version != int(expected):
                return -(version + 1)
            next_version = version + 1
            self.values[key] = json.dumps({
                "version": next_version,
                "run_id": run_id,
                "record": json.loads(payload),
            })
            return next_version
        expected = int(args[0])
        if envelope is None:
            return 0
        if version != expected:
            return -(version + 1)
        self.values.pop(key)
        return 1


def test_shared_run_store_creates_and_reads_versioned_record():
    store = RedisRunStore(FakeRedis())

    version = store.save("run-1", {"status": "waiting_client"})

    assert version == 1
    assert store.get("run-1") == (1, {"status": "waiting_client"})


def test_shared_run_store_requires_compare_and_set_for_updates():
    store = RedisRunStore(FakeRedis())
    store.save("run-1", {"status": "running"})

    with pytest.raises(RunStoreConflict) as error:
        store.save("run-1", {"status": "completed"}, expected_version=0)

    assert error.value.actual_version == 1
    assert store.get("run-1") == (1, {"status": "running"})


def test_shared_run_store_allows_update_with_current_version():
    store = RedisRunStore(FakeRedis())
    store.save("run-1", {"status": "running"})

    version = store.save("run-1", {"status": "completed"}, expected_version=1)

    assert version == 2
    assert store.get("run-1") == (2, {"status": "completed"})


def test_shared_run_store_lists_records_without_exposing_run_ids_in_keys():
    store = RedisRunStore(FakeRedis())
    store.save("run-a", {"status": "running"})
    store.save("run-b", {"status": "waiting_client"})

    records = store.list()

    assert {run_id for run_id, _, _ in records} == {"run-a", "run-b"}
    assert all(version == 1 for _, version, _ in records)


def test_shared_run_store_deletes_only_matching_version():
    store = RedisRunStore(FakeRedis())
    store.save("run-1", {"status": "completed"})

    with pytest.raises(RunStoreConflict):
        store.delete("run-1", expected_version=2)

    assert store.delete("run-1", expected_version=1)
    assert store.get("run-1") is None


def test_shared_run_store_rejects_non_json_numbers():
    store = RedisRunStore(FakeRedis())

    with pytest.raises(ValueError):
        store.save("run-1", {"cost": float("nan")})


import threading

from interfaces.http.routes.agent_run_store import AgentRunStoreMixin


class MixinStore(AgentRunStoreMixin):
    def __init__(self, client):
        self.store_enabled = True
        self.run_store_backend = "redis"
        self.shared_run_store = RedisRunStore(client)
        self._store_versions = {}
        self._store_lock = threading.RLock()
        self.runs = {}
        self.session_latest = {}


def _waiting_record(run_id="run-1"):
    return {
        "run_id": run_id,
        "session_id": "session-1",
        "client_id": "client-1",
        "runtime": None,
        "runtime_state": {
            "status": "waiting_client",
            "context": {
                "pending_client_execution": {"execution_id": "execution-1"}
            },
        },
        "stored_response": {
            "run_id": run_id,
            "session_id": "session-1",
            "status": "waiting_client",
        },
    }


def test_run_store_mixin_roundtrips_records_and_session_latest_through_redis():
    redis_client = FakeRedis()
    store = MixinStore(redis_client)
    store.runs["run-1"] = _waiting_record()
    store.session_latest["session-1"] = "run-1"

    assert store._save_store()

    restored = MixinStore(redis_client)
    restored._load_store()

    assert restored.session_latest == {"session-1": "run-1"}
    assert restored.runs["run-1"]["runtime_state"]["context"]["pending_client_execution"]["execution_id"] == "execution-1"


def test_run_store_mixin_preserves_metadata_version_between_saves():
    store = MixinStore(FakeRedis())
    store.runs["run-1"] = _waiting_record()

    assert store._save_store()
    assert store._save_store()
    assert store._store_versions["__agent_run_store_metadata__"] == 2


def test_run_store_mixin_rejects_stale_snapshot_writer():
    redis_client = FakeRedis()
    first = MixinStore(redis_client)
    first.runs["run-1"] = _waiting_record()
    assert first._save_store()

    stale = MixinStore(redis_client)
    stale._load_store()
    first.runs["run-1"]["runtime_state"]["current_agent"] = "first-writer"
    assert first._save_store()

    stale.runs["run-1"]["runtime_state"]["current_agent"] = "stale-writer"

    assert not stale._save_store()

    latest = MixinStore(redis_client)
    latest._load_store()
    assert latest.runs["run-1"]["runtime_state"]["current_agent"] == "first-writer"


def test_run_store_mixin_fails_closed_when_redis_recovery_data_is_corrupt():
    redis_client = FakeRedis()
    redis_client.values["agent_run_store:run:broken"] = "{"
    store = MixinStore(redis_client)

    with pytest.raises(RuntimeError, match="Shared Run Store could not be loaded"):
        store._load_store()
