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
