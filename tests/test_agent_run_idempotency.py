import json
import os
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi import HTTPException

from interfaces.http.routes.agent_routes import AgentRunManager


def build_record():
    return {
        "run_id": "run-1",
        "session_id": "session-1",
        "client_id": "client-a",
        "idempotency_key": "request-1",
        "idempotency_fingerprint": "fingerprint-1",
        "final_message_id": "message-1",
        "runtime": None,
        "state": None,
        "stored_response": {
            "run_id": "run-1",
            "session_id": "session-1",
            "status": "failed",
        },
        "runtime_state": None,
        "decisions": [],
        "client_results": [],
    }


def test_run_store_restores_idempotency_metadata():
    manager = AgentRunManager()

    snapshot = manager._snapshot_record(build_record())
    restored = manager._restore_run_record(snapshot)

    assert restored["idempotency_key"] == "request-1"
    assert restored["idempotency_fingerprint"] == "fingerprint-1"
    assert restored["final_message_id"] == "message-1"


def test_run_lookup_recovers_by_idempotency_key():
    manager = AgentRunManager()
    manager.runs["run-1"] = build_record()

    response = manager.get_run_by_idempotency_key(
        "session-1", "client-a", "request-1", "fingerprint-1"
    )

    assert response["run_id"] == "run-1"


def test_run_lookup_rejects_reused_key_with_different_payload():
    manager = AgentRunManager()
    manager.runs["run-1"] = build_record()

    with pytest.raises(HTTPException) as error:
        manager.get_run_by_idempotency_key(
            "session-1", "client-a", "request-1", "different-fingerprint"
        )

    assert error.value.status_code == 409



def test_remote_active_idempotent_run_is_read_without_refreshing_remote_runtime():
    manager = AgentRunManager()
    manager.run_store_backend = "redis"
    manager.runtime_worker_id = "worker-local"
    manager.idempotency_reservations = type(
        "Reservations",
        (),
        {"lookup": lambda self, owner, session, key, fingerprint: type(
            "Reservation",
            (),
            {"status": "existing", "run_id": "run-1"},
        )()},
    )()
    snapshot = manager._snapshot_record(build_record())
    snapshot["runtime_owner_worker_id"] = "worker-remote"
    snapshot["response"] = {
        "run_id": "run-1",
        "session_id": "session-1",
        "status": "running",
        "state": {"status": "running"},
    }
    manager.shared_run_store = SharedRunStore([("run-1", 4, snapshot)])
    manager._store_versions = {}

    response = manager.get_run_by_idempotency_key(
        "session-1", "client-a", "request-1", "fingerprint-1"
    )

    assert response["status"] == "running"
    assert manager.runs == {}
    assert manager._store_versions == {}



def test_run_store_fsyncs_checkpoint_before_atomic_replace(monkeypatch, tmp_path):
    manager = AgentRunManager()
    manager.store_path = str(tmp_path / "agent_runs.json")
    events = []
    original_fsync = os.fsync
    original_replace = os.replace

    def tracked_fsync(descriptor):
        events.append("fsync")
        original_fsync(descriptor)

    def tracked_replace(source, destination):
        events.append("replace")
        original_replace(source, destination)

    monkeypatch.setattr(os, "fsync", tracked_fsync)
    monkeypatch.setattr(os, "replace", tracked_replace)

    manager._write_store_payload({"runs": []})

    assert events.index("fsync") < events.index("replace")
    if os.name != "nt":
        assert events[-1] == "fsync"
    assert json.loads((tmp_path / "agent_runs.json").read_text()) == {"runs": []}


def test_run_store_serializes_concurrent_checkpoint_writes(tmp_path):
    manager = AgentRunManager()
    manager.store_path = str(tmp_path / "agent_runs.json")
    manager.store_enabled = True

    with ThreadPoolExecutor(max_workers=8) as executor:
        results = list(executor.map(lambda _: manager._save_store(), range(32)))

    assert all(results)
    assert json.loads((tmp_path / "agent_runs.json").read_text()) == {
        "schema_version": 2,
        "serialization_version": 1,
        "session_latest": {},
        "runs": [],
    }
    assert list(tmp_path.glob(".agent_runs.json.*.tmp")) == []


def test_client_id_named_admin_does_not_bypass_run_owner_check():
    manager = AgentRunManager()
    record = build_record()

    with pytest.raises(HTTPException) as error:
        manager._assert_owner(record, "admin", {"client_id": "admin", "role": "client"})

    assert error.value.status_code == 403

    manager._assert_owner(record, "admin", {"client_id": "admin", "role": "admin"})


class SharedRunStore:
    def __init__(self, records):
        self.records = records

    def list(self):
        return self.records

    def get(self, run_id):
        return next(((version, snapshot) for current_id, version, snapshot in self.records if current_id == run_id), None)


def test_run_lookup_refreshes_accepted_idempotent_run_from_shared_store():
    manager = AgentRunManager()
    manager.store_enabled = False
    snapshot = manager._snapshot_record(build_record())
    manager.run_store_backend = "redis"
    manager.shared_run_store = SharedRunStore([("run-1", 4, snapshot)])
    manager._store_versions = {}

    response = manager.get_run_by_idempotency_key(
        "session-1", "client-a", "request-1", "fingerprint-1"
    )

    assert response["run_id"] == "run-1"
    assert manager._store_versions["run-1"] == 4
