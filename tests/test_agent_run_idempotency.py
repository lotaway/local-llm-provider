import json
import os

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
