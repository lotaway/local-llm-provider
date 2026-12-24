import asyncio
import time
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from interfaces.http.routes.agent_run_store import AgentRunStoreMixin


class FakeSharedRunStore:
    def __init__(self, snapshot):
        self.version = 3
        self.snapshot = snapshot
        self.saved = []

    def get(self, run_id):
        return self.version, dict(self.snapshot)

    def save(self, run_id, snapshot, expected_version):
        if expected_version != self.version:
            raise RuntimeError("version conflict")
        self.version += 1
        self.snapshot = dict(snapshot)
        self.saved.append((run_id, dict(snapshot), expected_version))
        return self.version


class FakeAdmission:
    def renew(self, reservation):
        return True

    def reserve(self, owner_id, per_client_limit, global_limit):
        return SimpleNamespace(
            owner_id=owner_id,
            token="admission-token",
            expires_at=2000,
            lease_seconds=30,
            owner_key="owner-key",
            global_key="global-key",
        )


class FakeManager(AgentRunStoreMixin):
    def __init__(self, snapshot, worker=None):
        self.run_store_backend = "redis"
        self.runtime_worker_id = "worker-b"
        self.shared_run_store = FakeSharedRunStore(snapshot)
        self.runtime_worker_registry = SimpleNamespace(get=lambda worker_id: worker)
        self.active_run_admission = FakeAdmission()
        self._store_versions = {}
        self.runs = {}
        self.started = []
        self.renewed = []
        self.saved = 0

    def _assert_owner(self, snapshot, client_id, client_identity):
        return None

    def _is_resumable_state(self, record, state):
        context = state.get("context") or {}
        return isinstance(context.get("orchestration_resume_snapshot"), dict)

    def _restore_run_record(self, snapshot):
        return {
            "run_id": snapshot["run_id"],
            "session_id": snapshot["session_id"],
            "client_id": snapshot.get("client_id", ""),
            "owner_id": snapshot.get("owner_id", ""),
            "runtime_owner_worker_id": snapshot.get("runtime_owner_worker_id"),
            "runtime_owner_epoch": snapshot.get("runtime_owner_epoch", 1),
            "runtime": None,
            "runtime_state": snapshot["runtime_state"],
            "stored_response": snapshot.get("response") or {},
            "active_run_reservation": None,
        }

    def _rehydrate_runtime(self, record):
        runtime = SimpleNamespace(
            state=SimpleNamespace(
                context={"initial_input": "resume query"},
                current_agent="qa",
            ),
            _run_prepared=False,
        )
        record["runtime"] = runtime
        return runtime

    def _active_run_limit(self, name, default, maximum):
        return default

    @staticmethod
    def _serialize_active_run_reservation(reservation):
        return {"owner_id": reservation.owner_id, "token": reservation.token}

    def _start_active_run_lease(self, record, reservation):
        self.renewed.append(record["run_id"])

    def _start_background(self, record, query, start_agent, context):
        self.started.append((record["run_id"], query, start_agent))

    def _snapshot_record(self, record):
        return {
            **self.shared_run_store.snapshot,
            "runtime_owner_worker_id": record["runtime_owner_worker_id"],
            "runtime_owner_epoch": record["runtime_owner_epoch"],
            "active_run_reservation": record["active_run_reservation"],
        }

    def _save_store(self):
        self.saved += 1
        return True


def recovery_snapshot(status="running", checkpoint=True, owner="worker-a"):
    context = {}
    if checkpoint:
        context["orchestration_resume_snapshot"] = {
            "schema_version": 2,
            "dag": {"run_id": "run-1", "tasks": []},
        }
    return {
        "schema_version": 2,
        "run_id": "run-1",
        "session_id": "session-1",
        "client_id": "client-1",
        "owner_id": "client-1",
        "runtime_owner_worker_id": owner,
        "runtime_owner_epoch": 1,
        "response": {"status": status},
        "runtime_state": {"status": status, "context": context},
    }


def test_offline_running_run_is_claimed_and_restarted_from_checkpoint():
    manager = FakeManager(recovery_snapshot())

    claimed = asyncio.run(manager.takeover_offline_runtime("run-1", "client-1"))

    assert claimed is True
    assert manager.shared_run_store.version == 5
    assert manager.shared_run_store.snapshot["runtime_owner_worker_id"] == "worker-b"
    assert manager.shared_run_store.snapshot["runtime_owner_epoch"] == 2
    assert manager.started == [("run-1", "resume query", "qa")]
    assert manager.renewed == ["run-1"]
    assert len(manager.shared_run_store.saved) == 2


def test_online_run_owner_is_not_replaced():
    manager = FakeManager(
        recovery_snapshot(),
        worker={"status": "online", "expires_at": time.time() + 100},
    )

    claimed = asyncio.run(manager.takeover_offline_runtime("run-1", "client-1"))

    assert claimed is False
    assert manager.shared_run_store.version == 3
    assert manager.started == []


def test_offline_running_run_without_recovery_checkpoint_fails_closed():
    manager = FakeManager(recovery_snapshot(checkpoint=False))

    with pytest.raises(HTTPException) as error:
        asyncio.run(manager.takeover_offline_runtime("run-1", "client-1"))

    assert error.value.status_code == 503
    assert manager.shared_run_store.version == 3
    assert manager.started == []


def test_same_worker_id_can_recover_run_after_process_restart():
    manager = FakeManager(
        recovery_snapshot(owner="worker-b"),
        worker={"status": "online", "expires_at": time.time() + 100},
    )

    claimed = asyncio.run(manager.takeover_offline_runtime("run-1", "client-1"))

    assert claimed is True
    assert manager.shared_run_store.snapshot["runtime_owner_epoch"] == 2
    assert manager.started == [("run-1", "resume query", "qa")]


def test_local_owner_restarts_interrupted_runtime_with_new_owner_epoch():
    manager = FakeManager(
        recovery_snapshot(owner="worker-b"),
        worker={"status": "online", "expires_at": time.time() + 100},
    )
    manager.runs["run-1"] = {
        "runtime": SimpleNamespace(
            _active_run_task=None,
            state=SimpleNamespace(
                context={"initial_input": "stale query"},
                current_agent="qa",
            ),
        )
    }

    claimed = asyncio.run(manager.takeover_offline_runtime("run-1", "client-1"))

    assert claimed is True
    assert manager.shared_run_store.snapshot["runtime_owner_epoch"] == 2
    assert manager.started == [("run-1", "resume query", "qa")]
