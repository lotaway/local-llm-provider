import json
import time

import pytest

from interfaces.http.routes.agent_run_store import (
    AGENT_RUN_STORE_SCHEMA_VERSION,
    AGENT_RUN_STORE_SERIALIZATION_VERSION,
    AGENT_RUNTIME_STATE_SCHEMA_VERSION,
    AgentRunStoreMixin,
)


class Store(AgentRunStoreMixin):
    def __init__(self, path):
        self.store_enabled = True
        self.store_path = str(path)
        self.runs = {}
        self.session_latest = {}


def test_run_store_snapshot_contains_schema_and_serialization_versions(tmp_path):
    store = Store(tmp_path / "runs.json")
    store.runs["run-1"] = {
        "run_id": "run-1",
        "session_id": "session-1",
        "client_id": "client-1",
        "runtime": None,
        "runtime_state": {"status": "waiting_client", "context": {}},
        "stored_response": {
            "run_id": "run-1",
            "session_id": "session-1",
            "status": "waiting_client",
        },
    }

    payload = store._build_store_payload()
    snapshot = payload["runs"][0]

    assert payload["schema_version"] == AGENT_RUN_STORE_SCHEMA_VERSION
    assert payload["serialization_version"] == AGENT_RUN_STORE_SERIALIZATION_VERSION
    assert snapshot["schema_version"] == AGENT_RUN_STORE_SCHEMA_VERSION
    assert snapshot["runtime_state_schema_version"] == AGENT_RUNTIME_STATE_SCHEMA_VERSION


def test_legacy_run_store_payload_migrates_to_current_schema():
    legacy = {
        "session_latest": {"session-1": "run-1"},
        "runs": [{
            "run_id": "run-1",
            "session_id": "session-1",
            "response": {"status": "waiting_client"},
            "runtime_state": {"status": "waiting_client", "context": {}},
        }],
    }

    migrated = AgentRunStoreMixin._migrate_store_payload(legacy)

    assert migrated["schema_version"] == AGENT_RUN_STORE_SCHEMA_VERSION
    assert migrated["serialization_version"] == AGENT_RUN_STORE_SERIALIZATION_VERSION
    assert migrated["runs"][0]["schema_version"] == AGENT_RUN_STORE_SCHEMA_VERSION
    assert migrated["runs"][0]["runtime_state_schema_version"] == AGENT_RUNTIME_STATE_SCHEMA_VERSION


def test_run_store_loads_legacy_waiting_run_without_losing_pending_state(tmp_path):
    store = Store(tmp_path / "runs.json")
    legacy = {
        "session_latest": {"session-1": "run-1"},
        "runs": [{
            "run_id": "run-1",
            "session_id": "session-1",
            "client_id": "client-1",
            "response": {"status": "waiting_client"},
            "runtime_state": {
                "status": "waiting_client",
                "context": {"pending_client_execution": {"execution_id": "exec-1"}},
            },
        }],
    }
    store._write_store_payload(legacy)

    store._load_store()

    restored = store.runs["run-1"]
    assert restored["stored_response"]["status"] == "waiting_client"
    assert restored["runtime_state"]["context"]["pending_client_execution"]["execution_id"] == "exec-1"


def test_run_store_rejects_unknown_future_schema():
    with pytest.raises(ValueError, match="Unsupported Run Store schema version"):
        AgentRunStoreMixin._migrate_store_payload({"schema_version": 999, "runs": []})


def test_run_snapshot_keeps_execution_state_but_excludes_conversation_context():
    store = Store("unused")
    store.runs["run-1"] = {
        "run_id": "run-1",
        "session_id": "session-1",
        "client_id": "client-1",
        "runtime": None,
        "runtime_state": {
            "status": "waiting_client",
            "context": {
                "run_id": "run-1",
                "current_plan": {"plan_id": "plan-1"},
                "pending_client_execution": {"execution_id": "exec-1"},
                "conversation_history": [{"role": "user", "content": "hello"}],
                "session_summary": {"summary_id": "summary-1"},
                "relevant_memories": [{"memory_id": "memory-1"}],
                "available_skills": [{"id": "skill.demo"}],
                "mcp_registry": {"transport": object()},
            },
        },
    }

    snapshot = store._build_snapshot(store.runs["run-1"])
    context = snapshot["runtime_state"]["context"]

    assert context["current_plan"] == {"plan_id": "plan-1"}
    assert context["pending_client_execution"]["execution_id"] == "exec-1"
    assert context["run_id"] == "run-1"
    assert context["conversation_history"][0]["content"] == "hello"
    assert "session_summary" not in context
    assert "relevant_memories" not in context
    assert "available_skills" not in context
    assert "mcp_registry" not in context


def test_run_snapshot_omits_nested_credentials():
    store = Store("unused")
    state = {
        "status": "waiting_client",
        "context": {
            "run_id": "run-1",
            "tool_result": {
                "access_token": "access-secret",
                "nested": {
                    "refresh_token": "refresh-secret",
                    "api_key": "api-secret",
                    "password": "password-secret",
                    "secret_key": "secret-key-value",
                    "safe_value": "visible",
                },
            },
            "raw_text": "Authorization: Bearer inline-secret and api_key=second-secret",
            "history": [{"content": "ordinary result"}],
        },
    }

    sanitized = store._sanitize_runtime_state(state)
    serialized = json.dumps(sanitized)

    assert "access-secret" not in serialized
    assert "refresh-secret" not in serialized
    assert "api-secret" not in serialized
    assert "password-secret" not in serialized
    assert "secret-key-value" not in serialized
    assert "inline-secret" not in serialized
    assert "second-secret" not in serialized
    assert sanitized["context"]["tool_result"]["nested"]["safe_value"] == "visible"


def test_terminal_run_snapshot_keeps_result_reference_without_copying_conversation_payload():
    store = Store("unused")
    store.runs["run-1"] = {
        "run_id": "run-1",
        "session_id": "session-1",
        "client_id": "client-1",
        "final_message_id": "message-1",
        "runtime": None,
        "runtime_state": {
            "status": "completed",
            "current_agent": "qa",
            "iteration_count": 3,
            "max_iterations": 10,
            "context": {"task_results": [{"content": "internal"}]},
            "private_contexts": {"qa": {"secret": "private"}},
            "history": [{"agent": "qa", "data": {"content": "large"}}],
            "final_result": "user-visible final answer",
        },
    }

    snapshot = store._build_snapshot(store.runs["run-1"])
    state = snapshot["runtime_state"]

    assert snapshot["final_message_id"] == "message-1"
    assert state["final_result_available"] is True
    assert "final_result" not in state
    assert "history" not in state
    assert "private_contexts" not in state
    assert state["context"] == {}


def test_waiting_run_snapshot_preserves_only_recovery_context():
    store = Store("unused")
    store.runs["run-1"] = {
        "run_id": "run-1",
        "session_id": "session-1",
        "client_id": "client-1",
        "runtime": None,
        "runtime_state": {
            "status": "waiting_client",
            "context": {
                "run_id": "run-1",
                "pending_client_execution": {"execution_id": "exec-1"},
                "conversation_history": [{"role": "user", "content": "hello"}],
            },
            "private_contexts": {"task_mcp": {"resume_state": "opaque"}},
            "history": [{"agent": "task_mcp", "data": "large"}],
        },
    }

    snapshot = store._build_snapshot(store.runs["run-1"])
    state = snapshot["runtime_state"]

    assert state["context"]["pending_client_execution"]["execution_id"] == "exec-1"
    assert state["private_contexts"] == {"task_mcp": {"resume_state": "opaque"}}
    assert "history" not in state
    assert state["context"]["conversation_history"][0]["content"] == "hello"


def test_expired_pending_run_is_failed_during_store_recovery():
    state = {
        "status": "waiting_client",
        "context": {
            "pending_client_execution": {
                "execution_id": "exec-1",
                "expires_at": time.time() - 1,
            },
        },
        "private_contexts": {"task_mcp": {"resume": "state"}},
    }

    restored = AgentRunStoreMixin._normalize_runtime_state(state)

    assert restored["status"] == "failed"
    assert restored["error_message"] == "Pending operation expired before Run recovery"
    assert "pending_client_execution" not in restored["context"]
    assert restored["private_contexts"] == {}


def test_malformed_run_record_does_not_abort_restoring_other_records():
    store = Store("unused")
    store._restore_run_records([
        {
            "run_id": "broken",
            "session_id": "session-broken",
            "schema_version": AGENT_RUN_STORE_SCHEMA_VERSION,
            "runtime_state_schema_version": AGENT_RUNTIME_STATE_SCHEMA_VERSION,
            "runtime_state": {"status": "waiting_client", "context": []},
        },
        {
            "run_id": "valid",
            "session_id": "session-valid",
            "schema_version": AGENT_RUN_STORE_SCHEMA_VERSION,
            "runtime_state_schema_version": AGENT_RUNTIME_STATE_SCHEMA_VERSION,
            "runtime_state": {"status": "waiting_client", "context": {
                "pending_client_execution": {"execution_id": "exec-valid"},
            }},
        },
    ])

    assert store.runs["broken"]["runtime_state"] is None
    assert store.runs["broken"]["stored_response"]["status"] == "failed"
    assert store.runs["valid"]["runtime_state"]["status"] == "waiting_client"


def test_unsupported_runtime_snapshot_version_fails_closed_without_dropping_run():
    store = Store("unused")
    record = store._restore_run_record({
        "run_id": "run-1",
        "session_id": "session-1",
        "schema_version": AGENT_RUN_STORE_SCHEMA_VERSION,
        "runtime_state_schema_version": AGENT_RUNTIME_STATE_SCHEMA_VERSION + 1,
        "runtime_state": {"status": "waiting_client", "context": {
            "pending_client_execution": {"execution_id": "exec-1"},
        }},
    })

    assert record is not None
    assert record["runtime_state"] is None
    assert record["stored_response"]["status"] == "failed"


def test_recovery_failure_response_survives_run_store_roundtrip(tmp_path):
    store = Store(tmp_path / "runs.json")
    store.runs["run-1"] = {
        "run_id": "run-1",
        "session_id": "session-1",
        "client_id": "client-1",
        "runtime": None,
        "runtime_state": None,
        "stored_response": {
            "run_id": "run-1",
            "session_id": "session-1",
            "status": "failed",
            "error": "Runtime reconstruction failed",
        },
    }

    store._write_store_payload(store._build_store_payload())
    restored = Store(tmp_path / "runs.json")
    restored._load_store()

    assert restored.runs["run-1"]["stored_response"]["error"] == "Runtime reconstruction failed"


def test_pending_run_without_execution_identity_fails_closed():
    restored = AgentRunStoreMixin._normalize_runtime_state({
        "status": "waiting_client",
        "context": {"pending_client_execution": {"task": "run local action"}},
    })

    assert restored["status"] == "failed"
    assert restored["error_message"] == "Pending recovery payload is invalid"
    assert "pending_client_execution" not in restored["context"]


def test_run_store_restores_human_and_client_pending_tasks_together():
    expiry = time.time() + 60
    state = {
        "status": "running",
        "context": {
            "pending_human_tool": {"pending_id": "human-1", "expires_at": expiry},
            "pending_client_execution": {
                "pending_id": "client-1",
                "execution_id": "client-1",
                "expires_at": expiry,
            },
            "pending_tasks": [
                {"pending_id": "human-1", "kind": "tool_approval"},
                {"pending_id": "client-1", "kind": "client_execution_required"},
            ],
        },
    }

    restored = AgentRunStoreMixin._normalize_runtime_state(state)

    assert restored["status"] == "waiting_human"
    assert restored["context"]["pending_human_tool"]["pending_id"] == "human-1"
    assert restored["context"]["pending_client_execution"]["execution_id"] == "client-1"
    assert len(restored["context"]["pending_tasks"]) == 2


def test_run_store_fails_closed_when_any_parallel_pending_action_expired():
    state = {
        "status": "waiting_human",
        "context": {
            "pending_human_tool": {"pending_id": "human-1", "expires_at": time.time() + 60},
            "pending_client_execution": {
                "pending_id": "client-1",
                "execution_id": "client-1",
                "expires_at": time.time() - 1,
            },
            "pending_tasks": [
                {"pending_id": "human-1"},
                {"pending_id": "client-1"},
            ],
        },
    }

    restored = AgentRunStoreMixin._normalize_runtime_state(state)

    assert restored["status"] == "failed"
    assert "pending_human_tool" not in restored["context"]
    assert "pending_client_execution" not in restored["context"]
    assert "pending_tasks" not in restored["context"]


def test_run_store_recovers_finalized_task_graph_after_restart_checkpoint():
    state = {
        "status": "running",
        "final_result": "verified final answer",
        "context": {
            "task_dag": {
                "run_id": "run-1",
                "tasks": [
                    {"task_id": "required", "status": "succeeded", "required": True},
                    {"task_id": "optional", "status": "failed", "required": False},
                ],
            },
            "orchestration_state": {"phase": "aggregating"},
        },
    }

    restored = AgentRunStoreMixin._normalize_runtime_state(state)

    assert restored["status"] == "completed"
    assert restored["final_result"] == "verified final answer"
    assert restored["context"]["orchestration_state"]["phase"] == "completed"
    assert restored["context"]["task_aggregation"]["status"] == "ready"


def test_run_store_does_not_recover_final_result_when_required_task_failed():
    state = {
        "status": "running",
        "final_result": "unverified answer",
        "context": {
            "task_dag": {
                "run_id": "run-1",
                "tasks": [
                    {"task_id": "required", "status": "failed", "required": True},
                ],
            },
        },
    }

    restored = AgentRunStoreMixin._normalize_runtime_state(state)

    assert restored["status"] == "failed"
    assert restored["error_message"] == "Interrupted by server restart"
