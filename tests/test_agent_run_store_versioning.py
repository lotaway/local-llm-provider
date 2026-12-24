import json
import time

import pytest

from fastapi import HTTPException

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



def test_run_store_roundtrips_final_message_outbox_state():
    store = Store("unused")
    store.runs["run-outbox"] = {
        "run_id": "run-outbox",
        "session_id": "session-outbox",
        "client_id": "client-outbox",
        "runtime": None,
        "runtime_state": {"status": "completed", "final_result": "answer"},
        "final_message_pending": True,
    }

    snapshot = store._build_snapshot(store.runs["run-outbox"])
    restored = store._restore_run_record(snapshot)

    assert snapshot["final_message_pending"] is True
    assert snapshot["runtime_state"]["final_result"] == "answer"
    assert restored["final_message_pending"] is True
    assert restored["runtime_state"]["final_result"] == "answer"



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


def test_run_response_projects_only_safe_orchestration_task_summaries():
    from datetime import datetime, timezone
    from types import SimpleNamespace

    from application.orchestration.orchestrator import (
        OrchestrationPhase,
        OrchestrationRunState,
        TaskStateView,
    )
    from domain.runtime.task_dag import AgentTaskStatus
    from clients.agents.runtime_state import RuntimeStatus

    started = datetime.now(timezone.utc)
    run_state = OrchestrationRunState(
        run_id="run-1",
        session_id="session-1",
        phase=OrchestrationPhase.WAIT,
        tasks=(
            TaskStateView(
                task_id="task-1",
                agent_name="task_llm",
                status=AgentTaskStatus.WAITING_HUMAN,
                dependencies=(),
                result_ref="private://result",
                error_code="authorization_denied:secret-token",
                retry_count=0,
                pending_id="pending-secret",
                side_effect_state="none",
                started_at=started,
                finished_at=None,
            ),
        ),
    )
    state = SimpleNamespace(
        status=RuntimeStatus.WAITING_HUMAN,
        current_agent="orchestrator",
        final_result=None,
        context={"private_contexts": {"task-1": {"secret": "value"}}},
    )
    runtime = SimpleNamespace(
        orchestrator=SimpleNamespace(run_state=run_state, replan_records=()),
        get_state=lambda: state,
    )
    store = Store("unused")
    response = store._response({
        "run_id": "run-1",
        "session_id": "session-1",
        "runtime": runtime,
        "final_message_id": None,
    })

    assert response["orchestration"]["status"] == "waiting_human"
    assert response["orchestration"]["task_count"] == 1
    assert response["tasks"][0]["task_id"] == "task-1"
    assert response["tasks"][0]["agent_name"] == "task_llm"
    assert response["tasks"][0]["progress"] == 50
    assert response["tasks"][0]["error_summary"] == "authorization_denied"
    assert "result_ref" not in response["tasks"][0]
    assert "pending_id" not in response["tasks"][0]
    assert "private_contexts" not in response


def test_orchestration_projection_marks_only_expired_pending_tasks_failed():
    from datetime import datetime, timezone
    from types import SimpleNamespace

    from application.orchestration.orchestrator import (
        OrchestrationPhase,
        OrchestrationRunState,
        TaskStateView,
    )
    from domain.runtime.task_dag import AgentTaskStatus
    from clients.agents.runtime_state import RuntimeStatus

    started = datetime.now(timezone.utc)
    run_state = OrchestrationRunState(
        run_id="run-expiry",
        session_id="session-expiry",
        phase=OrchestrationPhase.WAIT,
        tasks=(
            TaskStateView(
                task_id="task-expired",
                agent_name="task_llm",
                status=AgentTaskStatus.WAITING_HUMAN,
                dependencies=(),
                result_ref=None,
                error_code=None,
                retry_count=0,
                pending_id="pending-expired",
                side_effect_state="none",
                started_at=started,
                finished_at=None,
            ),
            TaskStateView(
                task_id="task-active",
                agent_name="task_rag",
                status=AgentTaskStatus.WAITING_HUMAN,
                dependencies=(),
                result_ref=None,
                error_code=None,
                retry_count=0,
                pending_id="pending-active",
                side_effect_state="none",
                started_at=started,
                finished_at=None,
            ),
            TaskStateView(
                task_id="task-interrupted",
                agent_name="task_mcp",
                status=AgentTaskStatus.WAITING_HUMAN,
                dependencies=(),
                result_ref=None,
                error_code=None,
                retry_count=0,
                pending_id="pending-interrupted",
                side_effect_state="uncertain",
                started_at=started,
                finished_at=None,
            ),
        ),
    )
    state = SimpleNamespace(
        status=RuntimeStatus.WAITING_HUMAN,
        current_agent="orchestrator",
        final_result=None,
        context={
            "task_pending_records": [
                {
                    "pending_id": "pending-expired",
                    "status": "pending",
                    "expires_at": time.time() - 1,
                },
                {
                    "pending_id": "pending-active",
                    "status": "pending",
                    "expires_at": time.time() + 60,
                },
                {
                    "pending_id": "pending-interrupted",
                    "status": "claimed",
                    "expires_at": time.time() + 60,
                },
            ],
        },
    )
    runtime = SimpleNamespace(
        orchestrator=SimpleNamespace(run_state=run_state, replan_records=()),
        get_state=lambda: state,
    )

    response = Store("unused")._response({
        "run_id": "run-expiry",
        "session_id": "session-expiry",
        "runtime": runtime,
    })

    assert response["orchestration"]["status"] == "waiting_human"
    import json
import time

import pytest

from fastapi import HTTPException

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


def test_run_response_projects_only_safe_orchestration_task_summaries():
    from datetime import datetime, timezone
    from types import SimpleNamespace

    from application.orchestration.orchestrator import (
        OrchestrationPhase,
        OrchestrationRunState,
        TaskStateView,
    )
    from domain.runtime.task_dag import AgentTaskStatus
    from clients.agents.runtime_state import RuntimeStatus

    started = datetime.now(timezone.utc)
    run_state = OrchestrationRunState(
        run_id="run-1",
        session_id="session-1",
        phase=OrchestrationPhase.WAIT,
        tasks=(
            TaskStateView(
                task_id="task-1",
                agent_name="task_llm",
                status=AgentTaskStatus.WAITING_HUMAN,
                dependencies=(),
                result_ref="private://result",
                error_code="authorization_denied:secret-token",
                retry_count=0,
                pending_id="pending-secret",
                side_effect_state="none",
                started_at=started,
                finished_at=None,
            ),
        ),
    )
    state = SimpleNamespace(
        status=RuntimeStatus.WAITING_HUMAN,
        current_agent="orchestrator",
        final_result=None,
        context={"private_contexts": {"task-1": {"secret": "value"}}},
    )
    runtime = SimpleNamespace(
        orchestrator=SimpleNamespace(run_state=run_state, replan_records=()),
        get_state=lambda: state,
    )
    store = Store("unused")
    response = store._response({
        "run_id": "run-1",
        "session_id": "session-1",
        "runtime": runtime,
        "final_message_id": None,
    })

    assert response["orchestration"]["status"] == "waiting_human"
    assert response["orchestration"]["task_count"] == 1
    assert response["tasks"][0]["task_id"] == "task-1"
    assert response["tasks"][0]["agent_name"] == "task_llm"
    assert response["tasks"][0]["progress"] == 50
    assert response["tasks"][0]["error_summary"] == "authorization_denied"
    assert "result_ref" not in response["tasks"][0]
    assert "pending_id" not in response["tasks"][0]
    assert "private_contexts" not in response


def test_orchestration_projection_marks_only_expired_pending_tasks_failed():
    from datetime import datetime, timezone
    from types import SimpleNamespace

    from application.orchestration.orchestrator import (
        OrchestrationPhase,
        OrchestrationRunState,
        TaskStateView,
    )
    from domain.runtime.task_dag import AgentTaskStatus
    from clients.agents.runtime_state import RuntimeStatus

    started = datetime.now(timezone.utc)
    run_state = OrchestrationRunState(
        run_id="run-expiry",
        session_id="session-expiry",
        phase=OrchestrationPhase.WAIT,
        tasks=(
            TaskStateView(
                task_id="task-expired",
                agent_name="task_llm",
                status=AgentTaskStatus.WAITING_HUMAN,
                dependencies=(),
                result_ref=None,
                error_code=None,
                retry_count=0,
                pending_id="pending-expired",
                side_effect_state="none",
                started_at=started,
                finished_at=None,
            ),
            TaskStateView(
                task_id="task-active",
                agent_name="task_rag",
                status=AgentTaskStatus.WAITING_HUMAN,
                dependencies=(),
                result_ref=None,
                error_code=None,
                retry_count=0,
                pending_id="pending-active",
                side_effect_state="none",
                started_at=started,
                finished_at=None,
            ),
            TaskStateView(
                task_id="task-interrupted",
                agent_name="task_mcp",
                status=AgentTaskStatus.WAITING_HUMAN,
                dependencies=(),
                result_ref=None,
                error_code=None,
                retry_count=0,
                pending_id="pending-interrupted",
                side_effect_state="uncertain",
                started_at=started,
                finished_at=None,
            ),
        ),
    )
    state = SimpleNamespace(
        status=RuntimeStatus.WAITING_HUMAN,
        current_agent="orchestrator",
        final_result=None,
        context={
            "task_pending_records": [
                {
                    "pending_id": "pending-expired",
                    "status": "pending",
                    "expires_at": time.time() - 1,
                },
                {
                    "pending_id": "pending-active",
                    "status": "pending",
                    "expires_at": time.time() + 60,
                },
                {
                    "pending_id": "pending-interrupted",
                    "status": "claimed",
                    "expires_at": time.time() + 60,
                },
            ],
        },
    )
    runtime = SimpleNamespace(
        orchestrator=SimpleNamespace(run_state=run_state, replan_records=()),
        get_state=lambda: state,
    )

    response = Store("unused")._response({
        "run_id": "run-expiry",
        "session_id": "session-expiry",
        "runtime": runtime,
    })

    assert response["orchestration"]["status"] == "waiting_human"
    assert response["orchestration"]["failed_count"] == 2
    assert response["orchestration"]["waiting_human_count"] == 1
    assert response["tasks"][0]["status"] == "failed"
    assert response["tasks"][0]["error_summary"] == "pending_expired"
    assert response["tasks"][1]["status"] == "waiting_human"
    assert response["tasks"][2]["status"] == "failed"
    assert response["tasks"][2]["error_summary"] == "side_effect_uncertain"


def test_orchestration_projection_fails_run_when_all_pending_tasks_expire():
    from datetime import datetime, timezone
    from types import SimpleNamespace

    from application.orchestration.orchestrator import (
        OrchestrationPhase,
        OrchestrationRunState,
        TaskStateView,
    )
    from domain.runtime.task_dag import AgentTaskStatus
    from clients.agents.runtime_state import RuntimeStatus

    run_state = OrchestrationRunState(
        run_id="run-expiry",
        session_id="session-expiry",
        phase=OrchestrationPhase.WAIT,
        tasks=(
            TaskStateView(
                task_id="task-expired",
                agent_name="task_llm",
                status=AgentTaskStatus.WAITING_HUMAN,
                dependencies=(),
                result_ref=None,
                error_code=None,
                retry_count=0,
                pending_id="pending-expired",
                side_effect_state="none",
                started_at=datetime.now(timezone.utc),
                finished_at=None,
            ),
        ),
    )
    state = SimpleNamespace(
        status=RuntimeStatus.WAITING_HUMAN,
        current_agent="orchestrator",
        final_result=None,
        context={
            "task_pending_records": [{
                "pending_id": "pending-expired",
                "status": "pending",
                "expires_at": time.time() - 1,
            }],
        },
    )
    runtime = SimpleNamespace(
        orchestrator=SimpleNamespace(run_state=run_state, replan_records=()),
        get_state=lambda: state,
    )

    response = Store("unused")._response({
        "run_id": "run-expiry",
        "session_id": "session-expiry",
        "runtime": runtime,
    })

    assert response["status"] == "failed"
    assert response["state"]["status"] == "failed"
    assert response["state"]["error_message"] == "pending_expired"
    assert response["orchestration"]["status"] == "failed"
    assert response["orchestration"]["failed_count"] == 1
    assert response["tasks"][0]["status"] == "failed"


def test_run_store_roundtrip_preserves_safe_task_projection(tmp_path):
    store = Store(tmp_path / "runs.json")
    store.runs["run-1"] = {
        "run_id": "run-1",
        "session_id": "session-1",
        "client_id": "client-1",
        "runtime": None,
        "runtime_state": {"status": "completed", "context": {}},
        "orchestration": {
            "status": "partial_success",
            "phase": "complete",
            "task_count": 2,
            "completed_count": 1,
            "failed_count": 1,
            "skipped_count": 0,
            "waiting_human_count": 0,
            "waiting_client_count": 0,
            "replan_count": 1,
        },
        "tasks": [{
            "task_id": "task-1",
            "agent_name": "task_llm",
            "status": "succeeded",
            "progress": 100,
            "started_at": None,
            "finished_at": None,
            "error_summary": "",
        }],
        "stored_response": {"status": "completed"},
    }

    payload = store._build_store_payload()
    restored = store._restore_run_record(payload["runs"][0])

    assert restored["orchestration"]["status"] == "partial_success"
    assert restored["tasks"][0]["task_id"] == "task-1"
    assert restored["tasks"][0]["progress"] == 100


def test_recovered_run_projection_marks_expired_pending_without_hiding_active_pending():
    store = Store("unused")
    record = {
        "run_id": "run-recovered",
        "session_id": "session-recovered",
        "runtime": None,
        "runtime_state": {
            "status": "waiting_human",
            "context": {
                "task_pending_records": [
                    {
                        "task_id": "task-expired",
                        "pending_id": "pending-expired",
                        "status": "pending",
                        "expires_at": time.time() - 1,
                    },
                    {
                        "task_id": "task-active",
                        "pending_id": "pending-active",
                        "status": "pending",
                        "expires_at": time.time() + 60,
                    },
                    {
                        "task_id": "task-interrupted",
                        "pending_id": "pending-interrupted",
                        "status": "expired",
                        "expires_at": time.time() + 60,
                        "task_outcome": {
                            "error": "claimed_action_interrupted",
                            "side_effect_state": "uncertain",
                        },
                    },
                ],
            },
        },
        "orchestration": {
            "status": "waiting_human",
            "phase": "wait",
            "task_count": 3,
            "completed_count": 0,
            "failed_count": 0,
            "skipped_count": 0,
            "waiting_human_count": 3,
            "waiting_client_count": 0,
            "replan_count": 0,
        },
        "tasks": [
            {
                "task_id": "task-expired",
                "agent_name": "task_llm",
                "status": "waiting_human",
                "progress": 50,
                "error_summary": "",
            },
            {
                "task_id": "task-active",
                "agent_name": "task_rag",
                "status": "waiting_human",
                "progress": 50,
                "error_summary": "",
            },
            {
                "task_id": "task-interrupted",
                "agent_name": "task_mcp",
                "status": "waiting_human",
                "progress": 50,
                "error_summary": "",
            },
        ],
    }

    response = store._response(record)

    assert response["orchestration"]["status"] == "waiting_human"
    assert response["orchestration"]["failed_count"] == 2
    assert response["orchestration"]["waiting_human_count"] == 1
    assert response["tasks"][0]["status"] == "failed"
    assert response["tasks"][0]["error_summary"] == "pending_expired"
    assert response["tasks"][1]["status"] == "waiting_human"


def test_recovered_run_with_all_expired_pending_tasks_projects_terminal_failure():
    store = Store("unused")
    expired_at = time.time() - 1
    record = store._restore_run_record({
        "run_id": "run-expired-all",
        "session_id": "session-expired-all",
        "schema_version": AGENT_RUN_STORE_SCHEMA_VERSION,
        "runtime_state_schema_version": AGENT_RUNTIME_STATE_SCHEMA_VERSION,
        "runtime_state": {
            "status": "waiting_human",
            "context": {
                "pending_human_tool": {
                    "pending_id": "pending-one",
                    "expires_at": expired_at,
                },
                "task_pending_records": [
                    {
                        "task_id": "T1",
                        "pending_id": "pending-one",
                        "status": "pending",
                        "expires_at": expired_at,
                    },
                    {
                        "task_id": "T2",
                        "pending_id": "pending-two",
                        "status": "pending",
                        "expires_at": expired_at,
                    },
                ],
            },
        },
        "orchestration": {
            "status": "waiting_human",
            "phase": "wait",
            "task_count": 2,
            "completed_count": 0,
            "failed_count": 0,
            "skipped_count": 0,
            "waiting_human_count": 2,
            "waiting_client_count": 0,
            "replan_count": 0,
        },
        "tasks": [
            {
                "task_id": "T1",
                "agent_name": "task_llm",
                "status": "waiting_human",
                "progress": 50,
                "error_summary": "",
            },
            {
                "task_id": "T2",
                "agent_name": "task_rag",
                "status": "waiting_human",
                "progress": 50,
                "error_summary": "",
            },
        ],
        "response": {"status": "waiting_human"},
    })

    response = store._response(record)

    assert response["status"] == "failed"
    assert response["state"]["status"] == "failed"
    assert response["orchestration"]["status"] == "failed"
    assert response["orchestration"]["failed_count"] == 2
    assert response["orchestration"]["waiting_human_count"] == 0
    assert [task["status"] for task in response["tasks"]] == ["failed", "failed"]
    assert [task["error_summary"] for task in response["tasks"]] == [
        "pending_expired",
        "pending_expired",
    ]


def test_run_store_roundtrip_preserves_bounded_event_history(tmp_path):
    store = Store(tmp_path / "runs.json")
    store.runs["run-1"] = {
        "run_id": "run-1",
        "session_id": "session-1",
        "client_id": "client-1",
        "runtime": None,
        "runtime_state": {"status": "completed", "context": {}},
        "events": [{
            "event_id": "event-1",
            "event_type": "task_completed",
            "run_id": "run-1",
            "session_id": "session-1",
            "task_id": "task-1",
            "agent_name": "task_llm",
            "timestamp": 1.0,
            "status": "succeeded",
            "error_code": None,
            "metadata": {},
        }],
        "stored_response": {"status": "completed"},
    }

    payload = store._build_store_payload()
    restored = store._restore_run_record(payload["runs"][0])

    assert restored["events"][0]["event_id"] == "event-1"
    assert restored["events"][0]["event_type"] == "task_completed"



def test_terminal_run_snapshot_preserves_uncommitted_final_result_for_retry():
    store = Store("unused")
    store.runs["run-1"] = {
        "run_id": "run-1",
        "session_id": "session-1",
        "client_id": "client-1",
        "runtime": None,
        "runtime_state": {
            "status": "completed",
            "context": {},
            "final_result": "final answer",
        },
    }

    snapshot = store._build_snapshot(store.runs["run-1"])

    assert snapshot["final_message_id"] is None
    assert snapshot["runtime_state"]["final_result"] == "final answer"
    assert snapshot["runtime_state"]["final_result_available"] is True


def test_terminal_run_snapshot_drops_uncommitted_final_result_over_message_limit(monkeypatch):
    monkeypatch.setenv("CONVERSATION_MESSAGE_MAX_BYTES", "4")
    store = Store("unused")
    store.runs["run-1"] = {
        "run_id": "run-1",
        "session_id": "session-1",
        "client_id": "client-1",
        "runtime": None,
        "runtime_state": {
            "status": "completed",
            "context": {},
            "final_result": "final answer",
        },
    }

    snapshot = store._build_snapshot(store.runs["run-1"])

    assert snapshot["runtime_state"]["final_result_available"] is True
    assert "final_result" not in snapshot["runtime_state"]


class SharedStore:
    def __init__(self, records=None):
        self.records = records or {}

    def get(self, run_id):
        return self.records.get(run_id)


def _redis_store(store, records):
    store.run_store_backend = "redis"
    store._store_versions = {}
    store.shared_run_store = SharedStore(records)


def test_shared_run_refresh_loads_newer_waiting_snapshot():
    store = Store("unused")
    snapshot = store._snapshot_record({
        "run_id": "run-1",
        "session_id": "session-1",
        "client_id": "client-1",
        "runtime": None,
        "runtime_state": {
            "status": "waiting_client",
            "context": {
                "pending_client_execution": {"execution_id": "exec-1"},
            },
        },
        "stored_response": {
            "run_id": "run-1",
            "session_id": "session-1",
            "status": "waiting_client",
        },
    })
    _redis_store(store, {"run-1": (2, snapshot)})

    restored = store._refresh_shared_run_record("run-1")

    assert restored["stored_response"]["status"] == "waiting_client"
    assert restored["runtime_state"]["context"]["pending_client_execution"]["execution_id"] == "exec-1"
    assert store._store_versions["run-1"] == 2


def test_shared_run_refresh_rejects_remote_running_run():
    store = Store("unused")
    snapshot = {
        "run_id": "run-1",
        "session_id": "session-1",
        "stored_response": {
            "run_id": "run-1",
            "session_id": "session-1",
            "status": "running",
        },
        "runtime_state": {"status": "running", "context": {}},
    }
    _redis_store(store, {"run-1": (1, snapshot)})

    with pytest.raises(HTTPException) as error:
        store._refresh_shared_run_record("run-1")

    assert error.value.status_code == 409


def test_shared_run_refresh_rejects_stale_update_over_local_active_run():
    store = Store("unused")
    store.runs["run-1"] = {
        "run_id": "run-1",
        "session_id": "session-1",
        "stored_response": {"run_id": "run-1", "session_id": "session-1", "status": "running"},
        "runtime_state": {"status": "running", "context": {}},
    }
    snapshot = {
        "run_id": "run-1",
        "session_id": "session-1",
        "stored_response": {
            "run_id": "run-1",
            "session_id": "session-1",
            "status": "running",
        },
        "runtime_state": {"status": "running", "context": {}},
    }
    _redis_store(store, {"run-1": (2, snapshot)})
    store._store_versions["run-1"] = 1

    with pytest.raises(HTTPException) as error:
        store._refresh_shared_run_record("run-1")

    assert error.value.status_code == 409


def test_shared_session_latest_refreshes_only_newer_metadata():
    store = Store("unused")
    _redis_store(store, {
        "__agent_run_store_metadata__": (
            3,
            {
                "schema_version": AGENT_RUN_STORE_SCHEMA_VERSION,
                "serialization_version": AGENT_RUN_STORE_SERIALIZATION_VERSION,
                "session_latest": {"session-1": "run-2"},
            },
        )
    })

    store._refresh_shared_session_latest()

    assert store.session_latest == {"session-1": "run-2"}
    assert store._store_versions["__agent_run_store_metadata__"] == 3


def test_session_run_deletion_uses_session_acceptance_lock():
    import asyncio
    from contextlib import asynccontextmanager

    from interfaces.http.routes.agent_routes import AgentRunManager

    manager = AgentRunManager.__new__(AgentRunManager)
    events = []

    @asynccontextmanager
    async def session_lock(session_id):
        events.append(("enter", session_id))
        try:
            yield None
        finally:
            events.append(("exit", session_id))

    async def delete_locked(session_id, owner_id):
        events.append(("delete", session_id, owner_id))
        return ["run-1"]

    manager._session_start_lock_for = session_lock
    manager._delete_session_runs_locked = delete_locked

    result = asyncio.run(manager.delete_session_runs("session-1", "owner-1"))

    assert result == ["run-1"]
    assert events == [
        ("enter", "session-1"),
        ("delete", "session-1", "owner-1"),
        ("exit", "session-1"),
    ]
