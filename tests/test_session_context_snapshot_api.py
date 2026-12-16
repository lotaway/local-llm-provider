import pytest
from fastapi import HTTPException

from clients.agents.runtime_state import RuntimeState
from interfaces.http.routes.agent_routes import AgentRunManager


def build_manager(record):
    manager = object.__new__(AgentRunManager)
    manager.runs = {record["run_id"]: record}
    return manager


def test_context_metadata_is_available_to_the_run_owner_without_context_body():
    record = {
        "run_id": "run-1",
        "client_id": "owner-1",
        "runtime": None,
        "runtime_state": {
            "context": {
                "conversation_history": [{"role": "user", "content": "private text"}],
                "context_snapshot": {
                    "run_id": "run-1",
                    "conversation_version": 7,
                    "source_message_ids": ["message-1"],
                },
            }
        },
    }
    manager = build_manager(record)

    result = manager.get_context_metadata("run-1", "owner-1")

    assert result == {
        "run_id": "run-1",
        "context_snapshot": {
            "run_id": "run-1",
            "conversation_version": 7,
            "source_message_ids": ["message-1"],
        },
    }
    assert "conversation_history" not in result["context_snapshot"]


def test_context_metadata_rejects_another_run_owner():
    manager = build_manager({
        "run_id": "run-1",
        "client_id": "owner-1",
        "runtime": None,
        "runtime_state": {"context": {"context_snapshot": {"run_id": "run-1"}}},
    })

    with pytest.raises(HTTPException) as error:
        manager.get_context_metadata("run-1", "owner-2")

    assert error.value.status_code == 403


def test_context_metadata_is_read_from_live_runtime():
    class Runtime:
        def get_state(self):
            state = RuntimeState()
            state.context["context_snapshot"] = {"run_id": "run-1", "conversation_version": 3}
            return state

    manager = build_manager({
        "run_id": "run-1",
        "client_id": "owner-1",
        "runtime": Runtime(),
        "runtime_state": None,
    })

    assert manager.get_context_metadata("run-1", "owner-1")["context_snapshot"]["conversation_version"] == 3
