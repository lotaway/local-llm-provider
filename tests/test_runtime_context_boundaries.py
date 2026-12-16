from clients.agents.agent_runtime import AgentRuntime, RUNTIME_ENVIRONMENT_CONTEXT_KEYS
from clients.agents.runtime_state import RuntimeState
from interfaces.http.routes.agent_routes import AgentRunManager
from interfaces.http.routes.agent_run_store import AgentRunStoreMixin


def test_runtime_reset_preserves_environment_but_discards_session_context():
    runtime = AgentRuntime(None, max_iterations=2)
    registry = object()
    runtime.state.context.update({
        "mcp_registry": registry,
        "available_skills": [{"name": "search"}],
        "capabilities": [{"id": "skill.search"}],
        "planning_hints": {"capabilities": [{"id": "skill.search"}]},
        "runtime_environment_version": "1",
        "conversation_history": [{"role": "user", "content": "old"}],
        "session_summary": "old summary",
        "relevant_memories": [{"memory_id": "old-memory"}],
    })

    runtime.reset()

    assert runtime.state.context["mcp_registry"] is registry
    assert runtime.state.context["runtime_environment_version"] == "1"
    assert "conversation_history" not in runtime.state.context
    assert "session_summary" not in runtime.state.context
    assert "relevant_memories" not in runtime.state.context
    assert set(RUNTIME_ENVIRONMENT_CONTEXT_KEYS).issuperset(runtime.state.context)


def test_waiting_run_restore_replaces_stale_environment_with_fresh_runtime_values():
    runtime = AgentRuntime(None, max_iterations=2)
    fresh_registry = object()
    runtime.state.context.update({
        "mcp_registry": fresh_registry,
        "available_skills": [{"name": "fresh"}],
        "capabilities": [{"id": "fresh"}],
        "planning_hints": {"capabilities": [{"id": "fresh"}]},
        "runtime_environment_version": "2",
    })
    restored = RuntimeState()
    restored.context.update({
        "mcp_registry": "stale",
        "available_skills": [{"name": "stale"}],
        "capabilities": [{"id": "stale"}],
        "planning_hints": {"capabilities": [{"id": "stale"}]},
        "runtime_environment_version": "1",
        "conversation_history": [{"role": "user", "content": "persisted"}],
    })

    AgentRunManager._restore_preserved_context(runtime, restored)

    assert restored.context["mcp_registry"] is fresh_registry
    assert restored.context["available_skills"] == [{"name": "fresh"}]
    assert restored.context["capabilities"] == [{"id": "fresh"}]
    assert restored.context["planning_hints"] == {"capabilities": [{"id": "fresh"}]}
    assert restored.context["runtime_environment_version"] == "2"
    assert restored.context["conversation_history"][0]["content"] == "persisted"


def test_run_snapshot_removes_runtime_environment_without_removing_conversation_snapshot():
    store = object.__new__(AgentRunStoreMixin)
    state = {
        "status": "waiting_client",
        "context": {
            "pending_client_execution": {"execution_id": "exec-1"},
            "mcp_registry": {"connection": "runtime"},
            "available_skills": [{"name": "old"}],
            "capabilities": [{"id": "old"}],
            "planning_hints": {"capabilities": [{"id": "old"}]},
            "runtime_environment_version": "1",
            "conversation_history": [{"role": "user", "content": "history"}],
            "context_snapshot": {"conversation_version": 4},
        }
    }

    sanitized = store._sanitize_runtime_state(state)

    assert not set(RUNTIME_ENVIRONMENT_CONTEXT_KEYS).intersection(sanitized["context"])
    assert sanitized["context"]["conversation_history"][0]["content"] == "history"
    assert sanitized["context"]["context_snapshot"]["conversation_version"] == 4
