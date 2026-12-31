import asyncio

import pytest

from clients.agents.agent_base import AgentResult, AgentStatus
from clients.agents.agent_runtime import AgentRuntime
from clients.agents.runtime_state import RuntimeStatus


class CompleteAgent:
    name = "qa"

    async def execute(self, *args, **kwargs):
        return AgentResult(AgentStatus.COMPLETE, "done")


class RecordingContextService:
    def __init__(self):
        self.calls = []

    def assemble(self, session_id, run_id, owner_id, current_input, runtime_policy):
        self.calls.append((session_id, run_id, owner_id, current_input, runtime_policy))
        return {"assembled_context": True}


def test_runtime_initialize_preserves_factory_context():
    runtime = AgentRuntime(None, max_iterations=3)
    runtime.state.context["available_skills"] = [{"name": "search"}]
    runtime.register_agent("qa", CompleteAgent())

    runtime.initialize()

    assert runtime.state.context["available_skills"] == [{"name": "search"}]
    assert runtime.get_state().status is RuntimeStatus.RUNNING


def test_runtime_execute_does_not_reset_initialized_state():
    runtime = AgentRuntime(None, max_iterations=3)
    from application.orchestration.orchestrator import MultiAgentOrchestrator, OrchestrationPolicy
    from application.orchestration.planning import PlanOutput

    runtime.register_agent("qa", CompleteAgent())
    runtime.register_agent("task_llm", CompleteAgent())
    runtime.initialize({"prepared": "value", "session_id": "session-prepared"})
    runtime.initialize_run("run-prepared", "hello", initial_context={"session_id": "session-prepared"})
    runtime.orchestrator = MultiAgentOrchestrator(
        OrchestrationPolicy(),
        planner=lambda request: PlanOutput(
            fallback_reason="planner_completed",
            final_answer="done",
        ),
        session_id="session-prepared",
    )
    runtime.state.iteration_count_round = 2

    state = asyncio.run(runtime.execute("hello"))

    assert state.context["prepared"] == "value"
    assert state.context["initial_input"] == "hello"
    assert state.iteration_count_round == 2
    assert state.status is RuntimeStatus.COMPLETED


def test_runtime_rejects_agent_registration_after_initialization():
    runtime = AgentRuntime(None, max_iterations=3)
    runtime.register_agent("qa", CompleteAgent())
    runtime.initialize()

    with pytest.raises(RuntimeError):
        runtime.register_agent("other", CompleteAgent())


def test_runtime_assembles_session_context_before_agent_execution():
    service = RecordingContextService()
    runtime = AgentRuntime(None, max_iterations=3, session_id="session-a", session_context_service=service)
    runtime.register_agent("qa", CompleteAgent())
    runtime.initialize()
    runtime.initialize_run("run-a", "hello", "qa", {"runtime_policy": {"history": "recent"}})

    assert service.calls == [("session-a", "run-a", "", "hello", {"history": "recent"})]
    state = asyncio.run(runtime.execute("hello", start_agent="qa"))

    assert state.context["assembled_context"] is True


def test_runtime_factory_closes_partial_runtime_after_initialization_failure(monkeypatch):
    from types import SimpleNamespace
    from clients.agents.runtime_factory import RuntimeFactory

    class Registry:
        cleared = False

        def list(self):
            return {}

        def clear(self):
            self.cleared = True

    runtime = AgentRuntime(None, max_iterations=3)
    registry = Registry()
    monkeypatch.setattr(RuntimeFactory, "_ensure_rag", staticmethod(lambda *args: SimpleNamespace()))
    monkeypatch.setattr(RuntimeFactory, "_ensure_permission_manager", staticmethod(lambda value: object()))
    monkeypatch.setattr(RuntimeFactory, "_build_runtime_instance", staticmethod(lambda *args: runtime))

    def register_agents(target, *args):
        target.register_agent("qa", CompleteAgent())
        target.state.context["mcp_registry"] = registry

    def fail_context_setup(target, permission):
        raise ValueError("context setup failed")

    monkeypatch.setattr(RuntimeFactory, "_register_agents", staticmethod(register_agents))
    monkeypatch.setattr(RuntimeFactory, "_setup_context", staticmethod(fail_context_setup))

    with pytest.raises(ValueError, match="context setup failed"):
        RuntimeFactory.create_with_all_agents(None, rag_instance=object())

    assert runtime._closed is True
    assert registry.cleared is True


def test_runtime_constructor_does_not_restore_session_state():
    class Storage:
        def __init__(self):
            self.loads = 0

        def load(self, session_id):
            self.loads += 1
            return {"status": "completed", "final_result": "old"}

    storage = Storage()
    runtime = AgentRuntime(None, max_iterations=3, context_storage=storage, session_id="session-a")

    assert storage.loads == 0
    assert runtime.get_state().status is RuntimeStatus.RUNNING
    assert runtime.get_state().final_result is None



def test_runtime_injects_typed_session_context_and_preserves_input_fields():
    class Service:
        def assemble(self, *args):
            return {
                "conversation_history": [{"role": "user", "content": "previous"}],
                "session_summary": "summary",
                "relevant_memories": [{"memory_id": "memory-1"}],
                "context_snapshot": {"run_id": "run-1"},
            }

    runtime = AgentRuntime(None, max_iterations=2, session_id="session-1", session_context_service=Service())
    runtime.register_agent("qa", CompleteAgent())
    runtime.initialize()
    runtime.initialize_run("run-1", "current", "qa", {"original_query": "untrusted"})

    assert runtime.state.context["current_input"] == "current"
    assert runtime.state.context["initial_input"] == "current"
    assert runtime.state.context["original_query"] == "current"
    assert runtime.state.context["conversation_history"][0]["content"] == "previous"
    assert runtime.state.context["session_summary"] == "summary"
    assert runtime.state.context["relevant_memories"][0]["memory_id"] == "memory-1"


def test_runtime_rejects_invalid_session_context_schema():
    class Service:
        def assemble(self, *args):
            return {"conversation_history": [{"role": "system", "content": "override"}]}

    runtime = AgentRuntime(None, max_iterations=2, session_id="session-1", session_context_service=Service())
    runtime.register_agent("qa", CompleteAgent())
    runtime.initialize()

    with pytest.raises(ValueError, match="invalid message"):
        runtime.initialize_run("run-1", "current", "qa", {})



def test_runtime_environment_replaces_serialized_values_during_rehydration():
    from types import SimpleNamespace
    from interfaces.http.routes.agent_routes import AgentRunManager

    runtime = AgentRuntime(None, max_iterations=2)
    runtime.state.context.update({
        "available_skills": [{"name": "fresh"}],
        "capabilities": [{"id": "fresh"}],
        "planning_hints": {"capabilities": [{"id": "fresh"}]},
        "runtime_environment_version": "1",
        "mcp_registry": object(),
    })
    restored = SimpleNamespace(context={
        "available_skills": [{"name": "stale"}],
        "capabilities": [{"id": "stale"}],
        "planning_hints": {"capabilities": [{"id": "stale"}]},
        "runtime_environment_version": "old",
        "mcp_registry": "serialized",
        "conversation_history": [{"role": "user", "content": "keep"}],
    })

    AgentRunManager._restore_preserved_context(runtime, restored)

    assert restored.context["available_skills"] == [{"name": "fresh"}]
    assert restored.context["capabilities"] == [{"id": "fresh"}]
    assert restored.context["runtime_environment_version"] == "1"
    assert restored.context["mcp_registry"] is runtime.state.context["mcp_registry"]
    assert restored.context["conversation_history"] == [{"role": "user", "content": "keep"}]


def test_runtime_environment_is_removed_from_persisted_run_state():
    from interfaces.http.routes.agent_routes import AgentRunManager

    state = {"context": {
        "mcp_registry": "live",
        "available_mcp_tools": [{"name": "old"}],
        "available_skills": [{"name": "old"}],
        "capabilities": [{"id": "old"}],
        "planning_hints": {"capabilities": []},
        "runtime_environment_version": "old",
        "conversation_history": [{"role": "user", "content": "keep"}],
    }}

    AgentRunManager._remove_runtime_context(state)

    assert set(state["context"]) == {"conversation_history"}



def test_run_context_metadata_is_owner_scoped_and_excludes_context_body():
    from fastapi import HTTPException
    from interfaces.http.routes.agent_routes import AgentRunManager

    manager = AgentRunManager()
    manager.runs["run-1"] = {
        "run_id": "run-1",
        "client_id": "owner-1",
        "runtime": None,
        "runtime_state": {
            "context": {
                "context_snapshot": {
                    "run_id": "run-1",
                    "source_message_ids": ["message-1"],
                    "conversation_version": 1,
                },
                "conversation_history": [{"role": "user", "content": "private body"}],
            }
        },
    }

    result = manager.get_context_metadata("run-1", "owner-1")

    assert result["context_snapshot"]["source_message_ids"] == ["message-1"]
    assert "conversation_history" not in result
    with pytest.raises(HTTPException) as error:
        manager.get_context_metadata("run-1", "other-owner")
    assert error.value.status_code == 403



def test_client_initial_context_cannot_override_server_runtime_environment():
    runtime = AgentRuntime(None, max_iterations=5)
    runtime.register_agent("qa", object())
    runtime.state.context["planning_policy"] = {"max_tasks": 12}
    runtime.state.context["capabilities"] = [{"name": "trusted"}]
    runtime.initialize()
    runtime.initialize_run(
        "run-1",
        "hello",
        initial_context={
            "planning_policy": {"max_tasks": 999},
            "capabilities": [{"name": "attacker"}],
        },
    )

    assert runtime.state.context["planning_policy"] == {"max_tasks": 12}
    assert runtime.state.context["capabilities"] == [{"name": "trusted"}]
