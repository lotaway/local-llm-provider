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

    def assemble(self, session_id, run_id, current_input, runtime_policy):
        self.calls.append((session_id, run_id, current_input, runtime_policy))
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
    runtime.register_agent("qa", CompleteAgent())
    runtime.initialize({"prepared": "value"})
    runtime.state.iteration_count_round = 2

    state = asyncio.run(runtime.execute("hello", start_agent="qa"))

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

    state = asyncio.run(runtime.execute(
        "hello", start_agent="qa",
        initial_context={"run_id": "run-a", "runtime_policy": {"history": "recent"}},
    ))

    assert service.calls == [("session-a", "run-a", "hello", {"history": "recent"})]
    assert state.context["assembled_context"] is True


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
