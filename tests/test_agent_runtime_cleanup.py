import asyncio

from clients.agents.agent_runtime import AgentRuntime
from interfaces.http.routes.agent_routes import AgentRunManager


def test_runtime_close_attempts_skill_cleanup_after_mcp_failure():
    class BrokenRegistry:
        def close(self):
            raise RuntimeError("MCP close failed")

    class SkillRegistry:
        def __init__(self):
            self.closed = False

        def close(self):
            self.closed = True

    runtime = AgentRuntime(None, max_iterations=3)
    skills = SkillRegistry()
    runtime.state.context["mcp_registry"] = BrokenRegistry()
    runtime.skill_registry = skills

    runtime.close()

    assert skills.closed is True
    assert runtime._closed is True


def test_runtime_aclose_attempts_skill_cleanup_after_mcp_failure():
    class BrokenRegistry:
        async def aclose(self):
            raise RuntimeError("MCP close failed")

    class SkillRegistry:
        def __init__(self):
            self.closed = False

        async def aclose(self):
            self.closed = True

    runtime = AgentRuntime(None, max_iterations=3)
    skills = SkillRegistry()
    runtime.state.context["mcp_registry"] = BrokenRegistry()
    runtime.skill_registry = skills

    asyncio.run(runtime.aclose())

    assert skills.closed is True
    assert runtime._closed is True


def test_run_manager_shutdown_awaits_runtime_cleanup():
    class Runtime:
        def __init__(self):
            self.closed = False

        async def aclose(self):
            await asyncio.sleep(0)
            self.closed = True

    manager = object.__new__(AgentRunManager)
    runtime = Runtime()
    manager.tasks = {}
    manager.runs = {"run-1": {"runtime": runtime}}
    manager._memory_worker_task = None
    manager._save_store = lambda: None

    class Storage:
        def __init__(self):
            self.closed = False

        def close(self):
            self.closed = True

    storage = Storage()
    manager._shared_context_storage = storage

    asyncio.run(manager.shutdown())

    assert runtime.closed is True
    assert storage.closed is True
    assert manager._shared_context_storage is None


def test_runtime_context_storage_is_run_scoped_and_excludes_conversation_data():
    from clients.agents.context_storage import MemoryContextStorage

    storage = MemoryContextStorage()
    runtime = AgentRuntime(
        None,
        max_iterations=3,
        context_storage=storage,
        session_id="session-1",
    )
    runtime.state.context.update({
        "run_id": "run-1",
        "current_plan": {"plan_id": "plan-1"},
        "conversation_history": [{"role": "user", "content": "hello"}],
        "session_summary": {"summary": "conversation"},
        "relevant_memories": [{"content": "memory"}],
        "access_token": "secret-token",
        "tool_results": [{"content": "ordinary result"}],
        "mcp_registry": object(),
    })

    runtime._save_current_state()

    assert "conversation_history" in runtime.state.context
    assert "session_summary" in runtime.state.context
    assert "relevant_memories" in runtime.state.context
    assert storage.exists("run-1") is True
    assert storage.exists("session-1") is False
    snapshot = storage.load("run-1")
    context = snapshot["context"]
    assert snapshot["run_id"] == "run-1"
    assert snapshot["session_id"] == "session-1"
    assert context["current_plan"] == {"plan_id": "plan-1"}
    assert context["tool_results"] == [{"content": "ordinary result"}]
    assert "conversation_history" not in context
    assert "session_summary" not in context
    assert "relevant_memories" not in context
    assert "access_token" not in context
    assert "mcp_registry" not in context


def test_memory_context_storage_returns_independent_snapshots():
    from clients.agents.context_storage import MemoryContextStorage

    storage = MemoryContextStorage()
    original = {"context": {"items": [1]}}
    storage.save("run-1", original)
    original["context"]["items"].append(2)

    loaded = storage.load("run-1")
    loaded["context"]["items"].append(3)

    assert storage.load("run-1") == {"context": {"items": [1]}}


def test_memory_context_storage_preserves_empty_snapshots():
    from clients.agents.context_storage import MemoryContextStorage

    storage = MemoryContextStorage()
    storage.save("run-empty", {})

    assert storage.exists("run-empty") is True
    assert storage.load("run-empty") == {}


def test_session_deletion_cancels_and_removes_only_owner_runs():
    from interfaces.http.routes.agent_routes import AgentRunManager

    class Runtime:
        def __init__(self):
            self.closed = False

        async def aclose(self):
            self.closed = True

    class Storage:
        def __init__(self):
            self.deleted = []

        def delete(self, run_id):
            self.deleted.append(run_id)
            return True

    manager = object.__new__(AgentRunManager)
    first_runtime = Runtime()
    foreign_runtime = Runtime()
    manager.runs = {
        "run-1": {"run_id": "run-1", "session_id": "session-1", "client_id": "owner-a", "runtime": first_runtime},
        "run-2": {"run_id": "run-2", "session_id": "session-1", "client_id": "owner-b", "runtime": foreign_runtime},
    }
    manager.tasks = {}
    manager.locks = {"run-1": asyncio.Lock(), "run-2": asyncio.Lock()}
    manager.session_latest = {"session-1": "run-1"}
    manager.store_enabled = True
    manager._save_store = lambda: True
    storage = Storage()
    manager._shared_context_storage = storage

    removed = asyncio.run(manager.delete_session_runs("session-1", "owner-a"))

    assert removed == ["run-1"]
    assert first_runtime.closed is True
    assert foreign_runtime.closed is False
    assert set(manager.runs) == {"run-2"}
    assert storage.deleted == ["run-1"]
    assert "session-1" not in manager.session_latest


def test_terminal_runtime_cancellation_still_drains_orchestration_and_clears_pending():
    from clients.agents.runtime_state import RuntimeStatus

    runtime = AgentRuntime(None, max_iterations=3)
    runtime.state.status = RuntimeStatus.FAILED
    runtime.state.error_message = "orchestration_error"
    runtime.state.context.update({
        "pending_human_tool": {"pending_id": "human-1"},
        "pending_client_execution": {"execution_id": "client-1"},
        "pending_tasks": [{"pending_id": "human-1"}],
        "orchestration_pending_tasks": [{"pending_id": "human-1"}],
        "orchestration_waiting_task_ids": ["task-1"],
        "task_pending_records": [{"pending_id": "human-1"}],
    })
    calls = []

    async def cancel_orchestration(reason):
        calls.append(reason)

    runtime._has_pending_orchestration = lambda: True
    runtime._cancel_active_orchestration = cancel_orchestration

    state = asyncio.run(runtime.cancel("host_cancelled"))

    assert calls == ["host_cancelled"]
    assert state.status == RuntimeStatus.FAILED
    assert state.error_message == "orchestration_error"
    assert state.context["pending_tasks"] == []
    assert state.context["orchestration_pending_tasks"] == []
    assert state.context["orchestration_waiting_task_ids"] == []
    assert state.context["task_pending_records"] == []
    assert "pending_human_tool" not in state.context
    assert "pending_client_execution" not in state.context
