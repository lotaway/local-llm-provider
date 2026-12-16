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

    asyncio.run(manager.shutdown())

    assert runtime.closed is True
