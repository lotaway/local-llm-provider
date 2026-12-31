import asyncio
import os
import sys
import tempfile
import yaml

from clients.agents.task_agents.mcp_agent import MCPTaskAgent
from utils.mcp_loader import MCPConnectionRegistry, load_from_env, stop_all, ConnectionStatus


class MockLLM:
    def generate(self, *args, **kwargs):
        return "ok"


def test_mcp_dead_process_not_registered():
    fd, path = tempfile.mkstemp(suffix=".yaml")
    os.close(fd)
    cfg = {
        "connections": [
            {
                "name": "dead_conn",
                "command": sys.executable,
                "args": ["-c", "import sys; sys.exit(0)"],
                "tools": ["dead_tool"],
                "safety": "HIGH",
            }
        ]
    }
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f)
    os.environ["LLP_MCP_CONNECTIONS_FILE"] = path
    llm = MockLLM()
    agent = MCPTaskAgent(llm)
    registry = MCPConnectionRegistry()
    conns = load_from_env(agent, registry)
    tools = agent.get_available_tools()
    stop_all(registry)
    assert "dead_tool" not in tools
    os.remove(path)
    return True


def test_mcp_connection_failure_does_not_block_unrelated_agent_tasks(monkeypatch):
    from clients.agents.agent_base import AgentResult, AgentStatus
    from clients.agents.agent_runtime import AgentRuntime
    from clients.agents.runtime_factory import RuntimeFactory

    class AvailableTools:
        def get_available_tools(self):
            return []

    class PlanningAgent:
        async def execute(self, input_data, context, private_context, stream_callback=None):
            return AgentResult(AgentStatus.SUCCESS, {
                "completed": False,
                "plan": [{
                    "task_id": "T1",
                    "description": "Complete an unrelated task",
                    "agent_type": "llm",
                    "dependencies": [],
                    "timeout_seconds": 60,
                    "output_schema": {"type": "string"},
                }],
            })

    class TaskLLMAgent:
        async def execute(self, input_data, context, private_context, stream_callback=None):
            return AgentResult(AgentStatus.SUCCESS, "unrelated task completed")

    monkeypatch.setattr(
        "utils.mcp_loader.load_from_env",
        lambda agent, registry: (_ for _ in ()).throw(OSError("MCP transport unavailable")),
    )
    runtime = AgentRuntime(None, max_iterations=3)
    runtime.register_agent("planning", PlanningAgent())
    runtime.register_agent("task_llm", TaskLLMAgent())
    RuntimeFactory._load_mcp(AvailableTools(), runtime)
    RuntimeFactory._setup_orchestration_policy(runtime)
    RuntimeFactory._setup_orchestration(runtime, None, None)
    runtime.initialize_run(
        "run-mcp-isolation",
        "continue without MCP",
        "orchestrator",
        {
            "session_id": "session-mcp-isolation",
            "authorized_capabilities": [],
            "capabilities": [],
            "planning_hints": {"capabilities": []},
        },
    )
    state = asyncio.run(runtime.execute("continue without MCP"))

    assert runtime.state.context["available_mcp_tools"] == []
    assert "mcp_registry" not in runtime.state.context
    assert state.status.value == "completed"
    assert "unrelated task completed" in str(state.final_result)
