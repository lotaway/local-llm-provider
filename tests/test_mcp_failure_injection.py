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

    class CompleteAgent:
        name = "qa"

        async def execute(self, *args, **kwargs):
            return AgentResult(AgentStatus.COMPLETE, "unrelated task completed")

    monkeypatch.setattr(
        "utils.mcp_loader.load_from_env",
        lambda agent, registry: (_ for _ in ()).throw(OSError("MCP transport unavailable")),
    )
    runtime = AgentRuntime(None, max_iterations=3)
    runtime.register_agent("qa", CompleteAgent())

    RuntimeFactory._load_mcp(AvailableTools(), runtime)
    state = asyncio.run(runtime.execute("continue without MCP", start_agent="qa"))

    assert runtime.state.context["available_mcp_tools"] == []
    assert "mcp_registry" not in runtime.state.context
    assert state.status.value == "completed"
    assert state.final_result == "unrelated task completed"
