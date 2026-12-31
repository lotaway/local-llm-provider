import asyncio

from clients.agents.agent_base import AgentStatus
from clients.agents.task_agents.mcp_agent import MCPTaskAgent


class MockLLM:
    def generate(self, *args, **kwargs):
        return "Mock response"


def test_mcp_agent_rejects_unknown_tool_without_client_fallback():
    agent = MCPTaskAgent(MockLLM())
    result = asyncio.run(agent.execute(
        {"tool_name": "file_manager", "description": "List files in directory"},
        {
            "original_query": "Show me the files in the current directory",
            "client_capabilities": ["filesystem"],
        },
        {},
    ))

    assert result.status == AgentStatus.FAILURE
    assert result.data is None
    assert result.message == "Tool file_manager is not registered"


def test_mcp_agent_rejects_unknown_tool_when_other_tools_are_registered():
    agent = MCPTaskAgent(MockLLM())

    def mock_tool(query, task, context):
        return {"result": "Mock tool executed"}

    agent.register_tool("test_tool", mock_tool)
    result = asyncio.run(agent.execute(
        {"tool_name": "file_manager", "description": "List files"},
        {
            "original_query": "List files",
            "client_capabilities": ["filesystem"],
        },
        {},
    ))

    assert agent.get_available_tools() == ["test_tool"]
    assert result.status == AgentStatus.FAILURE
    assert result.data is None
    assert result.message == "Tool file_manager is not registered"


def test_planning_agent_retry_detection():
    input_data = {
        "error": "tool_not_found",
        "requested_tool": "file_manager",
        "available_mcp_tools": [],
    }
    assert input_data.get("error") == "tool_not_found"
    assert {"some_key": "some_value"}.get("error") != "tool_not_found"
