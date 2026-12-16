import asyncio

from clients.agents.agent_base import AgentStatus
from clients.agents.callable_tool_agent import CallableToolAgent
from permission_manager import Permission, PermissionManager
from schemas.permission import PermissionNames, SafetyLevel


def test_runtime_tool_execution_requires_identity_and_authorized_capability():
    calls = []
    agent = CallableToolAgent(None, name="task_mcp")
    agent.permission_manager = PermissionManager()
    agent.permission_manager.register_permission(Permission(
        name=PermissionNames.MCP_WEB_SEARCH,
        safety_level=SafetyLevel.LOW,
        description="search",
    ))
    agent.require_run_identity = True
    agent.register_tool("search", lambda **kwargs: calls.append(kwargs), PermissionNames.MCP_WEB_SEARCH, effect="read", transport="mcp")

    missing = asyncio.run(agent.execute({"tool_name": "search", "description": "search", "arguments": {}}, {}))
    denied = asyncio.run(agent.execute(
        {"tool_name": "search", "description": "search", "arguments": {}},
        {"run_id": "r1", "session_id": "s1", "owner_id": "c1", "client_id": "c1", "authorized_capabilities": []},
    ))
    allowed = asyncio.run(agent.execute(
        {"tool_name": "search", "description": "search", "arguments": {}},
        {
            "run_id": "r1",
            "session_id": "s1",
            "owner_id": "c1",
            "client_id": "c1",
            "client_role": "client",
            "authorized_capabilities": [PermissionNames.MCP_WEB_SEARCH],
        },
    ))

    assert missing.status == AgentStatus.FAILURE
    assert denied.status == AgentStatus.FAILURE
    assert allowed.status == AgentStatus.SUCCESS
    assert len(calls) == 1


def test_tool_execution_rejects_owner_client_identity_mismatch():
    agent = CallableToolAgent(None, name="task_mcp")
    agent.permission_manager = PermissionManager()
    agent.require_run_identity = True
    agent.register_tool("search", lambda **kwargs: {}, PermissionNames.MCP_WEB_SEARCH, effect="read")

    result = asyncio.run(agent.execute(
        {"tool_name": "search", "description": "search", "arguments": {}},
        {
            "run_id": "r1",
            "session_id": "s1",
            "owner_id": "owner-a",
            "client_id": "client-b",
            "client_role": "client",
            "authorized_capabilities": ["*"],
        },
    ))

    assert result.status == AgentStatus.FAILURE
    assert "owner" in result.message
