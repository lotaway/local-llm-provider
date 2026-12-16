import asyncio

from clients.agents.agent_base import AgentStatus
from clients.agents.callable_tool_agent import CallableToolAgent
from clients.agents.task_agents.mcp_agent import MCPTaskAgent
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


def test_tool_call_quota_blocks_execution_before_side_effect(monkeypatch):
    monkeypatch.setenv("MAX_TOOL_CALLS_PER_RUN", "1")
    agent = MCPTaskAgent(None)
    calls = []

    def invoke(query, task, context):
        calls.append(task)
        return {"ok": True}

    agent.register_tool(
        "server.write",
        invoke,
        "mcp.server.write",
        safety_level="LOW",
        effect="read",
        transport="mcp",
        provider="server",
    )
    context = {"tool_call_count": 1}

    result = asyncio.run(agent.execute(
        {"tool_name": "server.write", "arguments": {}},
        context,
    ))

    assert result.status == AgentStatus.FAILURE
    assert result.message == "tool_call_budget_exhausted"
    assert calls == []


def test_tool_call_quota_counts_only_executed_calls(monkeypatch):
    monkeypatch.setenv("MAX_TOOL_CALLS_PER_RUN", "2")
    agent = MCPTaskAgent(None)
    agent.register_tool(
        "server.read",
        lambda query, task, context: {"ok": True},
        "mcp.server.read",
        safety_level="LOW",
        effect="read",
        transport="mcp",
        provider="server",
    )
    context = {}

    first = asyncio.run(agent.execute({"tool_name": "server.read", "arguments": {}}, context))
    second = asyncio.run(agent.execute({"tool_name": "server.read", "arguments": {}}, context))
    third = asyncio.run(agent.execute({"tool_name": "server.read", "arguments": {}}, context))

    assert first.status == AgentStatus.SUCCESS
    assert second.status == AgentStatus.SUCCESS
    assert third.status == AgentStatus.FAILURE
    assert context["tool_call_count"] == 2


def test_tool_call_metrics_log_only_run_identity_and_execution_metadata(caplog):
    agent = CallableToolAgent(None, name="task_mcp")
    agent.register_tool(
        "search",
        lambda query, task, context: {"ok": True},
        "mcp.search",
        effect="read",
        transport="mcp",
        provider="server",
    )

    with caplog.at_level("INFO", logger="clients.agents.callable_tool_agent"):
        result = asyncio.run(agent.execute(
            {"tool_name": "search", "description": "private query", "arguments": {"query": "private query"}},
            {"run_id": "run-1", "original_query": "private query"},
        ))

    record = next(record for record in caplog.records if record.message == "agent_tool_call_completed")

    assert result.status == AgentStatus.SUCCESS
    assert record.run_id == "run-1"
    assert record.tool_name == "search"
    assert record.transport == "mcp"
    assert record.latency_ms >= 0
    assert "private query" not in record.getMessage()
    assert "private query" not in str(record.__dict__)
