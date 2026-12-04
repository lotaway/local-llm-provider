import asyncio
import json

from clients.agents.agent_base import AgentResult, AgentStatus
from clients.agents.agent_runtime import AgentRuntime, RuntimeStatus
from clients.agents.task_agents.mcp_agent import MCPTaskAgent


class ReplayAgent:
    name = "task_mcp"

    def __init__(self):
        self.calls = []

    async def execute_approved(self, tool, task, context):
        self.calls.append((tool, task, dict(context.get("tool_arguments") or {})))
        return AgentResult(AgentStatus.SUCCESS, "done", next_agent="verification")


class FinishAgent:
    name = "verification"

    async def execute(self, *args, **kwargs):
        return AgentResult(AgentStatus.COMPLETE, "finished")


class CompleteAgent:
    name = "qa"

    async def execute(self, *args, **kwargs):
        return AgentResult(AgentStatus.COMPLETE, "finished")


def _audit_path(tmp_path, monkeypatch):
    path = tmp_path / "audit.jsonl"
    monkeypatch.setenv("LLP_AUTH_AUDIT_FILE", str(path))
    return path


def test_execute_approved_invokes_tool_and_audits(tmp_path, monkeypatch):
    path = _audit_path(tmp_path, monkeypatch)
    agent = MCPTaskAgent(None)
    agent.register_tool(
        "push_files",
        lambda query, task, context: {"arguments": context["tool_arguments"]},
        "mcp.push_files",
    )

    result = asyncio.run(
        agent.execute_approved(
            "push_files", "push", {"tool_arguments": {"owner": "o", "repo": "r"}}
        )
    )

    assert result.status == AgentStatus.SUCCESS
    assert result.data["arguments"] == {"owner": "o", "repo": "r"}
    assert json.loads(path.read_text().splitlines()[-1])["event"] == "mcp_tool_approved"


def test_handle_decision_replays_original_arguments():
    runtime = AgentRuntime(None, max_iterations=5)
    replay = ReplayAgent()
    runtime.register_agent(replay.name, replay)
    runtime.register_agent(FinishAgent.name, FinishAgent())
    runtime.state.status = RuntimeStatus.WAITING_HUMAN
    runtime.state.current_agent = "planning"
    runtime.state.context["pending_human_tool"] = {
        "agent": "task_mcp",
        "tool": "push_files",
        "task": "push commit",
        "arguments": {"owner": "o", "repo": "r", "branch": "main"},
        "original_query": "ship it",
    }

    state = asyncio.run(runtime.handle_decision(True, ""))

    assert replay.calls == [
        ("push_files", "push commit", {"owner": "o", "repo": "r", "branch": "main"})
    ]
    assert state.status.value == "completed"
    assert "pending_human_tool" not in state.context
    assert state.context["human_decision"]["approved"] is True


def test_rejection_does_not_replay(tmp_path, monkeypatch):
    _audit_path(tmp_path, monkeypatch)
    runtime = AgentRuntime(None, max_iterations=5)
    replay = ReplayAgent()
    runtime.register_agent(replay.name, replay)
    runtime.state.status = RuntimeStatus.WAITING_HUMAN
    runtime.state.context["pending_human_tool"] = {"agent": "task_mcp", "tool": "push"}

    asyncio.run(runtime.handle_decision(False, "rejected"))

    assert replay.calls == []


def test_registry_survives_runtime_execute():
    runtime = AgentRuntime(None, max_iterations=5)
    runtime.register_agent(CompleteAgent.name, CompleteAgent())
    runtime.state.context["mcp_registry"] = "sentinel"

    state = asyncio.run(runtime.execute("hello"))

    assert state.context["mcp_registry"] == "sentinel"


def test_auth_required_returns_needs_human_and_replays(tmp_path, monkeypatch):
    from utils.mcp_protocol import MCPAuthRequiredError

    _audit_path(tmp_path, monkeypatch)
    calls = {"count": 0}

    def flaky_tool(query, task, context):
        calls["count"] += 1
        if calls["count"] == 1:
            raise MCPAuthRequiredError("mcp authorization required", provider="github")
        return {"ok": True}

    agent = MCPTaskAgent(None)
    agent.register_tool("list_repos", flaky_tool, "mcp.list_repos")
    runtime = AgentRuntime(None, max_iterations=5)
    runtime.register_agent(agent.name, agent)
    runtime.register_agent(FinishAgent.name, FinishAgent())
    runtime.state.status = RuntimeStatus.RUNNING
    runtime.state.current_agent = agent.name
    runtime.state.context["original_query"] = "list repos"
    runtime.state.context["tool_arguments"] = {"owner": "o"}

    state = asyncio.run(runtime._run_loop({"tool_name": "list_repos", "description": "list repos"}))

    assert state.status == RuntimeStatus.WAITING_HUMAN
    pending = state.context["pending_human_tool"]
    assert pending["action"] == "mcp_auth_required"
    assert pending["provider"] == "github"
    assert pending["arguments"] == {"owner": "o"}

    state = asyncio.run(runtime.handle_decision(True, ""))

    assert calls["count"] == 2
    assert state.status.value == "completed"


def test_auth_required_opens_browser_with_authorize_url(tmp_path, monkeypatch):
    import webbrowser
    from infrastructure.external_auth import oauth
    from utils.mcp_protocol import MCPAuthRequiredError
    _audit_path(tmp_path, monkeypatch)
    monkeypatch.setenv("LLP_AUTH_OPEN_BROWSER", "true")
    opened = []
    class Flow:
        def start_web(self, provider, redirect_uri, scopes, metadata=None):
            return {"state": "s1", "authorize_url": "https://github.com/authorize"}
    monkeypatch.setattr(oauth, "OAuthFlows", Flow)
    monkeypatch.setattr(webbrowser, "open", lambda url: opened.append(url))
    agent = MCPTaskAgent(None)
    error = MCPAuthRequiredError("need auth", provider="github", scopes=["repo"], redirect_uri="http://localhost/cb")
    result = agent._auth_required("list_repos", "list", {}, error)
    assert opened == ["https://github.com/authorize"]
    assert result.data["authorize_url"] == "https://github.com/authorize"
    assert result.data["state"] == "s1"


def test_auth_required_does_not_open_browser_by_default(tmp_path, monkeypatch):
    import webbrowser
    from infrastructure.external_auth import oauth
    from utils.mcp_protocol import MCPAuthRequiredError
    _audit_path(tmp_path, monkeypatch)
    monkeypatch.delenv("LLP_AUTH_OPEN_BROWSER", raising=False)
    opened = []
    class Flow:
        def start_web(self, provider, redirect_uri, scopes, metadata=None):
            return {"state": "s1", "authorize_url": "https://github.com/authorize"}
    monkeypatch.setattr(oauth, "OAuthFlows", Flow)
    monkeypatch.setattr(webbrowser, "open", lambda url: opened.append(url))
    agent = MCPTaskAgent(None)
    error = MCPAuthRequiredError("need auth", provider="github", scopes=["repo"], redirect_uri="http://localhost/cb")
    result = agent._auth_required("list_repos", "list", {}, error)
    assert opened == []
    assert result.data["authorize_url"] == "https://github.com/authorize"
