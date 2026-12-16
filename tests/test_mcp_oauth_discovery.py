import webbrowser

import pytest
from cryptography.fernet import Fernet

from infrastructure.external_auth import mcp_discovery
from infrastructure.external_auth.credentials import CredentialStore
from infrastructure.external_auth.oauth import OAuthFlows
from utils.mcp_protocol import MCPAuthRequiredError


@pytest.fixture(autouse=True)
def credential_encryption_key(monkeypatch, tmp_path):
    monkeypatch.setenv("LLP_AUTH_ENCRYPTION_KEY", Fernet.generate_key().decode("ascii"))
    monkeypatch.setenv("LLP_AUTH_CREDENTIALS_FILE", str(tmp_path / "credentials.json"))


class FakeResponse:
    def __init__(self, payload, status_code=200):
        self._payload = payload
        self.status_code = status_code

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)


def test_discover_fetches_resource_and_auth_server_metadata(monkeypatch):
    urls = []

    def fake_get(url, headers=None, timeout=None):
        urls.append(url)
        if url == "https://mcp.example.com/.well-known/oauth-protected-resource":
            return FakeResponse({"authorization_servers": ["https://auth.example.com"], "resource": "https://mcp.example.com"})
        if url == "https://auth.example.com/.well-known/oauth-authorization-server":
            return FakeResponse({
                "authorization_endpoint": "https://auth.example.com/authorize",
                "token_endpoint": "https://auth.example.com/token",
                "revocation_endpoint": "https://auth.example.com/revoke",
                "scopes_supported": ["repo"],
            })
        raise AssertionError(url)

    monkeypatch.setattr(mcp_discovery.httpx, "get", fake_get)
    metadata = mcp_discovery.discover("https://mcp.example.com/.well-known/oauth-protected-resource")
    assert metadata["authorization_endpoint"] == "https://auth.example.com/authorize"
    assert metadata["token_endpoint"] == "https://auth.example.com/token"
    assert metadata["resource"] == "https://mcp.example.com"
    assert len(urls) == 2


def test_start_web_uses_discovered_metadata(tmp_path, monkeypatch):
    monkeypatch.setenv("LLP_AUTH_CREDENTIALS_FILE", str(tmp_path / "credentials.json"))
    monkeypatch.setenv("LLP_AUTH_FLOWS_FILE", str(tmp_path / "flows.json"))
    monkeypatch.setenv("GITHUB_CLIENT_ID", "client-1")
    store = CredentialStore(str(tmp_path / "credentials.json"))
    flows = OAuthFlows(store=store)
    metadata = {
        "authorization_endpoint": "https://auth.example.com/authorize",
        "token_endpoint": "https://auth.example.com/token",
        "resource": "https://mcp.example.com",
    }
    result = flows.start_web("github", "http://localhost/cb", ["repo"], metadata=metadata)
    assert result["authorize_url"].startswith("https://auth.example.com/authorize?")
    assert "client_id=client-1" in result["authorize_url"]
    assert "resource=https%3A%2F%2Fmcp.example.com" in result["authorize_url"]


def test_mcp_agent_auth_flow_uses_discovered_metadata(tmp_path, monkeypatch):
    from clients.agents.task_agents.mcp_agent import MCPTaskAgent

    monkeypatch.setenv("LLP_AUTH_CREDENTIALS_FILE", str(tmp_path / "credentials.json"))
    monkeypatch.setenv("LLP_AUTH_FLOWS_FILE", str(tmp_path / "flows.json"))
    monkeypatch.setenv("LLP_AUTH_OPEN_BROWSER", "true")
    monkeypatch.setenv("GITHUB_CLIENT_ID", "client-1")
    opened = []
    monkeypatch.setattr(webbrowser, "open", lambda url: opened.append(url))
    monkeypatch.setattr(mcp_discovery, "discover", lambda url: {
        "authorization_endpoint": "https://auth.example.com/authorize",
        "token_endpoint": "https://auth.example.com/token",
    })
    agent = MCPTaskAgent(None)
    error = MCPAuthRequiredError(
        "need auth", provider="github", scopes=["repo"],
        redirect_uri="http://localhost/cb",
        resource_metadata="https://mcp.example.com/.well-known/oauth-protected-resource",
    )
    result = agent._auth_required("list_repos", "list", {}, error)
    assert opened
    assert opened[0].startswith("https://auth.example.com/authorize?")
    assert result.data["authorize_url"].startswith("https://auth.example.com/authorize?")


def test_auth_lifecycle_audit_events(tmp_path, monkeypatch):
    import json

    audit_path = tmp_path / "audit.jsonl"
    monkeypatch.setenv("LLP_AUTH_AUDIT_FILE", str(audit_path))
    monkeypatch.setenv("LLP_AUTH_CREDENTIALS_FILE", str(tmp_path / "credentials.json"))
    monkeypatch.setenv("LLP_AUTH_FLOWS_FILE", str(tmp_path / "flows.json"))
    monkeypatch.setenv("GITHUB_CLIENT_ID", "client-1")

    class FakeProvider:
        def authorize_url(self, state, challenge_value, redirect_uri, scopes):
            return f"https://auth.example.com/authorize?state={state}"

        def exchange_code(self, code, verifier, redirect_uri):
            from infrastructure.external_auth.providers import Token
            return Token(access_token="tok", token_type="Bearer", scope="repo")

    flows = OAuthFlows(store=CredentialStore(str(tmp_path / "credentials.json")))
    monkeypatch.setattr(flows, "_provider", lambda name, metadata=None: FakeProvider())
    started = flows.start_web("github", "http://localhost/cb", ["repo"])
    flows.complete_web(started["state"], "code-1")

    events = [json.loads(line)["event"] for line in audit_path.read_text().splitlines() if line.strip()]
    assert "authorization_started" in events
    assert "authorization_completed" in events


def test_replay_audit_events(tmp_path, monkeypatch):
    import asyncio
    import json
    from clients.agents.agent_base import AgentResult, AgentStatus
    from clients.agents.agent_runtime import AgentRuntime, RuntimeStatus

    audit_path = tmp_path / "audit.jsonl"
    monkeypatch.setenv("LLP_AUTH_AUDIT_FILE", str(audit_path))

    from clients.agents.callable_tool_agent import CallableToolAgent

    class CompleteAgent:
        name = "verification"

        async def execute(self, *args, **kwargs):
            return AgentResult(AgentStatus.COMPLETE, "verified")

    class ReplayAgent:
        name = "task_mcp"
        _tool_identity_fingerprint = staticmethod(CallableToolAgent._tool_identity_fingerprint)
        tools = {"push": {"effect": "read", "schema_version": "1"}}

        async def execute(self, *args, **kwargs):
            return AgentResult(AgentStatus.SUCCESS, "done", next_agent="verification")

    class FailAgent:
        name = "task_mcp"
        _tool_identity_fingerprint = staticmethod(CallableToolAgent._tool_identity_fingerprint)
        tools = {"push": {"effect": "read", "schema_version": "1"}}

        async def execute(self, *args, **kwargs):
            return AgentResult(AgentStatus.FAILURE, None, "boom")

    def runtime_with(agent):
        runtime = AgentRuntime(None, max_iterations=5)
        runtime.register_agent("task_mcp", agent)
        runtime.register_agent("verification", CompleteAgent())
        runtime.state.status = RuntimeStatus.WAITING_HUMAN
        runtime.state.current_agent = "task_mcp"
        pending = {
            "pending_id": "pending-1",
            "kind": "tool_approval",
            "action": "tool_approval",
            "agent": "task_mcp",
            "tool": "push",
            "task": "t",
            "arguments": {},
            "effect": "read",
            "tool_schema_version": "1",
        }
        pending["tool_identity_fingerprint"] = CallableToolAgent._tool_identity_fingerprint(agent.tools["push"])
        runtime.state.context["pending_human_tool"] = pending
        return runtime

    runtime = runtime_with(ReplayAgent())
    asyncio.run(runtime.handle_decision(decision="approve", pending_id="pending-1"))

    runtime2 = runtime_with(FailAgent())
    asyncio.run(runtime2.handle_decision(decision="approve", pending_id="pending-1"))

    events = [json.loads(line)["event"] for line in audit_path.read_text().splitlines() if line.strip()]
    assert "replay_succeeded" in events
    assert "replay_failed" in events
