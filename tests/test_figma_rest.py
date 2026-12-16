from types import SimpleNamespace

import pytest

from clients.agents.agent_base import AgentStatus
from clients.agents.task_agents.figma_agent import FigmaRestAgent
from infrastructure.figma.rest_client import (
    FigmaAPIError,
    FigmaRestClient,
    FigmaWriteOutcomeUnknown,
)


class FakeStore:
    def __init__(self, record=None):
        self.record = dict(record or {"access_token": "access", "expires_at": 4102444800})

    def get(self, provider):
        return dict(self.record)

    def save(self, provider, record):
        self.record = dict(record)


class FakeFlows:
    def __init__(self, store=None):
        self.store = store
        self.calls = 0

    def refresh(self, provider):
        self.calls += 1
        self.store.record["access_token"] = "refreshed"
        self.store.record["expires_at"] = 4102444800
        return dict(self.store.record)


class FakeResponse:
    def __init__(self, status_code=200, payload=None, headers=None):
        self.status_code = status_code
        self.payload = payload or {"ok": True}
        self.headers = headers or {}
        self.content = b"{}" if status_code != 204 else b""

    def json(self):
        return self.payload


def _client(requester, store=None, flows=None, sleeper=None):
    store = store or FakeStore()
    flows = flows or FakeFlows(store)
    return FigmaRestClient(store=store, flows=flows, requester=requester, sleeper=sleeper or (lambda delay: None))


def test_figma_rest_client_uses_fixed_host_and_bearer_token():
    captured = {}

    def request(method, url, **kwargs):
        captured.update(method=method, url=url, kwargs=kwargs)
        return FakeResponse(payload={"name": "user"})

    client = _client(request)
    result = client.request("GET", "/v1/me")

    assert result == {"name": "user"}
    assert captured["url"] == "https://api.figma.com/v1/me"
    assert captured["kwargs"]["headers"]["Authorization"] == "Bearer access"


def test_figma_rest_client_rejects_arbitrary_urls():
    client = _client(lambda *args, **kwargs: FakeResponse())

    with pytest.raises(ValueError, match="fixed relative API path"):
        client.request("GET", "https://attacker.example/v1/me")


def test_figma_rest_client_refreshes_once_after_401():
    store = FakeStore()
    flows = FakeFlows(store)
    calls = []

    def request(method, url, **kwargs):
        calls.append(kwargs["headers"]["Authorization"])
        if len(calls) == 1:
            return FakeResponse(status_code=401)
        return FakeResponse(payload={"ok": True})

    client = _client(request, store=store, flows=flows)
    assert client.request("GET", "/v1/me") == {"ok": True}
    assert calls == ["Bearer access", "Bearer refreshed"]
    assert flows.calls == 1


def test_figma_rest_client_requires_reauth_when_refresh_still_returns_401():
    store = FakeStore()
    flows = FakeFlows(store)
    client = _client(lambda *args, **kwargs: FakeResponse(status_code=401), store=store, flows=flows)

    from infrastructure.figma.rest_client import FigmaAuthRequiredError

    with pytest.raises(FigmaAuthRequiredError):
        client.request("GET", "/v1/me")

    assert flows.calls == 1


def test_figma_rest_client_retries_get_server_errors_with_a_bound():
    calls = []
    delays = []

    def request(method, url, **kwargs):
        calls.append(1)
        if len(calls) < 3:
            return FakeResponse(status_code=503)
        return FakeResponse(payload={"ok": True})

    client = _client(request, sleeper=delays.append)
    assert client.request("GET", "/v1/me") == {"ok": True}
    assert len(calls) == 3
    assert delays == [2, 4]


def test_figma_rest_client_classifies_forbidden_without_reauth():
    calls = []
    client = _client(lambda *args, **kwargs: calls.append(1) or FakeResponse(status_code=403))

    with pytest.raises(FigmaAPIError) as error:
        client.request("GET", "/v1/me")

    assert error.value.code == "forbidden"
    assert len(calls) == 1


def test_figma_rest_client_classifies_plan_restriction_only_with_headers():
    response = FakeResponse(
        status_code=403,
        headers={
            "X-Figma-Plan-Tier": "starter",
            "X-Figma-Upgrade-Link": "https://www.figma.com/pricing",
        },
    )
    client = _client(lambda *args, **kwargs: response)

    with pytest.raises(FigmaAPIError) as error:
        client.request("GET", "/v1/me")

    assert error.value.code == "plan_restricted"


def test_figma_rest_client_retries_get_429_with_retry_after():
    calls = []
    delays = []

    def request(method, url, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            return FakeResponse(status_code=429, headers={"Retry-After": "3"})
        return FakeResponse(payload={"ok": True})

    client = _client(request, sleeper=delays.append)
    assert client.request("GET", "/v1/me") == {"ok": True}
    assert len(calls) == 2
    assert delays == [3.0]


def test_figma_rest_client_does_not_retry_write_requests():
    calls = []
    client = _client(lambda *args, **kwargs: calls.append(1) or FakeResponse(status_code=429))

    with pytest.raises(FigmaAPIError):
        client.request("POST", "/v1/files/file/comments", body={"message": "hello"}, effect="non_idempotent_write")

    assert len(calls) == 1


def test_figma_rest_client_reports_unknown_non_idempotent_write_outcome():
    calls = []

    def request(method, url, **kwargs):
        calls.append(1)
        return FakeResponse(status_code=500)

    client = _client(request)

    with pytest.raises(FigmaWriteOutcomeUnknown):
        client.request("POST", "/v1/files/file/comments", body={"message": "hello"}, effect="non_idempotent_write")

    assert len(calls) == 1


def test_figma_rest_agent_builds_fixed_comment_operation_and_rejects_extra_fields():
    agent = FigmaRestAgent(client=SimpleNamespace())
    tool = agent.tools["figma.post_file_comment"]
    operation = tool["operation_builder"]({"file_key": "file-1", "message": "hello"})

    assert operation["method"] == "POST"
    assert operation["path"] == "/v1/files/file-1/comments"
    assert operation["body"] == {"message": "hello"}
    assert operation["effect"] == "non_idempotent_write"

    with pytest.raises(ValueError, match="unsupported Figma arguments"):
        tool["operation_builder"]({"file_key": "file-1", "message": "hello", "url": "https://attacker.example"})


def test_figma_write_enters_operation_approval_before_request():
    import asyncio

    from permission_manager import PermissionManager

    class Client:
        def __init__(self):
            self.calls = []

        def request(self, *args, **kwargs):
            self.calls.append((args, kwargs))
            return {"id": "comment-1"}

    client = Client()
    agent = FigmaRestAgent(client=client)
    agent.configure_permissions(PermissionManager())
    result = asyncio.run(
        agent.execute(
            {
                "tool_name": "figma.post_file_comment",
                "description": "post a comment",
                "arguments": {"file_key": "file-1", "message": "hello"},
            },
            {},
        )
    )

    assert result.status == AgentStatus.NEEDS_HUMAN
    assert result.data["kind"] == "operation_approval"
    assert result.data["effect"] == "non_idempotent_write"
    assert result.data["expires_at"] > 0
    assert client.calls == []


def test_figma_write_requires_approval_and_rechecks_permission_gate():
    import asyncio

    from clients.agents.agent_base import AgentResult
    from clients.agents.agent_runtime import AgentRuntime, RuntimeStatus
    from permission_manager import PermissionManager

    class Client:
        def __init__(self):
            self.calls = []

        def request(self, method, path, params=None, body=None, effect="read", correlation_id=""):
            self.calls.append((method, path, body, effect, correlation_id))
            return {"id": "comment-1"}

    class FinishAgent:
        name = "verification"

        async def execute(self, *args, **kwargs):
            return AgentResult(AgentStatus.COMPLETE, "finished")

    client = Client()
    agent = FigmaRestAgent(client=client)
    permissions = PermissionManager()
    agent.configure_permissions(permissions)
    arguments = {"file_key": "file-1", "message": "hello"}
    operation = agent._build_operation("figma.post_file_comment", arguments)
    runtime = AgentRuntime(None, max_iterations=5, session_id="session-1")
    runtime.register_agent("task_figma", agent)
    runtime.register_agent("verification", FinishAgent())
    runtime.register_agent("planning", FinishAgent())
    runtime.state.status = RuntimeStatus.WAITING_HUMAN
    runtime.state.current_agent = "planning"
    runtime.state.context.update(
        {
            "run_id": "run-1",
            "session_id": "session-1",
            "pending_human_tool": {
                "pending_id": "pending-1",
                "run_id": "run-1",
                "session_id": "session-1",
                "kind": "operation_approval",
                "agent": "task_figma",
                "tool": "figma.post_file_comment",
                "task": "post comment",
                "arguments": arguments,
                "effect": "non_idempotent_write",
                "arguments_fingerprint": agent._arguments_fingerprint(arguments),
                "tool_schema_version": "1",
                "tool_identity_fingerprint": agent._tool_identity_fingerprint(agent.tools["figma.post_file_comment"]),
                "operation": operation,
                "expires_at": 4102444800,
            },
        }
    )

    runtime._persist_callback = lambda: True
    state = asyncio.run(runtime.handle_decision(decision="approve", pending_id="pending-1"))

    assert len(client.calls) == 1
    assert client.calls[0][:4] == ("POST", "/v1/files/file-1/comments", {"message": "hello"}, "non_idempotent_write")
    assert client.calls[0][4]
    assert state.status == RuntimeStatus.COMPLETED
    assert state.context["operation_approvals"]["pending-1"]["consumed_at"] is not None


def test_figma_auth_required_surfaces_missing_oauth_configuration(monkeypatch):
    from infrastructure.figma.rest_client import FigmaAuthRequiredError

    monkeypatch.delenv("FIGMA_CLIENT_ID", raising=False)
    monkeypatch.delenv("FIGMA_CLIENT_SECRET", raising=False)
    monkeypatch.delenv("FIGMA_ALLOWED_SCOPES", raising=False)

    agent = FigmaRestAgent(client=SimpleNamespace())
    result = agent._auth_required(
        "figma.get_current_user",
        "get current user",
        {"tool_arguments": {}},
        FigmaAuthRequiredError(),
    )

    assert result.status == AgentStatus.FAILURE
    assert "Figma OAuth configuration error" in result.message


def test_figma_auth_completion_resumes_read_through_rest_callable(monkeypatch, tmp_path):
    import asyncio

    from clients.agents.agent_base import AgentResult
    from clients.agents.agent_runtime import AgentRuntime, RuntimeStatus
    from infrastructure.external_auth.providers.figma import DEFAULT_SCOPES
    from infrastructure.figma.rest_client import FigmaAuthRequiredError
    from permission_manager import PermissionManager

    monkeypatch.setenv("FIGMA_CLIENT_ID", "client-id")
    monkeypatch.setenv("FIGMA_CLIENT_SECRET", "client-secret")
    monkeypatch.setenv("FIGMA_ALLOWED_SCOPES", " ".join(DEFAULT_SCOPES))
    monkeypatch.setenv("FIGMA_REDIRECT_URI", "http://localhost:8434/auth/figma/callback")
    monkeypatch.setenv("LLP_AUTH_FLOWS_FILE", str(tmp_path / "flows.json"))
    monkeypatch.delenv("LLP_AUTH_OPEN_BROWSER", raising=False)

    class Client:
        def __init__(self):
            self.calls = 0

        def request(self, *args, **kwargs):
            self.calls += 1
            if self.calls == 1:
                raise FigmaAuthRequiredError()
            return {"name": "authorized-user"}

    class FinishAgent:
        name = "verification"

        async def execute(self, *args, **kwargs):
            return AgentResult(AgentStatus.COMPLETE, "finished")

    client = Client()
    agent = FigmaRestAgent(client=client)
    agent.configure_permissions(PermissionManager())
    runtime = AgentRuntime(None, max_iterations=5, session_id="session-1")
    runtime.register_agent("task_figma", agent)
    runtime.register_agent("verification", FinishAgent())
    runtime.register_agent("planning", FinishAgent())
    runtime.state.status = RuntimeStatus.RUNNING
    runtime.state.current_agent = "task_figma"
    runtime.state.context.update({"run_id": "run-1", "session_id": "session-1", "original_query": "who am I"})

    first = asyncio.run(
        runtime._run_loop({"tool_name": "figma.get_current_user", "description": "get current user", "arguments": {}})
    )

    pending = first.context["pending_human_tool"]
    assert first.status == RuntimeStatus.WAITING_HUMAN
    assert pending["kind"] == "mcp_auth_required"
    assert pending["action"] == "provider_auth_required"
    assert pending["provider"] == "figma"

    monkeypatch.setattr(runtime, "_assert_authorized", lambda pending: None)
    final = asyncio.run(runtime.handle_decision(decision="authorization_completed", pending_id=pending["pending_id"]))

    assert final.status == RuntimeStatus.COMPLETED
    assert client.calls == 2
    assert final.context["last_agent_type"] == "rest"


def test_non_idempotent_rest_write_persists_recovery_checkpoint_before_call():
    import asyncio
    import copy

    from clients.agents.agent_base import AgentResult
    from clients.agents.agent_runtime import AgentRuntime, RuntimeStatus
    from permission_manager import PermissionManager

    class Client:
        def __init__(self):
            self.correlation_ids = []

        def request(self, method, path, params=None, body=None, effect="read", correlation_id=""):
            self.correlation_ids.append(correlation_id)
            return {"id": "comment-1"}

    class FinishAgent:
        name = "verification"

        async def execute(self, *args, **kwargs):
            return AgentResult(AgentStatus.COMPLETE, "finished")

    client = Client()
    agent = FigmaRestAgent(client=client)
    agent.configure_permissions(PermissionManager())
    arguments = {"file_key": "file-1", "message": "hello"}
    operation = agent._build_operation("figma.post_file_comment", arguments)
    runtime = AgentRuntime(None, max_iterations=5, session_id="session-1")
    runtime.register_agent("task_figma", agent)
    runtime.register_agent("verification", FinishAgent())
    runtime.register_agent("planning", FinishAgent())
    runtime.state.status = RuntimeStatus.WAITING_HUMAN
    runtime.state.current_agent = "planning"
    runtime.state.context.update({"run_id": "run-1", "session_id": "session-1"})
    from interfaces.http.routes.agent_routes import AgentRunManager

    checkpoints = []
    snapshots = []
    manager = AgentRunManager()
    manager.store_enabled = True
    manager.runs["run-1"] = {
        "run_id": "run-1",
        "session_id": "session-1",
        "runtime": runtime,
        "state": runtime.state,
    }

    def persist():
        pending = runtime.state.context["pending_human_tool"]
        approval = runtime.state.context["operation_approvals"]["pending-1"]
        checkpoints.append((dict(pending), dict(approval)))
        snapshots.append(copy.deepcopy(runtime.state.to_dict()))
        return True

    manager._save_store = persist
    manager._bind_runtime_persistence(runtime)
    runtime.state.context["pending_human_tool"] = {
        "pending_id": "pending-1",
                "run_id": "run-1",
                "session_id": "session-1",
        "kind": "operation_approval",
        "agent": "task_figma",
        "tool": "figma.post_file_comment",
        "task": "post comment",
        "arguments": arguments,
        "effect": "non_idempotent_write",
        "arguments_fingerprint": agent._arguments_fingerprint(arguments),
        "tool_schema_version": "1",
        "tool_identity_fingerprint": agent._tool_identity_fingerprint(agent.tools["figma.post_file_comment"]),
        "operation": operation,
        "expires_at": 4102444800,
    }

    state = asyncio.run(runtime.handle_decision(decision="approve", pending_id="pending-1"))

    assert state.status == RuntimeStatus.COMPLETED
    assert len(checkpoints) == 1
    checkpoint, approval = checkpoints[0]
    assert checkpoint["kind"] == "write_outcome_confirmation"
    assert checkpoint["recovery_checkpoint"] is True
    assert approval["consumed_at"] is not None
    assert approval["consumed_for_execution"] is True
    assert client.correlation_ids == [checkpoint["request_correlation_id"]]
    assert "pending_human_tool" not in state.context

    restored_runtime = AgentRuntime(None, max_iterations=5, session_id="session-1")
    restored_runtime.register_agent("task_figma", agent)
    restored_runtime.register_agent("verification", FinishAgent())
    restored_runtime.register_agent("planning", FinishAgent())
    manager2 = AgentRunManager()
    manager2.create_runtime = lambda session_id: restored_runtime
    record = {
        "run_id": "run-1",
        "session_id": "session-1",
        "runtime": None,
        "runtime_state": snapshots[0],
        "stored_response": {"status": "waiting_human"},
    }
    restored = manager2._rehydrate_runtime(record)

    assert restored is restored_runtime
    assert restored.state.status == RuntimeStatus.WAITING_HUMAN
    recovery = restored.state.context["pending_human_tool"]
    assert recovery["kind"] == "write_outcome_confirmation"

    completed = asyncio.run(
        restored.handle_decision(decision="mark_completed", pending_id=recovery["pending_id"])
    )

    assert completed.status == RuntimeStatus.COMPLETED
    assert client.correlation_ids == [checkpoint["request_correlation_id"]]


def test_non_idempotent_rest_write_fails_closed_when_checkpoint_cannot_persist():
    import asyncio

    from clients.agents.agent_base import AgentResult
    from clients.agents.agent_runtime import AgentRuntime, RuntimeStatus
    from permission_manager import PermissionManager

    class Client:
        def __init__(self):
            self.calls = 0

        def request(self, *args, **kwargs):
            self.calls += 1
            return {"id": "comment-1"}

    class FinishAgent:
        name = "verification"

        async def execute(self, *args, **kwargs):
            return AgentResult(AgentStatus.COMPLETE, "finished")

    client = Client()
    agent = FigmaRestAgent(client=client)
    agent.configure_permissions(PermissionManager())
    arguments = {"file_key": "file-1", "message": "hello"}
    operation = agent._build_operation("figma.post_file_comment", arguments)
    runtime = AgentRuntime(None, max_iterations=5, session_id="session-1")
    runtime.register_agent("task_figma", agent)
    runtime.register_agent("verification", FinishAgent())
    runtime.register_agent("planning", FinishAgent())
    runtime.state.status = RuntimeStatus.WAITING_HUMAN
    runtime.state.current_agent = "planning"
    runtime.state.context.update({"run_id": "run-1", "session_id": "session-1"})
    runtime._persist_callback = lambda: False
    runtime.state.context["pending_human_tool"] = {
        "pending_id": "pending-1",
                "run_id": "run-1",
                "session_id": "session-1",
        "kind": "operation_approval",
        "agent": "task_figma",
        "tool": "figma.post_file_comment",
        "task": "post comment",
        "arguments": arguments,
        "effect": "non_idempotent_write",
        "arguments_fingerprint": agent._arguments_fingerprint(arguments),
        "tool_schema_version": "1",
        "tool_identity_fingerprint": agent._tool_identity_fingerprint(agent.tools["figma.post_file_comment"]),
        "operation": operation,
        "expires_at": 4102444800,
    }

    state = asyncio.run(runtime.handle_decision(decision="approve", pending_id="pending-1"))

    assert state.status == RuntimeStatus.FAILED
    assert client.calls == 0


def test_figma_rest_agent_returns_write_outcome_confirmation_pending():
    class Client:
        def request(self, *args, **kwargs):
            raise FigmaWriteOutcomeUnknown("request-123")

    agent = FigmaRestAgent(client=Client())
    context = {"tool_arguments": {"file_key": "file-1", "message": "hello"}}
    result = __import__("asyncio").run(
        agent._invoke_tool("figma.post_file_comment", "post comment", context)
    )

    assert result.status == AgentStatus.NEEDS_HUMAN
    assert result.data["kind"] == "write_outcome_confirmation"
    assert result.data["request_correlation_id"] == "request-123"
    assert result.data["operation"]["path"] == "/v1/files/file-1/comments"



def test_figma_rest_agent_uses_shared_callable_base_not_mcp_agent():
    from clients.agents.callable_tool_agent import CallableToolAgent
    from clients.agents.task_agents.mcp_agent import MCPTaskAgent

    agent = FigmaRestAgent(client=SimpleNamespace())

    assert isinstance(agent, CallableToolAgent)
    assert not isinstance(agent, MCPTaskAgent)
    assert agent.tools["figma.get_file"]["transport"] == "rest"
    assert agent.tools["figma.get_file"]["provider"] == "figma"


def test_figma_rest_tools_are_visible_to_planning_and_router():
    from clients.agents.planning_agent import PlanningAgent
    from clients.agents.router_agent import RouterAgent

    context = {
        "capabilities": [
            {
                "kind": "REST",
                "name": "figma.get_file",
                "description": "Read a Figma file",
                "input_schema": {"type": "object"},
            }
        ],
        "available_mcp_tools": [],
        "client_capabilities": [],
    }

    prompt = PlanningAgent(None)._get_env_info(context)

    assert "figma.get_file" in prompt
    assert RouterAgent._resolve_agent("rest") == "task_figma"
