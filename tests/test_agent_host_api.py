import asyncio
import time
import uuid

from fastapi import FastAPI
from fastapi.testclient import TestClient

from clients.agents.agent_base import AgentResult, AgentStatus
from clients.agents.agent_runtime import AgentRuntime
from clients.agents.runtime_state import RuntimeStatus
from interfaces.http.routes import agent_routes
from session_test_support import stub_conversation_services


class CompleteAgent:
    name = "qa"

    async def execute(self, *args, **kwargs):
        return AgentResult(AgentStatus.COMPLETE, "ok")


class WaitAgent:
    name = "qa"

    async def execute(self, *args, **kwargs):
        return AgentResult(
            AgentStatus.NEEDS_HUMAN,
            {"kind": "tool_approval", "action": "tool_approval", "tool": "t", "task": "d", "arguments": {"x": 1}, "effect": "read", "tool_schema_version": "1"},
            next_agent="qa",
        )


class ReplayAgent:
    name = "task_mcp"

    def __init__(self):
        self.calls = 0
        self.tools = {"t": {"effect": "read", "schema_version": "1"}}

    def _tool_identity_fingerprint(self, tool):
        import hashlib
        import json
        payload = json.dumps(tool, sort_keys=True, default=str)
        return hashlib.sha256(payload.encode()).hexdigest()

    async def execute(self, input_data, context, *args, **kwargs):
        self.calls += 1
        return AgentResult(AgentStatus.SUCCESS, "done", next_agent="qa")


class AuthWaitAgent:
    name = "task_mcp"

    async def execute(self, *args, **kwargs):
        return AgentResult(
            AgentStatus.NEEDS_HUMAN,
            {"kind": "mcp_auth_required", "action": "mcp_auth_required", "provider": "github", "tool": "push", "task": "t", "arguments": {}},
            next_agent="planning",
        )


def _runtime(agent):
    runtime = AgentRuntime(None, max_iterations=5)
    runtime.register_agent(agent.name, agent)
    if agent.name != "qa":
        runtime.register_agent("qa", CompleteAgent())
    return runtime


def _stub_session_service(monkeypatch):
    return stub_conversation_services(monkeypatch)


def _client(monkeypatch, runtime_factory, message_service=None, identity=None):
    if message_service is None:
        _stub_session_service(monkeypatch)
    manager = agent_routes.AgentRunManager()
    client_identity = identity or {
        "client_id": "client-1",
        "token_id": "token-1",
        "role": "client",
        "authorized_capabilities": ["filesystem", "shell", "desktop"],
    }
    client_id = str(client_identity.get("client_id") or "")
    if client_id and client_identity.get("role") != "admin":
        capabilities = list(client_identity.get("authorized_capabilities") or [])
        manager.client_registry[client_id] = {
            "client_id": client_id,
            "status": "online",
            "capabilities": capabilities,
            "last_seen_at": time.time(),
        }
    monkeypatch.setattr(manager, "create_runtime", runtime_factory)
    monkeypatch.setattr(agent_routes, "manager", manager)
    app = FastAPI()

    @app.middleware("http")
    async def inject_identity(request, call_next):
        request.state.client_identity = client_identity
        return await call_next(request)

    app.include_router(agent_routes.router)
    class IdempotentTestClient(TestClient):
        def post(self, url, *args, **kwargs):
            payload = kwargs.get("json")
            headers = kwargs.get("headers") or {}
            if (
                url == "/v1/agents/runs"
                and isinstance(payload, dict)
                and "idempotency_key" not in payload
                and not headers.get("Idempotency-Key")
            ):
                kwargs["json"] = {**payload, "idempotency_key": uuid.uuid4().hex}
            return super().post(url, *args, **kwargs)

    return IdempotentTestClient(app), manager


def test_run_status_and_session_status(monkeypatch):
    messages = _stub_session_service(monkeypatch)
    client, _ = _client(monkeypatch, lambda session_id: _runtime(CompleteAgent()), messages, {"client_id": "admin", "token_id": "admin", "role": "admin"})
    created = client.post("/v1/agents/runs", json={"query": "hello", "session_id": "s1", "background": False, "idempotency_key": "complete-run"}).json()
    assert created["session_id"] == "s1"
    assert created["status"] == "completed"
    assert created["final_message_id"]
    final_message = messages.messages[("s1", "admin", f"run:{created['run_id']}:assistant:final:v1")]
    assert final_message.role.value == "assistant"
    assert final_message.content == "ok"
    run = client.get(f"/v1/agents/runs/{created['run_id']}").json()
    assert run["run_id"] == created["run_id"]
    session = client.get("/v1/agents/sessions/s1/status").json()
    assert session["run_id"] == created["run_id"]


def test_decision_requires_matching_session_and_pending(monkeypatch):
    runtime = _runtime(WaitAgent())
    runtime.register_agent("task_mcp", ReplayAgent())
    client, _ = _client(monkeypatch, lambda session_id: runtime)
    created = client.post("/v1/agents/runs", json={"query": "hello", "session_id": "s1", "background": False}).json()
    pending = created["pending"]
    bad_session = client.post(
        f"/v1/agents/runs/{created['run_id']}/decisions",
        json={"session_id": "s2", "pending_id": pending["pending_id"], "decision": "approve"},
    )
    assert bad_session.status_code == 409
    bad_pending = client.post(
        f"/v1/agents/runs/{created['run_id']}/decisions",
        json={"session_id": "s1", "pending_id": "wrong", "decision": "approve"},
    )
    assert bad_pending.status_code == 409


def _decision_runtime():
    class WaitMcp(ReplayAgent):
        async def execute(self, *args, **kwargs):
            self.calls += 1
            if self.calls == 1:
                return AgentResult(
                    AgentStatus.NEEDS_HUMAN,
                    {"kind": "tool_approval", "action": "tool_approval", "tool": "t", "task": "d", "arguments": {"x": 1}, "effect": "read", "tool_schema_version": "1"},
                    next_agent="qa",
                )
            return AgentResult(AgentStatus.SUCCESS, "done", next_agent="qa")

    agent = WaitMcp()
    runtime = AgentRuntime(None, max_iterations=5)
    runtime.register_agent("task_mcp", agent)
    runtime.register_agent("qa", CompleteAgent())
    return agent, runtime


def test_decision_is_idempotent(monkeypatch):
    agent, runtime = _decision_runtime()
    messages = _stub_session_service(monkeypatch)
    client, _ = _client(monkeypatch, lambda session_id: runtime, messages, {"client_id": "admin", "token_id": "admin", "role": "admin"})
    created = client.post(
        "/v1/agents/runs",
        json={"query": "hello", "session_id": "s1", "start_agent": "task_mcp", "background": False, "idempotency_key": "decision-run"},
    ).json()
    body = {"session_id": "s1", "pending_id": created["pending"]["pending_id"], "decision": "approve"}
    first = client.post(f"/v1/agents/runs/{created['run_id']}/decisions", json=body)
    second = client.post(f"/v1/agents/runs/{created['run_id']}/decisions", json=body)
    assert first.status_code == second.status_code == 200
    assert agent.calls == 2
    assert len([item for item in messages.messages.values() if item.role.value == "assistant"]) == 1

def test_sessions_are_isolated(monkeypatch):
    runtimes = {}

    def factory(session_id):
        agent = WaitAgent()
        runtime = _runtime(agent)
        runtimes[session_id] = runtime
        return runtime

    client, _ = _client(monkeypatch, factory)
    a = client.post("/v1/agents/runs", json={"query": "a", "session_id": "s1", "background": False}).json()
    b = client.post("/v1/agents/runs", json={"query": "b", "session_id": "s2", "background": False}).json()
    assert a["run_id"] != b["run_id"]
    assert a["session_id"] == "s1"
    assert b["session_id"] == "s2"
    assert runtimes["s1"] is not runtimes["s2"]

def test_client_credentials_file_authorizes_token(monkeypatch, tmp_path):
    import json
    import os
    import auth
    from cryptography.fernet import Fernet

    key = Fernet.generate_key()
    payload = json.dumps([{"id": "client1", "token": "tok-1", "revoked": False}]).encode()
    creds = tmp_path / "client_creds.json"
    creds.write_text(json.dumps({
        "format": "llp-client-credentials",
        "version": 1,
        "ciphertext": Fernet(key).encrypt(payload).decode(),
    }))
    if os.name != "nt":
        creds.chmod(0o600)
    monkeypatch.setenv("LLP_CLIENT_CREDENTIALS_ENCRYPTION_KEY", key.decode())
    monkeypatch.setenv("LLP_CLIENT_CREDENTIALS_FILE", str(creds))
    assert auth.is_authorized_token("tok-1") is True
    assert auth.is_authorized_token("bad") is False


def test_response_state_does_not_leak_internal_context(monkeypatch):
    client, _ = _client(
        monkeypatch,
        lambda session_id: _runtime(CompleteAgent()),
        identity={"client_id": "client-a", "token_id": "token-a", "role": "client"},
    )
    created = client.post("/v1/agents/runs", json={"query": "hello", "session_id": "s1", "background": False}).json()
    state = created.get("state", {})
    assert "context" not in state
    assert "private_contexts" not in state
    assert "history" not in state
    assert state.get("status") == "completed"


def test_invalid_decision_is_rejected(monkeypatch):
    runtime = _runtime(WaitAgent())
    runtime.register_agent("task_mcp", ReplayAgent())
    client, _ = _client(monkeypatch, lambda session_id: runtime)
    created = client.post("/v1/agents/runs", json={"query": "hello", "session_id": "s1", "background": False}).json()
    pending_id = created["pending"]["pending_id"]
    res = client.post(
        f"/v1/agents/runs/{created['run_id']}/decisions",
        json={"session_id": "s1", "pending_id": pending_id, "decision": "drop_table"},
    )
    assert res.status_code == 422
    # pending should still exist
    run = client.get(f"/v1/agents/runs/{created['run_id']}").json()
    assert run["pending"]["pending_id"] == pending_id


def test_decision_rejects_globally_valid_but_incompatible_pending_kind(monkeypatch):
    runtime = _runtime(AuthWaitAgent())
    client, _ = _client(monkeypatch, lambda session_id: runtime)
    created = client.post(
        "/v1/agents/runs",
        json={"query": "hello", "session_id": "s1", "start_agent": "task_mcp", "background": False},
    ).json()
    pending_id = created["pending"]["pending_id"]

    response = client.post(
        f"/v1/agents/runs/{created['run_id']}/decisions",
        json={"session_id": "s1", "pending_id": pending_id, "decision": "approve"},
    )

    assert response.status_code == 409
    current = client.get(f"/v1/agents/runs/{created['run_id']}").json()
    assert current["pending"]["pending_id"] == pending_id


def test_missing_ids_are_rejected(monkeypatch):
    runtime = _runtime(WaitAgent())
    client, _ = _client(monkeypatch, lambda session_id: runtime)
    created = client.post("/v1/agents/runs", json={"query": "hello", "session_id": "s1", "background": False}).json()
    res = client.post(
        f"/v1/agents/runs/{created['run_id']}/decisions",
        json={"session_id": "s1", "pending_id": "", "decision": "approve"},
    )
    assert res.status_code in (400, 422)


def test_authorization_completed_keeps_pending_when_not_authorized(monkeypatch):
    runtime = _runtime(AuthWaitAgent())
    runtime.register_agent("task_mcp", AuthWaitAgent())
    client, _ = _client(monkeypatch, lambda session_id: runtime)

    class FakeHeaders:
        def __init__(self, provider): self.provider = provider
        def token_info(self): return {"status": "missing"}
    monkeypatch.setattr("infrastructure.mcp_transport.headers.AuthHeaders", FakeHeaders)

    created = client.post("/v1/agents/runs", json={"query": "hello", "session_id": "s1", "background": False, "start_agent": "task_mcp"}).json()
    pending_id = created["pending"]["pending_id"]
    res = client.post(
        f"/v1/agents/runs/{created['run_id']}/decisions",
        json={"session_id": "s1", "pending_id": pending_id, "decision": "authorization_completed"},
    )
    assert res.status_code in (400, 409)
    run = client.get(f"/v1/agents/runs/{created['run_id']}").json()
    assert run["status"] == "waiting_human"
    assert run["pending"]["pending_id"] == pending_id


def test_session_rejects_second_active_run(monkeypatch):
    runtime = _runtime(WaitAgent())
    client, _ = _client(monkeypatch, lambda session_id: runtime)
    first = client.post("/v1/agents/runs", json={"query": "a", "session_id": "s1", "background": False})
    assert first.status_code == 200
    assert first.json()["status"] == "waiting_human"
    second = client.post("/v1/agents/runs", json={"query": "b", "session_id": "s1", "background": False})
    assert second.status_code == 409


def test_decision_conflict_on_different_action(monkeypatch):
    class WaitMcp(ReplayAgent):
        async def execute(self, *args, **kwargs):
            self.calls += 1
            if self.calls == 1:
                return AgentResult(
                    AgentStatus.NEEDS_HUMAN,
                    {"kind": "tool_approval", "action": "tool_approval", "tool": "t", "task": "d", "arguments": {"x": 1}, "effect": "read", "tool_schema_version": "1"},
                    next_agent="qa",
                )
            return AgentResult(AgentStatus.SUCCESS, "done", next_agent="qa")

    agent = WaitMcp()
    runtime = AgentRuntime(None, max_iterations=5)
    runtime.register_agent("task_mcp", agent)
    runtime.register_agent("qa", CompleteAgent())
    client, _ = _client(monkeypatch, lambda session_id: runtime)
    created = client.post("/v1/agents/runs", json={"query": "hello", "session_id": "s1", "start_agent": "task_mcp", "background": False}).json()
    pending_id = created["pending"]["pending_id"]
    first = client.post(f"/v1/agents/runs/{created['run_id']}/decisions", json={"session_id": "s1", "pending_id": pending_id, "decision": "approve"})
    assert first.status_code == 200
    conflict = client.post(f"/v1/agents/runs/{created['run_id']}/decisions", json={"session_id": "s1", "pending_id": pending_id, "decision": "reject"})
    assert conflict.status_code == 409


def test_blank_session_id_rejected_on_create(monkeypatch):
    client, _ = _client(monkeypatch, lambda session_id: _runtime(CompleteAgent()))
    res = client.post("/v1/agents/runs", json={"query": "hello", "session_id": "", "background": False})
    assert res.status_code == 400


def test_cross_client_run_access_forbidden(monkeypatch):
    _stub_session_service(monkeypatch)
    # simulate middleware identity by calling manager directly
    from fastapi import FastAPI
    manager = agent_routes.AgentRunManager()
    monkeypatch.setattr(manager, "create_runtime", lambda session_id: _runtime(CompleteAgent()))
    monkeypatch.setattr(agent_routes, "manager", manager)
    app = FastAPI()
    app.include_router(agent_routes.router)
    @app.middleware("http")
    async def inject_identity(request, call_next):
        token = request.headers.get("Authorization", "")
        if token == "Bearer a":
            request.state.client_identity = {"client_id": "client-a", "role": "client", "authorized_capabilities": []}
        elif token == "Bearer b":
            request.state.client_identity = {"client_id": "client-b", "role": "client", "authorized_capabilities": []}
        return await call_next(request)
    c = TestClient(app)
    reg = c.post("/v1/agents/clients/register", json={"capabilities": []}, headers={"Authorization": "Bearer a"})
    assert reg.status_code == 200
    created = c.post("/v1/agents/runs", json={"query": "hello", "session_id": "s1", "background": False, "idempotency_key": "cross-client-run"}, headers={"Authorization": "Bearer a"}).json()
    assert created["status"] == "completed"
    ok = c.get(f"/v1/agents/runs/{created['run_id']}", headers={"Authorization": "Bearer a"})
    assert ok.status_code == 200
    forbidden = c.get(f"/v1/agents/runs/{created['run_id']}", headers={"Authorization": "Bearer b"})
    assert forbidden.status_code == 403


def test_cancel_run(monkeypatch):
    runtime = _runtime(WaitAgent())
    client, _ = _client(monkeypatch, lambda session_id: runtime)
    created = client.post("/v1/agents/runs", json={"query": "hello", "session_id": "s1", "background": False}).json()
    res = client.post(f"/v1/agents/runs/{created['run_id']}/cancel")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "cancelled"


def test_waiting_run_can_be_rehydrated_after_restart(monkeypatch, tmp_path):
    _stub_session_service(monkeypatch)
    store = tmp_path / "runs.json"
    monkeypatch.setenv("AGENT_RUN_STORE_PATH", str(store))

    class WaitMcp(ReplayAgent):
        async def execute(self, *args, **kwargs):
            self.calls += 1
            if self.calls == 1:
                return AgentResult(
                    AgentStatus.NEEDS_HUMAN,
                    {"kind": "tool_approval", "action": "tool_approval", "tool": "t", "task": "d", "arguments": {"x": 1}, "effect": "read", "tool_schema_version": "1"},
                    next_agent="qa",
                )
            return AgentResult(AgentStatus.SUCCESS, "done", next_agent="qa")

    agent = WaitMcp()
    def factory(session_id):
        runtime = AgentRuntime(None, max_iterations=5)
        runtime.register_agent("task_mcp", agent)
        runtime.register_agent("qa", CompleteAgent())
        return runtime

    manager = agent_routes.AgentRunManager()
    monkeypatch.setattr(manager, "create_runtime", factory)
    monkeypatch.setattr(agent_routes, "manager", manager)
    app = FastAPI()
    @app.middleware("http")
    async def inject_admin_identity(request, call_next):
        request.state.client_identity = {"client_id": "admin", "token_id": "admin", "role": "admin"}
        return await call_next(request)
    app.include_router(agent_routes.router)
    c = TestClient(app)
    created = c.post("/v1/agents/runs", json={"query": "hello", "session_id": "s1", "start_agent": "task_mcp", "background": False, "idempotency_key": "restart-initial"}).json()
    assert created["status"] == "waiting_human"
    run_id = created["run_id"]
    pending_id = created["pending"]["pending_id"]

    # simulate restart: new manager loads store
    manager2 = agent_routes.AgentRunManager()
    monkeypatch.setattr(manager2, "create_runtime", factory)
    monkeypatch.setattr(agent_routes, "manager", manager2)
    app2 = FastAPI()
    @app2.middleware("http")
    async def inject_admin_identity_after_restart(request, call_next):
        request.state.client_identity = {"client_id": "admin", "token_id": "admin", "role": "admin"}
        return await call_next(request)
    app2.include_router(agent_routes.router)
    c2 = TestClient(app2)

    got = c2.get(f"/v1/agents/runs/{run_id}").json()
    assert got["status"] == "waiting_human"
    assert got["pending"]["pending_id"] == pending_id

    decided = c2.post(f"/v1/agents/runs/{run_id}/decisions", json={"session_id": "s1", "pending_id": pending_id, "decision": "approve"})
    assert decided.status_code == 200
    assert decided.json()["status"] == "completed"


def test_waiting_client_run_rehydrated_after_restart(monkeypatch, tmp_path):
    _stub_session_service(monkeypatch)
    store = tmp_path / "runs.json"
    monkeypatch.setenv("AGENT_RUN_STORE_PATH", str(store))

    class ClientWaitAgent:
        name = "qa"
        def __init__(self):
            self.calls = 0
        async def execute(self, *args, **kwargs):
            self.calls += 1
            if self.calls == 1:
                return AgentResult(AgentStatus.NEEDS_CLIENT_EXECUTION, {"kind": "client_execution_required", "action": "client_execution_required", "tool": "local_fs", "task": "list", "arguments": {"path": "."}}, next_agent="qa")
            return AgentResult(AgentStatus.COMPLETE, {"ok": True})

    agent = ClientWaitAgent()
    def factory(session_id):
        runtime = AgentRuntime(None, max_iterations=5)
        runtime.register_agent("qa", agent)
        return runtime

    manager = agent_routes.AgentRunManager()
    manager.client_registry["admin"] = {
        "status": "online",
        "capabilities": ["filesystem"],
        "last_seen_at": 1e12,
    }
    monkeypatch.setattr(manager, "create_runtime", factory)
    monkeypatch.setattr(agent_routes, "manager", manager)
    app = FastAPI()
    @app.middleware("http")
    async def inject_admin_identity(request, call_next):
        request.state.client_identity = {"client_id": "admin", "token_id": "admin", "role": "admin"}
        return await call_next(request)
    app.include_router(agent_routes.router)
    c = TestClient(app)
    created = c.post("/v1/agents/runs", json={"query": "hello", "session_id": "s1", "background": False, "idempotency_key": "client-restart-initial"}).json()
    assert created["status"] == "waiting_client"
    run_id = created["run_id"]
    exec_id = created["pending"]["execution_id"]

    manager2 = agent_routes.AgentRunManager()
    manager2.client_registry["admin"] = {
        "status": "online",
        "capabilities": ["filesystem"],
        "last_seen_at": 1e12,
    }
    monkeypatch.setattr(manager2, "create_runtime", factory)
    monkeypatch.setattr(agent_routes, "manager", manager2)
    app2 = FastAPI()
    @app2.middleware("http")
    async def inject_admin_identity_after_restart(request, call_next):
        request.state.client_identity = {"client_id": "admin", "token_id": "admin", "role": "admin"}
        return await call_next(request)
    app2.include_router(agent_routes.router)
    c2 = TestClient(app2)

    got = c2.get(f"/v1/agents/runs/{run_id}").json()
    assert got["status"] == "waiting_client"
    res = c2.post(f"/v1/agents/runs/{run_id}/client-results", json={"session_id":"s1","execution_id":exec_id,"success":True,"data":{"files":[]}})
    assert res.status_code == 200
    assert res.json()["status"] == "completed"


def test_context_client_capabilities_cannot_bypass_validation(monkeypatch):
    _stub_session_service(monkeypatch)
    from fastapi import FastAPI
    manager = agent_routes.AgentRunManager()
    monkeypatch.setattr(manager, "create_runtime", lambda session_id: _runtime(CompleteAgent()))
    monkeypatch.setattr(agent_routes, "manager", manager)
    app = FastAPI()
    app.include_router(agent_routes.router)
    @app.middleware("http")
    async def inject_identity(request, call_next):
        request.state.client_identity = {"client_id": "client-a", "role": "client", "authorized_capabilities": ["filesystem"]}
        return await call_next(request)
    c = TestClient(app)
    reg = c.post("/v1/agents/clients/register", json={"capabilities": ["filesystem"]}, headers={"Authorization": "Bearer a"})
    assert reg.status_code == 200
    res = c.post("/v1/agents/runs", json={"query": "hello", "session_id": "s1", "background": False, "idempotency_key": "context-capabilities-run", "context": {"client_capabilities": ["shell", "filesystem"]}})
    assert res.status_code == 200
    run_id = res.json()["run_id"]
    record = manager.runs[run_id]
    ctx = record["runtime"].state.context
    assert ctx.get("client_capabilities") == ["filesystem"]


def test_unauthorized_capability_rejected_before_runtime_creation(monkeypatch):
    _stub_session_service(monkeypatch)
    from fastapi import FastAPI
    manager = agent_routes.AgentRunManager()
    calls = {"count": 0}
    def factory(session_id):
        calls["count"] += 1
        return _runtime(CompleteAgent())
    monkeypatch.setattr(manager, "create_runtime", factory)
    monkeypatch.setattr(agent_routes, "manager", manager)
    app = FastAPI(); app.include_router(agent_routes.router)
    @app.middleware("http")
    async def inject_identity(request, call_next):
        request.state.client_identity = {"client_id": "client-a", "role": "client", "authorized_capabilities": ["filesystem"]}
        return await call_next(request)
    c = TestClient(app)
    reg = c.post("/v1/agents/clients/register", json={"capabilities": ["filesystem"]}, headers={"Authorization": "Bearer a"})
    assert reg.status_code == 200
    res = c.post("/v1/agents/runs", json={"query": "hello", "session_id": "s1", "background": False, "idempotency_key": "unauthorized-capability-run", "client_capabilities": ["shell"]})
    assert res.status_code == 403
    assert calls["count"] == 0


def test_server_mcp_init_is_config_driven_not_client_capabilities(monkeypatch):
    # Boundary guard: server MCP loading uses env/config only; request client_capabilities are not an input.
    from clients.agents.runtime_factory import RuntimeFactory
    import utils.mcp_loader as mcp_loader

    seen = {"calls": []}

    def fake_load_from_env(mcp_agent, registry):
        seen["calls"].append({"mcp_agent": mcp_agent, "registry": registry})
        return []

    monkeypatch.setattr(mcp_loader, "load_from_env", fake_load_from_env)

    class DummyMCP:
        def get_available_tools(self):
            return []

    runtime = type("R", (), {"state": type("S", (), {"context": {}})()})()
    RuntimeFactory._load_mcp(DummyMCP(), runtime)

    assert len(seen["calls"]) == 1
    # no client capability argument exists; only (mcp_agent, registry)
    assert list(seen["calls"][0].keys()) == ["mcp_agent", "registry"]
    assert "mcp_registry" in runtime.state.context
    assert "client_capabilities" not in runtime.state.context


def test_missing_mcp_tool_path_requires_client_capability():
    from clients.agents.task_agents.mcp_agent import MCPTaskAgent
    agent = MCPTaskAgent(llm_model=None)

    result = asyncio.run(agent.execute(
        {"tool_name": "read_file", "description": "read /tmp/a.txt"},
        {"client_capabilities": []},
    ))
    assert result.status == AgentStatus.FAILURE
    assert "Client capability not declared" in (result.message or "")

    result2 = asyncio.run(agent.execute(
        {"tool_name": "read_file", "description": "read /tmp/a.txt"},
        {"client_capabilities": ["filesystem"]},
    ))
    assert result2.status == AgentStatus.NEEDS_CLIENT_EXECUTION
    assert result2.data["required_capability"] == "filesystem"


def test_handle_client_result_rejects_unauthorized_pending_capability():
    runtime = AgentRuntime(None, max_iterations=5)
    runtime.session_id = "s1"
    runtime.register_agent("qa", CompleteAgent())
    runtime.state.status = RuntimeStatus.WAITING_CLIENT
    runtime.state.context["client_capabilities"] = []  # run not authorized
    runtime.state.context["pending_client_execution"] = {
        "pending_id": "p1", "execution_id": "p1", "agent": "qa",
        "session_id": "s1",
        "tool": "read_file", "task": "read", "kind": "client_execution_required",
        "required_capability": "filesystem", "status": "pending",
    }
    try:
        asyncio.run(runtime.handle_client_result({"ok": True}, success=True, execution_id="p1", session_id="s1"))
        raised = False
    except RuntimeError as e:
        raised = True
        assert "client capability not allowed" in str(e)
    assert raised



def test_restarted_waiting_session_does_not_crash_new_run(monkeypatch, tmp_path):
    _stub_session_service(monkeypatch)
    store = tmp_path / "runs.json"
    monkeypatch.setenv("AGENT_RUN_STORE_PATH", str(store))
    class WaitMcp(ReplayAgent):
        async def execute(self, *args, **kwargs):
            self.calls += 1
            if self.calls == 1:
                return AgentResult(AgentStatus.NEEDS_HUMAN, {"kind": "tool_approval", "action": "tool_approval", "tool": "t", "task": "d", "arguments": {"x": 1}, "effect": "read", "tool_schema_version": "1"}, next_agent="qa")
            return AgentResult(AgentStatus.SUCCESS, "done", next_agent="qa")
    def factory(session_id):
        runtime = AgentRuntime(None, max_iterations=5)
        runtime.register_agent("task_mcp", WaitMcp())
        runtime.register_agent("qa", CompleteAgent())
        return runtime
    manager = agent_routes.AgentRunManager()
    monkeypatch.setattr(manager, "create_runtime", factory)
    monkeypatch.setattr(agent_routes, "manager", manager)
    app = FastAPI()
    @app.middleware("http")
    async def inject_admin_identity(request, call_next):
        request.state.client_identity = {"client_id": "admin", "token_id": "admin", "role": "admin"}
        return await call_next(request)
    app.include_router(agent_routes.router)
    c = TestClient(app)
    created = c.post("/v1/agents/runs", json={"query": "hello", "session_id": "s1", "start_agent": "task_mcp", "background": False, "idempotency_key": "restart-session-initial"}).json()
    assert created["status"] == "waiting_human"

    # restart
    manager2 = agent_routes.AgentRunManager()
    monkeypatch.setattr(manager2, "create_runtime", factory)
    monkeypatch.setattr(agent_routes, "manager", manager2)
    app2 = FastAPI()
    @app2.middleware("http")
    async def inject_admin_identity_after_restart(request, call_next):
        request.state.client_identity = {"client_id": "admin", "token_id": "admin", "role": "admin"}
        return await call_next(request)
    app2.include_router(agent_routes.router)
    c2 = TestClient(app2)
    # same session new run: waiting_human is active => 409, but must not crash
    res = c2.post("/v1/agents/runs", json={"query": "new", "session_id": "s1", "background": False, "idempotency_key": "restart-follow-up"})
    assert res.status_code == 409


def test_background_cancel_does_not_raise(monkeypatch):
    import asyncio as _asyncio
    class SlowAgent:
        name = "qa"
        async def execute(self, *args, **kwargs):
            await _asyncio.sleep(10)
            return AgentResult(AgentStatus.COMPLETE, "ok")
    runtime = AgentRuntime(None, max_iterations=5)
    runtime.register_agent("qa", SlowAgent())
    manager = agent_routes.AgentRunManager()
    monkeypatch.setattr(manager, "create_runtime", lambda session_id: runtime)
    monkeypatch.setattr(agent_routes, "manager", manager)
    app = FastAPI(); app.include_router(agent_routes.router)
    c = TestClient(app)
    created = c.post("/v1/agents/runs", json={"query": "hello", "session_id": "s1", "background": True}).json()
    run_id = created["run_id"]
    res = c.post(f"/v1/agents/runs/{run_id}/cancel")
    assert res.status_code == 200
    assert res.json()["status"] == "cancelled"

def test_client_capability_registration_lifecycle(monkeypatch):
    _stub_session_service(monkeypatch)
    from fastapi import FastAPI
    manager = agent_routes.AgentRunManager()
    monkeypatch.setattr(manager, "create_runtime", lambda session_id: _runtime(CompleteAgent()))
    monkeypatch.setattr(agent_routes, "manager", manager)
    app = FastAPI(); app.include_router(agent_routes.router)

    @app.middleware("http")
    async def inject_identity(request, call_next):
        token = request.headers.get("Authorization", "")
        if token == "Bearer a":
            request.state.client_identity = {"client_id": "client-a", "role": "client", "authorized_capabilities": ["filesystem"]}
        elif token == "Bearer b":
            request.state.client_identity = {"client_id": "client-b", "role": "client", "authorized_capabilities": ["shell"]}
        return await call_next(request)

    c = TestClient(app)
    denied = c.post("/v1/agents/clients/register", json={"capabilities": ["shell"]}, headers={"Authorization": "Bearer a"})
    assert denied.status_code == 403

    reg_a = c.post("/v1/agents/clients/register", json={"capabilities": ["filesystem"]}, headers={"Authorization": "Bearer a"})
    reg_b = c.post("/v1/agents/clients/register", json={"capabilities": ["shell"]}, headers={"Authorization": "Bearer b"})
    assert reg_a.status_code == 200
    assert reg_b.status_code == 200

    ok = c.post("/v1/agents/runs", json={"query": "hello", "session_id": "s1", "background": False, "idempotency_key": "client-a-run-1"}, headers={"Authorization": "Bearer a"})
    assert ok.status_code == 200

    off = c.post("/v1/agents/clients/disconnect", headers={"Authorization": "Bearer a"})
    assert off.status_code == 200
    blocked = c.post("/v1/agents/runs", json={"query": "hello", "session_id": "s2", "background": False, "idempotency_key": "client-a-run-2"}, headers={"Authorization": "Bearer a"})
    assert blocked.status_code == 409

    re = c.post("/v1/agents/clients/register", json={"capabilities": ["filesystem"]}, headers={"Authorization": "Bearer a"})
    assert re.status_code == 200
    ok2 = c.post("/v1/agents/runs", json={"query": "hello", "session_id": "s3", "background": False, "idempotency_key": "client-a-run-3"}, headers={"Authorization": "Bearer a"})
    assert ok2.status_code == 200

    b = c.post("/v1/agents/runs", json={"query": "hello", "session_id": "s4", "background": False, "idempotency_key": "client-b-run-1"}, headers={"Authorization": "Bearer b"})
    assert b.status_code == 200



def test_run_recovery_failure_is_persisted_when_runtime_factory_is_unavailable(monkeypatch):
    manager = agent_routes.AgentRunManager()
    monkeypatch.setattr(
        manager,
        "create_runtime",
        lambda session_id: (_ for _ in ()).throw(RuntimeError("model unavailable")),
    )
    record = {
        "run_id": "run-1",
        "session_id": "session-1",
        "client_id": "client-1",
        "runtime": None,
        "runtime_state": {
            "status": "waiting_client",
            "context": {
                "pending_client_execution": {
                    "execution_id": "exec-1",
                    "expires_at": 9999999999,
                },
            },
        },
    }

    assert manager._rehydrate_runtime(record) is None
    response = manager._response(record)

    assert response["status"] == "failed"
    assert response["state"]["error_message"] == "Runtime reconstruction failed (RuntimeError)"
    assert record["runtime_state"] is None


def test_task_status_endpoint_returns_only_safe_task_metadata(monkeypatch):
    from datetime import datetime, timezone

    from domain.runtime.task_dag import AgentTask, AgentTaskDAG, AgentTaskStatus

    client, manager = _client(
        monkeypatch,
        lambda session_id: _runtime(CompleteAgent()),
        identity={"client_id": "admin", "token_id": "admin", "role": "admin"},
    )
    created = client.post(
        "/v1/agents/runs",
        json={"query": "hello", "session_id": "task-status-session", "background": False},
    ).json()
    runtime = manager.runs[created["run_id"]]["runtime"]
    now = datetime.now(timezone.utc)
    dag = AgentTaskDAG(created["run_id"], (
        AgentTask(
            "task-safe",
            created["run_id"],
            "task_llm",
            {"description": "safe", "api_key": "must-not-be-exposed"},
            status=AgentTaskStatus.SUCCEEDED,
            result_ref=f"task-result://{created['run_id']}/task-safe",
            created_at=now,
            started_at=now,
            finished_at=now,
            input_schema={"type": "object"},
        ),
    ))
    runtime.state.context["task_dag"] = runtime._serialize_task_dag(dag)
    runtime.state.context["plan_version"] = 2
    runtime.state.context["task_aggregation"] = {
        "status": "ready",
        "failures": {},
        "optional_failures": {},
        "retryable_task_ids": [],
    }

    response = client.get(f"/v1/agents/runs/{created['run_id']}/tasks")

    assert response.status_code == 200
    payload = response.json()
    assert payload["tasks"][0]["task_id"] == "task-safe"
    assert payload["tasks"][0]["status"] == "succeeded"
    assert payload["plan_version"] == 2
    assert payload["total_task_count"] == 1
    assert payload["completed_task_count"] == 1
    assert payload["progress"] == 1.0
    assert "api_key" not in response.text
    assert "must-not-be-exposed" not in response.text
    assert "task-result://" not in response.text


def test_task_events_endpoint_returns_only_allowlisted_metadata(monkeypatch):
    import asyncio

    client, manager = _client(
        monkeypatch,
        lambda session_id: _runtime(CompleteAgent()),
        identity={"client_id": "admin", "token_id": "admin", "role": "admin"},
    )
    created = client.post(
        "/v1/agents/runs",
        json={"query": "hello", "session_id": "task-events-session", "background": False},
    ).json()
    runtime = manager.runs[created["run_id"]]["runtime"]
    asyncio.run(runtime.task_observability.emit_run_event(
        created["run_id"],
        "task-events-session",
        "plan_created",
        plan_version=3,
        task_count=2,
        secret="must-not-be-exposed",
    ))

    response = client.get(f"/v1/agents/runs/{created['run_id']}/events")

    assert response.status_code == 200
    payload = response.json()
    assert payload["events"][0]["event_type"] == "plan_created"
    assert payload["events"][0]["metadata"]["plan_version"] == 3
    assert "secret" not in response.text
    assert "must-not-be-exposed" not in response.text


def test_run_response_includes_all_pending_task_summaries(monkeypatch):
    client, manager = _client(
        monkeypatch,
        lambda session_id: _runtime(CompleteAgent()),
        identity={"client_id": "admin", "token_id": "admin", "role": "admin"},
    )
    created = client.post(
        "/v1/agents/runs",
        json={"query": "hello", "session_id": "pending-list-session", "background": False},
    ).json()
    runtime = manager.runs[created["run_id"]]["runtime"]
    runtime.state.status = RuntimeStatus.WAITING_HUMAN
    runtime.state.context["pending_tasks"] = [
        {
            "pending_id": "pending-a",
            "execution_id": "pending-a",
            "task_id": "task-a",
            "agent_name": "task_mcp",
            "kind": "tool_approval",
            "tool": "write_file",
            "description": "Write a file",
            "expires_at": 9999999999,
        },
        {
            "pending_id": "pending-b",
            "execution_id": "pending-b",
            "task_id": "task-b",
            "agent_name": "task_skill",
            "kind": "client_execution_required",
            "description": "Read a local file",
            "expires_at": 9999999999,
        },
    ]

    response = client.get(f"/v1/agents/runs/{created['run_id']}")

    assert response.status_code == 200
    payload = response.json()
    assert [item["pending_id"] for item in payload["pending_tasks"]] == ["pending-a", "pending-b"]
    assert "arguments" not in response.text


def test_client_result_selects_matching_pending_task_when_other_task_waits_for_human():
    from interfaces.http.routes.agent_routes import ClientExecutionResultRequest

    manager = agent_routes.AgentRunManager()
    runtime = AgentRuntime(None, max_iterations=5)
    runtime.session_id = "session-1"
    runtime.state.status = RuntimeStatus.WAITING_HUMAN
    runtime.state.context["pending_tasks"] = [
        {
            "pending_id": "human-pending",
            "execution_id": "human-pending",
            "kind": "tool_approval",
            "client_id": "client-1",
        },
        {
            "pending_id": "client-pending",
            "execution_id": "client-execution-2",
            "kind": "client_execution_required",
            "client_id": "client-1",
            "required_capability": "filesystem",
        },
    ]
    captured = {}

    async def handle_client_result(**kwargs):
        captured.update(kwargs)

    async def save_record(record):
        return record

    runtime.handle_client_result = handle_client_result
    manager._save_updated_record = save_record
    manager.runs["run-1"] = {
        "run_id": "run-1",
        "session_id": "session-1",
        "client_id": "client-1",
        "runtime": runtime,
        "runtime_state": runtime.state.to_dict(),
    }

    result = asyncio.run(manager.submit_client_result(
        "run-1",
        ClientExecutionResultRequest(
            session_id="session-1",
            execution_id="client-execution-2",
            success=True,
            data={"ok": True},
        ),
        client_id="client-1",
        client_identity={"client_id": "client-1", "role": "admin"},
    ))

    assert result["run_id"] == "run-1"
    assert captured["execution_id"] == "client-execution-2"
    assert captured["result_data"] == {"ok": True}


def test_task_events_sse_stream_emits_safe_lifecycle_events(monkeypatch):
    import asyncio

    client, manager = _client(
        monkeypatch,
        lambda session_id: _runtime(CompleteAgent()),
        identity={"client_id": "admin", "token_id": "admin", "role": "admin"},
    )
    created = client.post(
        "/v1/agents/runs",
        json={"query": "hello", "session_id": "task-events-stream-session", "background": False},
    ).json()
    runtime = manager.runs[created["run_id"]]["runtime"]
    asyncio.run(runtime.task_observability.emit_run_event(
        created["run_id"],
        "task-events-stream-session",
        "task_completed",
        task_count=2,
        secret="must-not-be-exposed",
    ))

    response = client.get(f"/v1/agents/runs/{created['run_id']}/events/stream")

    assert response.status_code == 200
    assert "text/event-stream" in response.headers["content-type"]
    assert "event: task_completed" in response.text
    assert "data:" in response.text
    assert "must-not-be-exposed" not in response.text
