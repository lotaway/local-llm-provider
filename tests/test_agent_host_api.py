import asyncio
import json
import time
import threading
import uuid

from fastapi import FastAPI
from fastapi.testclient import TestClient

from clients.agents.agent_base import AgentResult, AgentStatus
from clients.agents.agent_runtime import AgentRuntime
from clients.agents.runtime_factory import RuntimeFactory
from clients.agents.runtime_state import RuntimeStatus
from interfaces.http.routes import agent_routes
from session_test_support import stub_conversation_services


class CompleteAgent:
    name = "qa"

    async def execute(self, *args, **kwargs):
        return AgentResult(AgentStatus.COMPLETE, "ok")


class WaitAgent:
    name = "qa"

    async def execute(self, input_data, context, *args, **kwargs):
        decision = context.get("human_decision")
        if isinstance(decision, dict):
            return AgentResult(AgentStatus.SUCCESS, "approved" if decision.get("approved") else "rejected")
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

    async def execute(self, input_data, context, *args, **kwargs):
        if isinstance(context.get("human_decision"), dict):
            return AgentResult(AgentStatus.SUCCESS, "authorized")
        return AgentResult(
            AgentStatus.NEEDS_HUMAN,
            {"kind": "mcp_auth_required", "action": "mcp_auth_required", "provider": "github", "tool": "push", "task": "t", "arguments": {}},
            next_agent="planning",
        )


def _runtime(agent):
    class PlanningAgent:
        async def execute(self, input_data, context, private_context, stream_callback=None):
            return AgentResult(AgentStatus.SUCCESS, {
                "completed": False,
                "plan": [{
                    "task_id": "T1",
                    "description": str(input_data),
                    "agent_type": "llm",
                    "dependencies": [],
                    "timeout_seconds": 60,
                    "output_schema": {"type": "string"},
                }],
            })

    runtime = AgentRuntime(None, max_iterations=5)
    runtime.register_agent("planning", PlanningAgent())
    runtime.register_agent("task_llm", agent)
    runtime.register_agent("qa", CompleteAgent())
    RuntimeFactory._setup_orchestration(runtime, None, None)
    return runtime


def _stub_session_service(monkeypatch):
    return stub_conversation_services(monkeypatch)


def _client(monkeypatch, runtime_factory, message_service=None, identity=None, manager=None):
    if message_service is None:
        _stub_session_service(monkeypatch)
    manager = manager or agent_routes.AgentRunManager()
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


def _orchestrated_runtime(session_id, prefix):
    class PlanningAgent:
        async def execute(self, input_data, context, private_context, stream_callback=None):
            return AgentResult(AgentStatus.SUCCESS, {
                "completed": False,
                "plan": [
                    {
                        "task_id": "T1",
                        "description": "language result",
                        "agent_type": "llm",
                        "dependencies": [],
                        "timeout_seconds": 60,
                        "output_schema": {"type": "string"},
                    },
                    {
                        "task_id": "T2",
                        "description": "retrieval result",
                        "agent_type": "rag",
                        "dependencies": [],
                        "timeout_seconds": 60,
                        "output_schema": {"type": "string"},
                    },
                ],
            })

    class TaskAgent:
        def __init__(self, answer):
            self.answer = answer

        async def execute(self, input_data, context, private_context, stream_callback=None):
            return AgentResult(AgentStatus.SUCCESS, self.answer)

    class PermissionManager:
        def check_permission(self, permission):
            return {"allowed": True, "needs_human": False}

    runtime = AgentRuntime(None, max_iterations=5, session_id=session_id)
    runtime.register_agent("qa", CompleteAgent())
    runtime.register_agent("planning", PlanningAgent())
    runtime.register_agent("task_llm", TaskAgent(f"{prefix}-llm"))
    runtime.register_agent("task_rag", TaskAgent(f"{prefix}-rag"))
    runtime.state.context.update({
        "authorized_capabilities": [],
        "capabilities": [],
        "planning_hints": {"capabilities": []},
        "planning_policy": {"max_tasks": 4},
        "orchestration_policy": {
            "enabled": True,
            "max_tasks": 4,
            "max_parallel_tasks": 2,
            "max_replans": 1,
            "max_validation_repairs": 1,
            "total_timeout_seconds": 300,
        },
        "runtime_environment_version": "1",
    })
    RuntimeFactory._setup_orchestration(runtime, None, PermissionManager())
    runtime.initialize()
    return runtime


def test_final_message_persistence_failure_recovers_on_idempotent_replay(monkeypatch):
    messages = _stub_session_service(monkeypatch)
    original_append = messages.append
    attempts = 0

    def flaky_append(draft):
        nonlocal attempts
        attempts += 1
        if attempts == 2:
            raise RuntimeError("temporary Conversation persistence failure")
        return original_append(draft)

    monkeypatch.setattr(messages, "append", flaky_append)

    def runtime_factory(session_id):
        runtime = AgentRuntime(None, max_iterations=3)
        runtime.register_agent("qa", CompleteAgent())
        return runtime

    client, manager = _client(
        monkeypatch,
        runtime_factory,
        messages,
        {"client_id": "admin", "token_id": "admin", "role": "admin"},
    )
    payload = {
        "query": "complete request",
        "session_id": "final-message-recovery",
        "background": False,
        "idempotency_key": "final-message-recovery-key",
    }

    first = client.post("/v1/agents/runs", json=payload)

    assert first.status_code == 503
    record = next(iter(manager.runs.values()))
    assert record["state"].status == RuntimeStatus.COMPLETED
    assert "final_message_id" not in record

    replay = client.post("/v1/agents/runs", json=payload)

    assert replay.status_code == 200
    assert replay.json()["final_message_id"]
    assert attempts == 4
    assert len([item for item in messages.messages.values() if item.role.value == "assistant"]) == 1


def test_planner_clarification_is_persisted_as_final_assistant_message(monkeypatch):
    from application.orchestration.orchestrator import MultiAgentOrchestrator, OrchestrationPolicy
    from application.orchestration.planning import PlanOutput

    messages = _stub_session_service(monkeypatch)
    question = "Which deployment environment should I target?"

    def runtime_factory(session_id):
        runtime = AgentRuntime(None, max_iterations=3, session_id=session_id)
        runtime.register_agent("qa", CompleteAgent())
        runtime.register_agent("task_llm", CompleteAgent())
        runtime.register_agent("task_rag", CompleteAgent())
        runtime.initialize({
            "orchestration_policy": {
                "max_tasks": 4,
                "max_parallel_tasks": 2,
            },
            "session_id": session_id,
        })

        def bind():
            runtime.orchestrator = MultiAgentOrchestrator(
                OrchestrationPolicy(),
                planner=lambda request: PlanOutput(
                    fallback_reason="planner_clarification",
                    final_answer=question,
                ),
            )

        runtime._orchestration_binder = bind
        return runtime

    client, manager = _client(
        monkeypatch,
        runtime_factory,
        messages,
        {"client_id": "admin", "token_id": "admin", "role": "admin"},
    )
    response = client.post(
        "/v1/agents/runs",
        json={
            "query": "configure deployment",
            "session_id": "planner-clarification",
            "background": False,
            "idempotency_key": "planner-clarification-key",
        },
    )

    assert response.status_code == 200
    assert response.json()["status"] == "completed"
    persisted = [item for item in messages.messages.values() if item.role.value == "assistant"]
    assert len(persisted) == 1
    assert persisted[0].content == question


def test_orchestrated_host_run_writes_one_final_message_and_isolates_session_runs(monkeypatch):
    messages = _stub_session_service(monkeypatch)
    runtimes = []

    def create_runtime(session_id):
        runtime = _orchestrated_runtime(session_id, f"run-{len(runtimes) + 1}")
        runtimes.append(runtime)
        return runtime

    client, _ = _client(
        monkeypatch,
        create_runtime,
        messages,
        {"client_id": "admin", "token_id": "admin", "role": "admin"},
    )

    first = client.post(
        "/v1/agents/runs",
        json={"query": "compare sources one", "session_id": "shared-session", "background": False, "idempotency_key": "orchestrated-one"},
    ).json()
    runtimes[0].state.context["private_contexts"] = {"task_llm": {"private_marker": "first-run"}}

    second = client.post(
        "/v1/agents/runs",
        json={"query": "compare sources two", "session_id": "shared-session", "background": False, "idempotency_key": "orchestrated-two"},
    ).json()

    assert first["status"] == "completed"
    assert second["status"] == "completed"
    assert first["final_message_id"]
    assert second["final_message_id"]
    assert first["run_id"] != second["run_id"]
    assert runtimes[0].task_pending_registry is not runtimes[1].task_pending_registry
    assert runtimes[0].orchestration_dispatcher is not runtimes[1].orchestration_dispatcher
    assert runtimes[1].state.context["run_id"] == second["run_id"]
    assert "private_contexts" not in runtimes[1].state.context

    for run, prefix in ((first, "run-1"), (second, "run-2")):
        key = f"run:{run['run_id']}:assistant:final:v1"
        message = messages.messages[("shared-session", "admin", key)]
        assert message.role.value == "assistant"
        assert message.content == f"{prefix}-llm\n\n{prefix}-rag"
        assistant_messages = [
            item for (session_id, owner_id, message_key), item in messages.messages.items()
            if session_id == "shared-session"
            and owner_id == "admin"
            and message_key.startswith(f"run:{run['run_id']}:assistant:")
        ]
        assert len(assistant_messages) == 1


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
        json={"query": "hello", "session_id": "s1", "background": False, "idempotency_key": "decision-run"},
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
        json={"query": "hello", "session_id": "s1", "background": False},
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

    created = client.post("/v1/agents/runs", json={"query": "hello", "session_id": "s1", "background": False}).json()
    pending_id = created["pending"]["pending_id"]
    res = client.post(
        f"/v1/agents/runs/{created['run_id']}/decisions",
        json={"session_id": "s1", "pending_id": pending_id, "decision": "authorization_completed"},
    )
    assert res.status_code in (400, 409)
    run = client.get(f"/v1/agents/runs/{created['run_id']}").json()
    assert run["status"] == "waiting_human"
    assert run["pending"]["pending_id"] == pending_id


def test_run_orchestration_policy_reaches_runtime_through_http(monkeypatch):
    created = []

    def runtime_factory(session_id):
        runtime = AgentRuntime(None, max_iterations=3)
        runtime.register_agent("qa", CompleteAgent())
        created.append(runtime)
        return runtime

    client, _ = _client(monkeypatch, runtime_factory)
    response = client.post(
        "/v1/agents/runs",
        json={
            "query": "simple request",
            "background": False,
            "context": {
                "orchestration_request_policy": {
                    "allowed_agents": ["task_mcp"],
                    "max_tasks": 128,
                },
            },
            "orchestration_policy": {
                "allowed_agents": ["task_llm"],
                "max_tasks": 4,
            },
        },
    )

    assert response.status_code == 200
    assert len(created) == 1
    policy = created[0].state.context["orchestration_request_policy"]
    assert policy["allowed_agents"] == ["task_llm"]
    assert policy["max_tasks"] == 4
    assert "max_parallel_tasks" not in policy
    assert "max_parallel_tasks_per_agent" not in policy
    assert "mode" not in policy


def test_run_request_accepts_bounded_orchestration_policy():
    request = agent_routes.RunRequest.model_validate({
        "query": "compare two sources",
        "orchestration_policy": {
            "allowed_agents": ["task_llm", "task_rag"],
            "max_tasks": 8,
        },
    })

    assert not hasattr(request.orchestration_policy, "mode")
    assert request.orchestration_policy.allowed_agents == ["task_llm", "task_rag"]
    assert request.orchestration_policy.max_tasks == 8


def test_run_request_rejects_invalid_orchestration_agent_policy():
    import pytest

    with pytest.raises(ValueError, match="orchestration_agent_names_must_be_unique"):
        agent_routes.RunRequest.model_validate({
            "query": "compare two sources",
            "orchestration_policy": {"allowed_agents": ["task_llm", "task_llm"]},
        })

    with pytest.raises(ValueError):
        agent_routes.RunRequest.model_validate({
            "query": "compare two sources",
            "orchestration_policy": {"max_parallel_tasks": 3},
        })

    with pytest.raises(ValueError):
        agent_routes.RunRequest.model_validate({
            "query": "compare two sources",
            "orchestration_policy": {"max_parallel_tasks_per_agent": 1},
        })


def test_client_active_run_admission_limit_applies_across_sessions(monkeypatch):
    monkeypatch.setenv("MAX_ACTIVE_RUNS_PER_CLIENT", "1")
    monkeypatch.setenv("MAX_ACTIVE_RUNS_GLOBAL", "10")
    messages = _stub_session_service(monkeypatch)
    client, _ = _client(
        monkeypatch,
        lambda session_id: _runtime(WaitAgent()),
        messages,
        {"client_id": "client-one", "token_id": "token-one", "role": "admin"},
    )

    first = client.post(
        "/v1/agents/runs",
        json={"query": "wait one", "session_id": "session-one", "background": False},
    )
    second = client.post(
        "/v1/agents/runs",
        json={"query": "wait two", "session_id": "session-two", "background": False},
    )

    assert first.status_code == 200
    assert first.json()["status"] == "waiting_human"
    assert second.status_code == 429
    assert second.json()["detail"] == "active_run_client_limit_exceeded"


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
    created = client.post("/v1/agents/runs", json={"query": "hello", "session_id": "s1", "background": False}).json()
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
    client, manager = _client(monkeypatch, lambda session_id: runtime)
    created = client.post("/v1/agents/runs", json={"query": "hello", "session_id": "s1", "background": False}).json()
    assert created["status"] == "waiting_human"
    assert runtime.state.context.get("pending_human_tool")
    res = client.post(f"/v1/agents/runs/{created['run_id']}/cancel")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "failed"
    assert runtime.state.context.get("pending_human_tool") is None
    assert runtime.state.context.get("pending_client_execution") is None
    assert runtime.state.context.get("pending_tasks") == []
    assert manager.runs[created["run_id"]]["state"].status == RuntimeStatus.FAILED


def test_rehydrated_runtime_rebinds_orchestration_services(monkeypatch):
    manager = agent_routes.AgentRunManager()
    runtime = AgentRuntime(None, max_iterations=3)
    runtime.state.status = RuntimeStatus.WAITING_HUMAN
    runtime.state.context.update({
        "run_id": "run-rebind",
        "session_id": "session-rebind",
        "pending_human_tool": {
            "pending_id": "pending-rebind",
            "orchestration": True,
        },
    })
    bound = []

    def bind():
        bound.append(runtime.state.context["run_id"])
        runtime.orchestrator = object()

    runtime._orchestration_binder = bind
    monkeypatch.setattr(manager, "create_runtime", lambda session_id: runtime)
    record = {
        "run_id": "run-rebind",
        "session_id": "session-rebind",
        "client_id": "client-rebind",
        "owner_id": "client-rebind",
        "runtime": None,
        "runtime_state": runtime.state.to_dict(),
        "stored_response": {"status": "waiting_human"},
    }

    restored = manager._rehydrate_runtime(record)

    assert restored is runtime
    assert bound == ["run-rebind"]
    assert runtime.orchestrator is not None


def test_orchestrated_multiple_pending_tasks_resume_after_host_restart(monkeypatch, tmp_path):
    from application.orchestration.orchestrator import MultiAgentOrchestrator, OrchestrationPolicy
    from application.orchestration.planning import PlanOutput
    from application.orchestration.task_dispatcher import AgentTaskDispatcher
    from application.runtime.task_result_aggregator import TaskResultAggregator

    _stub_session_service(monkeypatch)
    store = tmp_path / "orchestration-runs.json"
    monkeypatch.setenv("AGENT_RUN_STORE_PATH", str(store))
    plan = PlanOutput({
        "completed": False,
        "plan": [
            {
                "task_id": "T1",
                "description": "first independent task",
                "agent_type": "llm",
                "dependencies": [],
                "timeout_seconds": 60,
                "output_schema": {"type": "string"},
            },
            {
                "task_id": "T2",
                "description": "second independent task",
                "agent_type": "rag",
                "dependencies": [],
                "timeout_seconds": 60,
                "output_schema": {"type": "string"},
            },
        ],
    })
    runtimes = []

    class HumanThenSuccess:
        def __init__(self, name):
            self.name = name
            self.calls = 0

        async def execute(self, input_data, context, private_context, stream_callback=None):
            self.calls += 1
            if context.get("human_decision", {}).get("approved"):
                return AgentResult(
                    AgentStatus.SUCCESS,
                    f"{self.name}-completed",
                    metadata={"quality_score": 1.0},
                )
            return AgentResult(
                AgentStatus.NEEDS_HUMAN,
                {
                    "kind": "tool_approval",
                    "tool": f"{self.name}.approve",
                    "task": f"approve {self.name}",
                    "arguments": {},
                    "effect": "read",
                },
                metadata={"quality_score": 0.0},
            )

    def factory(session_id):
        runtime = AgentRuntime(None, max_iterations=5, session_id=session_id)
        llm = HumanThenSuccess("llm")
        rag = HumanThenSuccess("rag")
        runtime.register_agent("qa", CompleteAgent())
        runtime.register_agent("task_llm", llm)
        runtime.register_agent("task_rag", rag)
        runtime.initialize({
            "orchestration_policy": {
            },
            "planning_policy": {"max_tasks": 4},
            "session_id": session_id,
        })

        def bind():
            run_id = str(runtime.state.context.get("run_id") or "")
            if not run_id:
                return
            dispatcher = AgentTaskDispatcher(
                run_id,
                {"task_llm": llm, "task_rag": rag},
                session_id=session_id,
                runtime_context=dict(runtime.state.context),
            )
            runtime.orchestrator = MultiAgentOrchestrator(
                OrchestrationPolicy(),
                planner=lambda request: plan,
                dispatcher=dispatcher,
                pending_registry=runtime.task_pending_registry,
                observability=runtime.task_observability,
                session_id=session_id,
            )
            runtime.orchestration_dispatcher = dispatcher
            runtime.orchestration_result_aggregator = TaskResultAggregator(dispatcher.result_loader())

        runtime._orchestration_binder = bind
        runtime.test_agents = {"llm": llm, "rag": rag}
        runtimes.append(runtime)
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
    client = TestClient(app)
    created = client.post(
        "/v1/agents/runs",
        json={
            "query": "perform two independent tasks",
            "session_id": "orchestration-restart",
            "background": False,
            "idempotency_key": "orchestration-restart-initial",
        },
    ).json()

    assert created["status"] == "waiting_human"
    run_id = created["run_id"]
    pending_ids = [
        item["pending_id"]
        for item in manager.runs[run_id]["runtime"].state.context["orchestration_pending_tasks"]
    ]
    assert len(pending_ids) == 2

    first = client.post(
        f"/v1/agents/runs/{run_id}/decisions",
        json={
            "session_id": "orchestration-restart",
            "pending_id": pending_ids[0],
            "decision": "approve",
        },
    )
    assert first.status_code == 200
    assert first.json()["status"] == "waiting_human"

    manager2 = agent_routes.AgentRunManager()
    monkeypatch.setattr(manager2, "create_runtime", factory)
    monkeypatch.setattr(agent_routes, "manager", manager2)
    app2 = FastAPI()

    @app2.middleware("http")
    async def inject_admin_identity_after_restart(request, call_next):
        request.state.client_identity = {"client_id": "admin", "token_id": "admin", "role": "admin"}
        return await call_next(request)

    app2.include_router(agent_routes.router)
    client2 = TestClient(app2)
    recovered = client2.get(f"/v1/agents/runs/{run_id}").json()

    assert recovered["status"] == "waiting_human"
    second = client2.post(
        f"/v1/agents/runs/{run_id}/decisions",
        json={
            "session_id": "orchestration-restart",
            "pending_id": pending_ids[1],
            "decision": "approve",
        },
    )

    assert second.status_code == 200
    assert second.json()["status"] == "completed"
    assert runtimes[-1].test_agents["llm"].calls == 0
    assert runtimes[-1].test_agents["rag"].calls == 1


def test_host_restart_preserves_replan_pending_and_run_budgets(monkeypatch, tmp_path):
    from application.orchestration.orchestrator import MultiAgentOrchestrator, OrchestrationPolicy
    from application.orchestration.planning import PlanOutput
    from application.orchestration.task_dispatcher import AgentTaskDispatcher
    from application.runtime.llm_budget import LLMCallBudget
    from application.runtime.task_result_aggregator import TaskResultAggregator
    from application.runtime.tool_call_budget import ToolCallBudget
    import asyncio

    messages = _stub_session_service(monkeypatch)
    monkeypatch.setenv("AGENT_RUN_STORE_PATH", str(tmp_path / "replan-pending-runs.json"))
    planner_calls = []
    runtimes = []

    class ReplanWaitAgent:
        name = "task_llm"

        def __init__(self, tool_budget):
            self.tool_budget = tool_budget
            self.calls = []

        async def execute(self, input_data, context, private_context, stream_callback=None):
            task_id = context["task_execution_request"]["task_id"]
            self.calls.append((task_id, bool(context.get("human_decision"))))
            assert self.tool_budget.reserve()
            if task_id == "T3" and not context.get("human_decision"):
                return AgentResult(
                    AgentStatus.NEEDS_HUMAN,
                    {
                        "kind": "tool_approval",
                        "tool": "task_llm.approve",
                        "task": "approve replacement task",
                        "arguments": {},
                        "effect": "read",
                    },
                )
            return AgentResult(AgentStatus.SUCCESS, f"{task_id}-output")

    class ProviderFailureAgent:
        name = "task_rag"

        def __init__(self, tool_budget):
            self.tool_budget = tool_budget

        async def execute(self, input_data, context, private_context, stream_callback=None):
            assert self.tool_budget.reserve()
            return AgentResult(
                AgentStatus.FAILURE,
                None,
                "provider timed out",
                metadata={"error_code": "provider_timeout"},
            )

    def factory(session_id):
        runtime = AgentRuntime(None, max_iterations=5, session_id=session_id)
        token_counter = type("TokenCounter", (), {
            "count_messages": lambda self, messages, model_id=None: 5,
            "count_text": lambda self, value, model_id=None: 4,
        })()
        llm_budget = LLMCallBudget(
            token_counter,
            max_requests=2,
            max_total_tokens=100,
            max_concurrency=2,
            max_output_tokens=10,
            timeout_seconds=2,
            allowed_model_ids=["test-model"],
        )
        tool_budget = ToolCallBudget(4)
        runtime.llm_budget = llm_budget
        runtime.tool_call_budget = tool_budget
        llm = ReplanWaitAgent(tool_budget)
        rag = ProviderFailureAgent(tool_budget)
        runtime.register_agent("qa", CompleteAgent())
        runtime.register_agent("task_llm", llm)
        runtime.register_agent("task_rag", rag)
        runtime.initialize({
            "orchestration_policy": {
                "max_tasks": 4,
                "max_parallel_tasks": 2,
                "max_replans": 1,
                "total_timeout_seconds": 600,
            },
            "session_id": session_id,
        })

        async def planner(request):
            async def invoke():
                return "plan"

            await llm_budget.execute(
                [{"role": "user", "content": request.original_query}],
                invoke,
                "test-model",
            )
            planner_calls.append(request)
            if len(planner_calls) == 1:
                return PlanOutput({"completed": False, "plan": [
                    {
                        "task_id": "T1",
                        "description": "completed branch",
                        "agent_type": "llm",
                        "dependencies": [],
                        "retry_policy": {"max_attempts": 1, "backoff_seconds": 0, "max_backoff_seconds": 0},
                        "timeout_seconds": 60,
                        "output_schema": {"type": "string"},
                    },
                    {
                        "task_id": "T2",
                        "description": "provider failure branch",
                        "agent_type": "rag",
                        "dependencies": [],
                        "retry_policy": {"max_attempts": 1, "backoff_seconds": 0, "max_backoff_seconds": 0},
                        "timeout_seconds": 60,
                        "output_schema": {"type": "string"},
                    },
                ]})
            return PlanOutput({"completed": False, "plan": [
                {
                    "task_id": "T3",
                    "description": "replacement branch requiring approval",
                    "agent_type": "llm",
                    "dependencies": [],
                    "timeout_seconds": 60,
                    "output_schema": {"type": "string"},
                },
            ]})

        def bind():
            run_id = str(runtime.state.context.get("run_id") or "")
            if not run_id:
                return
            dispatcher = AgentTaskDispatcher(
                run_id,
                {"task_llm": llm, "task_rag": rag},
                session_id=session_id,
                runtime_context=dict(runtime.state.context),
                llm_budget=llm_budget,
            )
            runtime.orchestrator = MultiAgentOrchestrator(
                OrchestrationPolicy(
                    max_tasks=4,
                    max_parallel_tasks=2,
                    max_replans=1,
                    total_timeout_seconds=600,
                ),
                planner=planner,
                dispatcher=dispatcher,
                pending_registry=runtime.task_pending_registry,
                observability=runtime.task_observability,
                session_id=session_id,
            )
            runtime.orchestration_dispatcher = dispatcher
            runtime.orchestration_result_aggregator = TaskResultAggregator(dispatcher.result_loader())

        runtime._orchestration_binder = bind
        runtime.test_budgets = {"llm": llm_budget, "tool": tool_budget}
        runtime.test_agents = {"llm": llm, "rag": rag}
        runtimes.append(runtime)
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
    client = TestClient(app)
    created = client.post(
        "/v1/agents/runs",
        json={
            "query": "complete one branch and recover the replacement",
            "session_id": "replan-pending-restart",
            "background": False,
            "idempotency_key": "replan-pending-restart-key",
        },
    )

    assert created.status_code == 200
    assert created.json()["status"] == "waiting_human"
    run_id = created.json()["run_id"]
    pending_id = manager.runs[run_id]["runtime"].state.context["pending_human_tool"]["pending_id"]
    assert len(planner_calls) == 2
    assert len(manager.runs[run_id]["runtime"].orchestrator.replan_records) == 1
    assert manager.runs[run_id]["runtime"].llm_budget.snapshot()["requests"] == 2
    assert manager.runs[run_id]["runtime"].tool_call_budget.used == 3

    manager2 = agent_routes.AgentRunManager()
    monkeypatch.setattr(manager2, "create_runtime", factory)
    monkeypatch.setattr(agent_routes, "manager", manager2)
    app2 = FastAPI()

    @app2.middleware("http")
    async def inject_admin_identity_after_restart(request, call_next):
        request.state.client_identity = {"client_id": "admin", "token_id": "admin", "role": "admin"}
        return await call_next(request)

    app2.include_router(agent_routes.router)
    client2 = TestClient(app2)
    recovered = client2.get(f"/v1/agents/runs/{run_id}")

    assert recovered.status_code == 200
    assert recovered.json()["status"] == "waiting_human"
    resumed = client2.post(
        f"/v1/agents/runs/{run_id}/decisions",
        json={
            "session_id": "replan-pending-restart",
            "pending_id": pending_id,
            "decision": "approve",
        },
    )

    assert resumed.status_code == 200
    assert resumed.json()["status"] == "completed"
    assert len(planner_calls) == 2
    assert runtimes[-1].llm_budget.snapshot()["requests"] == 2
    assert runtimes[-1].tool_call_budget.used == 4
    assert runtimes[-1].test_agents["llm"].calls == [("T3", True)]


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
    created = c.post("/v1/agents/runs", json={"query": "hello", "session_id": "s1", "background": False, "idempotency_key": "restart-initial"}).json()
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
    created = c.post("/v1/agents/runs", json={"query": "hello", "session_id": "s1", "background": False, "idempotency_key": "restart-session-initial"}).json()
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


def test_host_shutdown_drains_all_background_runs_and_closes_each_runtime():
    import asyncio

    manager = agent_routes.AgentRunManager()
    manager.store_enabled = False
    cancelled = []

    class Runtime:
        def __init__(self, run_id):
            self.run_id = run_id
            self.closed = False

        async def aclose(self):
            self.closed = True

    runtimes = [Runtime("run-one"), Runtime("run-two")]

    async def background(run_id):
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.append(run_id)
            raise

    async def run():
        for runtime in runtimes:
            manager.runs[runtime.run_id] = {"run_id": runtime.run_id, "runtime": runtime}
            manager.tasks[runtime.run_id] = asyncio.create_task(background(runtime.run_id))

        await asyncio.sleep(0)
        await manager.shutdown()

    asyncio.run(run())

    assert sorted(cancelled) == ["run-one", "run-two"]
    assert all(runtime.closed for runtime in runtimes)
    assert manager.tasks == {}


def test_get_run_persists_all_expired_pending_cleanup_after_host_restart(monkeypatch, tmp_path):
    monkeypatch.setenv("AGENT_RUN_STORE_PATH", str(tmp_path / "expired-run.json"))
    manager = agent_routes.AgentRunManager()
    record = {
        "run_id": "run-expired-host",
        "session_id": "session-expired-host",
        "client_id": "client-expired-host",
        "owner_id": "client-expired-host",
        "runtime": None,
        "runtime_state": {
            "status": "waiting_human",
            "error_message": "",
            "context": {
                "run_id": "run-expired-host",
                "session_id": "session-expired-host",
                "pending_human_tool": {"pending_id": "pending-expired-host"},
                "pending_tasks": [{"pending_id": "pending-expired-host"}],
                "orchestration_pending_tasks": [{"pending_id": "pending-expired-host"}],
                "orchestration_waiting_task_ids": ["T1"],
                "orchestration_status": "waiting_human",
                "task_pending_records": [{
                    "run_id": "run-expired-host",
                    "task_id": "T1",
                    "agent_name": "task_llm",
                    "pending_id": "pending-expired-host",
                    "execution_id": "pending-expired-host",
                    "execution_subject": "client-expired-host",
                    "kind": "operation_approval",
                    "payload": {"tool": "read", "effect": "read"},
                    "status": "pending",
                    "created_at": time.time() - 120,
                    "expires_at": time.time() - 60,
                }],
            },
        },
        "stored_response": {
            "status": "waiting_human",
            "state": {"status": "waiting_human", "error_message": ""},
        },
        "orchestration": {
            "status": "waiting_human",
            "task_count": 1,
            "completed_count": 0,
            "failed_count": 0,
            "skipped_count": 0,
            "waiting_human_count": 1,
            "waiting_client_count": 0,
        },
        "tasks": [{
            "task_id": "T1",
            "agent_name": "task_llm",
            "status": "waiting_human",
            "progress": 50,
            "error_summary": "",
        }],
    }
    manager.runs[record["run_id"]] = record
    manager.session_latest[record["session_id"]] = record["run_id"]
    assert manager._save_store()

    recovered = agent_routes.AgentRunManager()
    recovered.create_runtime = lambda session_id: AgentRuntime(None, max_iterations=3)
    recovered._bind_runtime_persistence = lambda runtime: None
    response = recovered.get_run(record["run_id"], client_id=record["client_id"])

    assert response["status"] == "failed"
    assert response["orchestration"]["status"] == "failed"
    assert response["tasks"][0]["status"] == "failed"
    assert response["tasks"][0]["error_summary"] == "pending_expired"
    persisted = recovered.runs[record["run_id"]]
    assert persisted["runtime_state"]["status"] == "failed"
    assert persisted["runtime_state"]["error_message"] == "pending_expired"
    assert persisted["runtime_state"]["context"]["task_pending_records"][0]["status"] == "expired"
    assert persisted["runtime_state"]["context"]["pending_tasks"] == []
    assert persisted["runtime_state"]["context"]["orchestration_pending_tasks"] == []
    assert persisted["runtime_state"]["context"]["orchestration_waiting_task_ids"] == []
    assert persisted["runtime_state"]["context"].get("pending_human_tool") is None

    after_restart = agent_routes.AgentRunManager()
    assert after_restart.runs[record["run_id"]]["runtime_state"]["status"] == "failed"
    assert after_restart.runs[record["run_id"]]["tasks"][0]["status"] == "failed"


def test_cancel_recovered_run_cancels_pending_task_projection():
    import asyncio

    manager = agent_routes.AgentRunManager()
    manager.store_enabled = False
    record = {
        "run_id": "run-cancel-recovered",
        "session_id": "session-cancel-recovered",
        "client_id": "client-cancel",
        "owner_id": "client-cancel",
        "runtime": None,
        "runtime_state": {
            "status": "waiting_human",
            "context": {
                "pending_human_tool": {"pending_id": "pending-one"},
                "task_pending_records": [
                    {"task_id": "T1", "pending_id": "pending-one", "status": "pending"},
                    {"task_id": "T2", "pending_id": "pending-two", "status": "claimed"},
                ],
                "orchestration_pending_tasks": [{"pending_id": "pending-one"}],
                "orchestration_waiting_task_ids": ["T1", "T2"],
            },
        },
        "stored_response": {
            "status": "waiting_human",
            "state": {"status": "waiting_human"},
        },
        "orchestration": {
            "status": "waiting_human",
            "task_count": 2,
            "completed_count": 0,
            "failed_count": 0,
            "waiting_human_count": 2,
            "waiting_client_count": 0,
        },
        "tasks": [
            {"task_id": "T1", "status": "waiting_human", "progress": 50},
            {"task_id": "T2", "status": "running", "progress": 50},
        ],
    }
    manager.runs[record["run_id"]] = record

    response = asyncio.run(manager.cancel_run(
        record["run_id"],
        client_id="client-cancel",
    ))

    assert response["status"] == "failed"
    assert response["orchestration"]["status"] == "cancelled"
    assert response["orchestration"]["waiting_human_count"] == 0
    assert [task["status"] for task in response["tasks"]] == ["cancelled", "cancelled"]
    assert response["tasks"][1]["error_summary"] == "side_effect_uncertain"
    assert [item["status"] for item in record["runtime_state"]["context"]["task_pending_records"]] == [
        "cancelled",
        "cancelled",
    ]
    assert record["runtime_state"]["context"]["task_pending_records"][1]["task_outcome"]["side_effect_state"] == "uncertain"
    assert record["runtime_state"]["context"]["orchestration_pending_tasks"] == []
    assert record["runtime_state"]["context"]["orchestration_waiting_task_ids"] == []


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
    assert res.json()["status"] == "failed"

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
                "initial_input": "resume this run",
                "orchestration_resume_snapshot": {
                    "schema_version": 2,
                    "dag": {},
                },
            },
        },
    }

    assert manager._rehydrate_runtime(record) is None
    response = manager._response(record)

    assert response["status"] == "failed"
    assert response["state"]["error_message"] == "Runtime reconstruction failed (RuntimeError)"
    assert record["runtime_state"] is None


def test_non_resumable_active_run_is_marked_failed(monkeypatch):
    manager = agent_routes.AgentRunManager()
    calls = []
    monkeypatch.setattr(manager, "create_runtime", lambda session_id: calls.append(session_id))

    record = {
        "run_id": "legacy-run",
        "session_id": "legacy-session",
        "client_id": "client-1",
        "runtime": None,
        "runtime_state": {
            "status": "waiting_client",
            "context": {
                "initial_input": "legacy request",
                "pending_client_execution": {
                    "execution_id": "legacy-exec",
                    "expires_at": 9999999999,
                },
            },
        },
    }

    assert manager._rehydrate_runtime(record) is None
    response = manager._response(record)

    assert calls == []
    assert response["status"] == "failed"
    assert response["state"]["error_message"] == "Run recovery snapshot is missing or unsupported"
    assert record["runtime_state"] is None


def test_run_events_endpoint_supports_cursor_and_sanitizes_payload(monkeypatch):
    client, manager = _client(
        monkeypatch,
        lambda session_id: _runtime(CompleteAgent()),
    )
    manager.runs["run-events"] = {
        "run_id": "run-events",
        "session_id": "session-events",
        "client_id": "client-1",
        "events": [
            {
                "event_id": "event-1",
                "run_id": "run-events",
                "session_id": "session-events",
                "task_id": "task-1",
                "agent_name": "task_llm",
                "event_type": "task_started",
                "timestamp": 1.0,
                "status": "running",
                "duration_ms": None,
                "queue_wait_ms": 2.0,
                "error_code": None,
                "retry_count": 0,
                "metadata": {"tool_name": "search"},
            },
            {
                "event_id": "event-2",
                "run_id": "run-events",
                "session_id": "session-events",
                "task_id": "task-1",
                "agent_name": "task_llm",
                "event_type": "task_failed",
                "timestamp": 2.0,
                "status": "failed",
                "duration_ms": 10.0,
                "queue_wait_ms": 2.0,
                "error_code": "provider_timeout",
                "retry_count": 1,
                "metadata": {"error_code": "provider_timeout"},
            },
        ],
    }

    first = client.get("/v1/agents/runs/run-events/events?limit=1").json()
    second = client.get(
        "/v1/agents/runs/run-events/events?after_event_id=event-1"
    ).json()

    assert [event["event_id"] for event in first["events"]] == ["event-1"]
    assert first["has_more"] is True
    assert first["next_event_id"] == "event-1"
    assert [event["event_id"] for event in second["events"]] == ["event-2"]
    assert second["cursor_expired"] is False


def test_run_events_endpoint_rejects_cross_client_access(monkeypatch):
    client, manager = _client(
        monkeypatch,
        lambda session_id: _runtime(CompleteAgent()),
    )
    manager.runs["run-events"] = {
        "run_id": "run-events",
        "session_id": "session-events",
        "client_id": "owner-1",
        "events": [],
    }

    response = client.get("/v1/agents/runs/run-events/events")

    assert response.status_code == 403


def test_runtime_event_sink_persists_safe_task_events(monkeypatch):
    client, manager = _client(
        monkeypatch,
        lambda session_id: _runtime(CompleteAgent()),
    )
    runtime = _runtime(CompleteAgent())
    manager.runs["run-events"] = {
        "run_id": "run-events",
        "session_id": "session-events",
        "client_id": "client-1",
        "events": [],
    }
    manager._bind_runtime_persistence(runtime)

    async def run():
        await runtime.task_observability.emit_run(
            "run_failed",
            "run-events",
            "session-events",
            error_code="provider_timeout:private message",
        )
        await runtime.task_observability.flush()

    asyncio.run(run())

    event = manager.runs["run-events"]["events"][0]
    assert event["event_type"] == "run_failed"
    assert event["error_code"] == "provider_timeout"
    assert "private message" not in str(event)



def test_final_message_store_failure_recovers_on_idempotent_replay(monkeypatch):
    messages = _stub_session_service(monkeypatch)

    def runtime_factory(session_id):
        runtime = AgentRuntime(None, max_iterations=3)
        runtime.register_agent("qa", CompleteAgent())
        return runtime

    client, manager = _client(
        monkeypatch,
        runtime_factory,
        messages,
        {"client_id": "admin", "token_id": "admin", "role": "admin"},
    )
    manager.store_enabled = True
    save_attempts = 0

    def flaky_save_store():
        nonlocal save_attempts
        save_attempts += 1
        return save_attempts != 4

    monkeypatch.setattr(manager, "_save_store", flaky_save_store)
    payload = {
        "query": "complete request",
        "session_id": "final-message-store-recovery",
        "background": False,
        "idempotency_key": "final-message-store-recovery-key",
    }

    first = client.post("/v1/agents/runs", json=payload)

    assert first.status_code == 503
    assert len([item for item in messages.messages.values() if item.role.value == "assistant"]) == 1

    replay = client.post("/v1/agents/runs", json=payload)

    assert replay.status_code == 200
    assert replay.json()["final_message_id"]
    assert save_attempts == 5
    assert len([item for item in messages.messages.values() if item.role.value == "assistant"]) == 1



def test_shutdown_and_recovery_reconcile_final_message_without_downgrading_completed_run(monkeypatch, tmp_path):
    messages = _stub_session_service(monkeypatch)
    store_path = tmp_path / "agent-runs.json"
    monkeypatch.setenv("AGENT_RUN_STORE_ENABLED", "true")
    monkeypatch.setenv("AGENT_RUN_STORE_PATH", str(store_path))
    identity = {"client_id": "admin", "token_id": "admin", "role": "admin"}

    def runtime_factory(session_id):
        runtime = AgentRuntime(None, max_iterations=3)
        runtime.register_agent("qa", CompleteAgent())
        return runtime

    client, manager = _client(monkeypatch, runtime_factory, messages, identity)
    save_attempts = 0
    original_save = manager._save_store

    def fail_final_and_shutdown_snapshots():
        nonlocal save_attempts
        save_attempts += 1
        if save_attempts in {4, 5}:
            return False
        return original_save()

    monkeypatch.setattr(manager, "_save_store", fail_final_and_shutdown_snapshots)
    payload = {
        "query": "complete request",
        "session_id": "shutdown-final-message-recovery",
        "background": False,
        "idempotency_key": "shutdown-final-message-recovery-key",
    }

    first = client.post("/v1/agents/runs", json=payload)

    assert first.status_code == 503
    assert len([item for item in messages.messages.values() if item.role.value == "assistant"]) == 1
    original_message_id = [item for item in messages.messages.values() if item.role.value == "assistant"][0].message_id

    asyncio.run(manager.shutdown())

    recovered_manager = agent_routes.AgentRunManager()
    assert recovered_manager.runs
    recovered_record = next(iter(recovered_manager.runs.values()))
    assert recovered_record["runtime"] is None
    assert recovered_record["runtime_state"]["status"] == "completed"
    assert recovered_record["runtime_state"]["final_result_available"] is True

    replay_client, recovered_manager = _client(
        monkeypatch,
        lambda session_id: (_ for _ in ()).throw(AssertionError("replay must not create a new Runtime")),
        messages,
        identity,
        manager=recovered_manager,
    )
    replay = replay_client.post("/v1/agents/runs", json=payload)

    assert replay.status_code == 200
    assert replay.json()["status"] == "completed"
    assert replay.json()["final_message_id"] == original_message_id
    assert recovered_manager.runs[recovered_record["run_id"]]["final_message_id"] == original_message_id
    assert len([item for item in messages.messages.values() if item.role.value == "assistant"]) == 1



def test_conversation_append_failure_preserves_final_result_for_host_recovery(monkeypatch, tmp_path):
    messages = _stub_session_service(monkeypatch)
    original_append = messages.append
    append_attempts = 0

    def fail_first_append(draft):
        nonlocal append_attempts
        append_attempts += 1
        if append_attempts == 2:
            raise RuntimeError("temporary Conversation write failure")
        return original_append(draft)

    monkeypatch.setattr(messages, "append", fail_first_append)
    store_path = tmp_path / "agent-runs.json"
    monkeypatch.setenv("AGENT_RUN_STORE_ENABLED", "true")
    monkeypatch.setenv("AGENT_RUN_STORE_PATH", str(store_path))
    identity = {"client_id": "admin", "token_id": "admin", "role": "admin"}

    def runtime_factory(session_id):
        runtime = AgentRuntime(None, max_iterations=3)
        runtime.register_agent("qa", CompleteAgent())
        return runtime

    client, manager = _client(monkeypatch, runtime_factory, messages, identity)
    payload = {
        "query": "complete request",
        "session_id": "conversation-append-recovery",
        "background": False,
        "idempotency_key": "conversation-append-recovery-key",
    }

    first = client.post("/v1/agents/runs", json=payload)

    assert first.status_code == 503
    assert append_attempts == 2
    assert len([item for item in messages.messages.values() if item.role.value == "assistant"]) == 0

    asyncio.run(manager.shutdown())

    with store_path.open("r", encoding="utf-8") as stream:
        stored_payload = json.load(stream)
    stored_state = stored_payload["runs"][0]["runtime_state"]
    assert stored_state["status"] == "completed", stored_state
    assert stored_state["final_result"] == "ok"
    assert not stored_state["context"].get("pending_human_tool")
    assert not stored_state["context"].get("pending_client_execution")

    recovered_manager = agent_routes.AgentRunManager()
    recovered_record = next(iter(recovered_manager.runs.values()))
    assert recovered_record["runtime_state"]["status"] == "completed"
    assert recovered_record["runtime_state"]["final_result_available"] is True
    assert recovered_record["runtime_state"]["final_result"] == "ok"

    replay_client, recovered_manager = _client(
        monkeypatch,
        lambda session_id: (_ for _ in ()).throw(AssertionError("replay must not create a new Runtime")),
        messages,
        identity,
        manager=recovered_manager,
    )
    replay = replay_client.post("/v1/agents/runs", json=payload)

    assert replay.status_code == 200
    assert replay.json()["status"] == "completed"
    assert replay.json()["final_message_id"]
    assert append_attempts == 4
    assert len([item for item in messages.messages.values() if item.role.value == "assistant"]) == 1



def test_conversation_commit_acknowledgement_loss_reconciles_after_restart(monkeypatch, tmp_path):
    messages = _stub_session_service(monkeypatch)
    original_append = messages.append
    append_attempts = 0

    def commit_then_lose_acknowledgement(draft):
        nonlocal append_attempts
        append_attempts += 1
        message = original_append(draft)
        if append_attempts == 2:
            raise RuntimeError("Conversation commit acknowledgement lost")
        return message

    monkeypatch.setattr(messages, "append", commit_then_lose_acknowledgement)
    store_path = tmp_path / "agent-runs.json"
    monkeypatch.setenv("AGENT_RUN_STORE_ENABLED", "true")
    monkeypatch.setenv("AGENT_RUN_STORE_PATH", str(store_path))
    identity = {"client_id": "admin", "token_id": "admin", "role": "admin"}

    def runtime_factory(session_id):
        runtime = AgentRuntime(None, max_iterations=3)
        runtime.register_agent("qa", CompleteAgent())
        return runtime

    client, manager = _client(monkeypatch, runtime_factory, messages, identity)
    payload = {
        "query": "complete request",
        "session_id": "conversation-commit-ack-recovery",
        "background": False,
        "idempotency_key": "conversation-commit-ack-recovery-key",
    }

    first = client.post("/v1/agents/runs", json=payload)

    assert first.status_code == 200
    assert append_attempts == 2
    assert len([item for item in messages.messages.values() if item.role.value == "assistant"]) == 1
    original_message_id = [item for item in messages.messages.values() if item.role.value == "assistant"][0].message_id

    asyncio.run(manager.shutdown())

    recovered_manager = agent_routes.AgentRunManager()
    recovered_record = next(iter(recovered_manager.runs.values()))
    assert recovered_record["runtime_state"]["status"] == "completed"
    assert recovered_record["runtime_state"]["final_result_available"] is True
    assert "final_result" not in recovered_record["runtime_state"]

    replay_client, recovered_manager = _client(
        monkeypatch,
        lambda session_id: (_ for _ in ()).throw(AssertionError("replay must not create a new Runtime")),
        messages,
        identity,
        manager=recovered_manager,
    )
    replay = replay_client.post("/v1/agents/runs", json=payload)

    assert replay.status_code == 200
    assert replay.json()["status"] == "completed"
    assert replay.json()["final_message_id"] == original_message_id
    assert append_attempts == 3
    assert len([item for item in messages.messages.values() if item.role.value == "assistant"]) == 1



def test_shutdown_during_conversation_append_preserves_idempotent_recovery(monkeypatch, tmp_path):
    messages = _stub_session_service(monkeypatch)
    original_append = messages.append
    append_entered = threading.Event()
    allow_commit = threading.Event()
    append_attempts = 0

    def delayed_append(draft):
        nonlocal append_attempts
        append_attempts += 1
        if draft.role.value == "assistant":
            append_entered.set()
            if not allow_commit.wait(timeout=5):
                raise TimeoutError("Conversation append was not released")
        return original_append(draft)

    monkeypatch.setattr(messages, "append", delayed_append)
    store_path = tmp_path / "agent-runs.json"
    monkeypatch.setenv("AGENT_RUN_STORE_ENABLED", "true")
    monkeypatch.setenv("AGENT_RUN_STORE_PATH", str(store_path))
    identity = {"client_id": "admin", "token_id": "admin", "role": "admin"}

    def runtime_factory(session_id):
        runtime = AgentRuntime(None, max_iterations=3)
        runtime.register_agent("qa", CompleteAgent())
        return runtime

    client, manager = _client(monkeypatch, runtime_factory, messages, identity)
    save_attempts = 0
    original_save = manager._save_store

    def fail_after_concurrent_append():
        nonlocal save_attempts
        save_attempts += 1
        if save_attempts in {4, 5}:
            return False
        return original_save()

    monkeypatch.setattr(manager, "_save_store", fail_after_concurrent_append)
    payload = {
        "query": "complete request",
        "session_id": "shutdown-during-conversation-append",
        "background": False,
        "idempotency_key": "shutdown-during-conversation-append-key",
    }
    responses = []

    request_thread = threading.Thread(
        target=lambda: responses.append(client.post("/v1/agents/runs", json=payload))
    )
    request_thread.start()

    assert append_entered.wait(timeout=5) is True

    asyncio.run(manager.shutdown())

    with store_path.open("r", encoding="utf-8") as stream:
        stored_payload = json.load(stream)
    stored_state = stored_payload["runs"][0]["runtime_state"]
    assert stored_state["status"] == "completed"
    assert stored_state["final_result"] == "ok"
    assert stored_payload["runs"][0]["final_message_id"] is None

    allow_commit.set()
    request_thread.join(timeout=5)

    assert request_thread.is_alive() is False
    assert responses[0].status_code == 503
    assert append_attempts == 2
    assert len([item for item in messages.messages.values() if item.role.value == "assistant"]) == 1
    original_message_id = [item for item in messages.messages.values() if item.role.value == "assistant"][0].message_id

    recovered_manager = agent_routes.AgentRunManager()
    replay_client, recovered_manager = _client(
        monkeypatch,
        lambda session_id: (_ for _ in ()).throw(AssertionError("replay must not create a new Runtime")),
        messages,
        identity,
        manager=recovered_manager,
    )
    replay = replay_client.post("/v1/agents/runs", json=payload)

    assert replay.status_code == 200
    assert replay.json()["status"] == "completed"
    assert replay.json()["final_message_id"] == original_message_id
    assert append_attempts == 2
    assert len([item for item in messages.messages.values() if item.role.value == "assistant"]) == 1





def test_shutdown_and_recovery_preserves_completed_run_and_reconciles_final_message(monkeypatch, tmp_path):
    messages = _stub_session_service(monkeypatch)
    store_path = tmp_path / "agent-runs.json"
    monkeypatch.setenv("AGENT_RUN_STORE_ENABLED", "true")
    monkeypatch.setenv("AGENT_RUN_STORE_PATH", str(store_path))
    identity = {"client_id": "admin", "token_id": "admin", "role": "admin"}

    def runtime_factory(session_id):
        runtime = AgentRuntime(None, max_iterations=3)
        runtime.register_agent("qa", CompleteAgent())
        return runtime

    client, manager = _client(monkeypatch, runtime_factory, messages, identity)
    save_attempts = 0
    original_save = manager._save_store

    def fail_final_and_shutdown_snapshots():
        nonlocal save_attempts
        save_attempts += 1
        if save_attempts in {4, 5}:
            return False
        return original_save()

    monkeypatch.setattr(manager, "_save_store", fail_final_and_shutdown_snapshots)
    payload = {
        "query": "complete request",
        "session_id": "shutdown-final-message-recovery",
        "background": False,
        "idempotency_key": "shutdown-final-message-recovery-key",
    }

    first = client.post("/v1/agents/runs", json=payload)

    assert first.status_code == 503
    assert len([item for item in messages.messages.values() if item.role.value == "assistant"]) == 1
    original_message_id = [item for item in messages.messages.values() if item.role.value == "assistant"][0].message_id

    asyncio.run(manager.shutdown())

    recovered_manager = agent_routes.AgentRunManager()
    assert recovered_manager.runs
    recovered_record = next(iter(recovered_manager.runs.values()))
    assert recovered_record["runtime"] is None
    assert recovered_record["runtime_state"]["status"] == "completed"

    replay_client, recovered_manager = _client(
        monkeypatch,
        lambda session_id: (_ for _ in ()).throw(AssertionError("replay must not create a new Runtime")),
        messages,
        identity,
        manager=recovered_manager,
    )
    replay = replay_client.post("/v1/agents/runs", json=payload)

    assert replay.status_code == 200
    assert replay.json()["status"] == "completed"
    assert replay.json()["final_message_id"] == original_message_id
    assert recovered_manager.runs[recovered_record["run_id"]]["final_message_id"] == original_message_id
    assert len([item for item in messages.messages.values() if item.role.value == "assistant"]) == 1




def test_host_resumes_multiple_client_pending_tasks_independently(monkeypatch):
    from application.orchestration.orchestrator import MultiAgentOrchestrator, OrchestrationPolicy
    from application.orchestration.planning import PlanOutput
    from application.orchestration.task_dispatcher import AgentTaskDispatcher
    from application.runtime.task_result_aggregator import TaskResultAggregator

    messages = _stub_session_service(monkeypatch)
    plan = PlanOutput({
        "completed": False,
        "decision_reason": "parallel_independent_work",
        "plan": [
            {
                "task_id": "T1",
                "description": "first client task",
                "agent_type": "llm",
                "dependencies": [],
                "timeout_seconds": 60,
                "output_schema": {"type": "string"},
            },
            {
                "task_id": "T2",
                "description": "second client task",
                "agent_type": "rag",
                "dependencies": [],
                "timeout_seconds": 60,
                "output_schema": {"type": "string"},
            },
        ],
    })

    class ClientWaitAgent:
        def __init__(self, name):
            self.name = name
            self.calls = 0

        async def execute(self, input_data, context, private_context, stream_callback=None):
            self.calls += 1
            client_result = context.get("last_client_execution")
            if isinstance(client_result, dict):
                return AgentResult(
                    AgentStatus.SUCCESS,
                    f"{self.name}:{client_result.get('data')}",
                    metadata={"quality_score": 1.0},
                )
            return AgentResult(
                AgentStatus.NEEDS_CLIENT_EXECUTION,
                {"kind": "client_execution_required", "task": self.name},
                "client execution is required",
            )

    agents_by_runtime = {}

    def factory(session_id):
        runtime = AgentRuntime(None, max_iterations=5, session_id=session_id)
        llm = ClientWaitAgent("task_llm")
        rag = ClientWaitAgent("task_rag")
        runtime.register_agent("qa", CompleteAgent())
        runtime.register_agent("task_llm", llm)
        runtime.register_agent("task_rag", rag)
        runtime.initialize({
            "orchestration_policy": {
            },
            "planning_policy": {"max_tasks": 4},
            "session_id": session_id,
        })

        def bind():
            run_id = str(runtime.state.context.get("run_id") or "")
            if not run_id:
                return
            dispatcher = AgentTaskDispatcher(
                run_id,
                {"task_llm": llm, "task_rag": rag},
                session_id=session_id,
                runtime_context=dict(runtime.state.context),
                private_contexts=runtime.state.private_contexts,
            )
            runtime.orchestrator = MultiAgentOrchestrator(
                OrchestrationPolicy(),
                planner=lambda request: plan,
                dispatcher=dispatcher,
                pending_registry=runtime.task_pending_registry,
                observability=runtime.task_observability,
                session_id=session_id,
            )
            runtime.orchestration_dispatcher = dispatcher
            runtime.orchestration_result_aggregator = TaskResultAggregator(dispatcher.result_loader())

        runtime._orchestration_binder = bind
        agents_by_runtime[id(runtime)] = (llm, rag)
        return runtime

    identity = {"client_id": "admin", "token_id": "admin", "role": "admin"}
    client, manager = _client(monkeypatch, factory, messages, identity)
    created = client.post(
        "/v1/agents/runs",
        json={
            "query": "perform two independent client tasks",
            "session_id": "host-multi-client-pending",
            "background": False,
            "idempotency_key": "host-multi-client-pending",
        },
    ).json()

    assert created["status"] == "waiting_client"
    run_id = created["run_id"]
    runtime = manager.runs[run_id]["runtime"]
    pending = list(runtime.state.context["orchestration_pending_tasks"])
    assert len(pending) == 2

    first = client.post(
        f"/v1/agents/runs/{run_id}/client-results",
        json={
            "session_id": "host-multi-client-pending",
            "execution_id": pending[0]["execution_id"],
            "success": True,
            "data": {"result": "first"},
        },
    )

    assert first.status_code == 200
    assert first.json()["status"] == "waiting_client"
    remaining = list(runtime.state.context["orchestration_pending_tasks"])
    assert len(remaining) == 1
    assert remaining[0]["execution_id"] == pending[1]["execution_id"]

    second = client.post(
        f"/v1/agents/runs/{run_id}/client-results",
        json={
            "session_id": "host-multi-client-pending",
            "execution_id": pending[1]["execution_id"],
            "success": True,
            "data": {"result": "second"},
        },
    )

    assert second.status_code == 200
    assert second.json()["status"] == "completed"
    assert "first" in str(runtime.state.final_result)
    assert "second" in str(runtime.state.final_result)
    assert agents_by_runtime[id(runtime)][0].calls == 2
    assert agents_by_runtime[id(runtime)][1].calls == 2
    assert len([item for item in messages.messages.values() if item.role.value == "assistant"]) == 1



def test_host_decision_fails_closed_when_agent_is_unavailable_after_restart(monkeypatch, tmp_path):
    messages = _stub_session_service(monkeypatch)
    monkeypatch.setenv("AGENT_RUN_STORE_PATH", str(tmp_path / "agent-runs.json"))
    identity = {"client_id": "admin", "token_id": "admin", "role": "admin"}
    _, runtime = _decision_runtime()

    client, manager = _client(monkeypatch, lambda session_id: runtime, messages, identity)
    created = client.post(
        "/v1/agents/runs",
        json={
            "query": "hello",
            "session_id": "agent-unavailable-recovery",
            "background": False,
            "idempotency_key": "agent-unavailable-recovery",
        },
    ).json()

    assert created["status"] == "waiting_human"
    asyncio.run(manager.shutdown())

    recovered_manager = agent_routes.AgentRunManager()
    replay_client, recovered_manager = _client(
        monkeypatch,
        lambda session_id: (_ for _ in ()).throw(RuntimeError("agent package unavailable")),
        messages,
        identity,
        manager=recovered_manager,
    )
    response = replay_client.post(
        f"/v1/agents/runs/{created['run_id']}/decisions",
        json={
            "session_id": "agent-unavailable-recovery",
            "pending_id": created["pending"]["pending_id"],
            "decision": "approve",
        },
    )

    assert response.status_code == 409
    record = recovered_manager.runs[created["run_id"]]
    assert record["runtime"] is None
    assert record["runtime_state"] is None
    assert record["stored_response"]["status"] == "failed"
    assert "Runtime reconstruction failed" in record["stored_response"]["error"]


def test_client_capability_revocation_is_enforced_after_host_recovery(monkeypatch, tmp_path):
    messages = _stub_session_service(monkeypatch)
    monkeypatch.setenv("AGENT_RUN_STORE_PATH", str(tmp_path / "client-revocation-runs.json"))
    original_identity = {
        "client_id": "client-revoked",
        "token_id": "token-revoked",
        "role": "client",
        "authorized_capabilities": ["filesystem"],
    }

    class ClientWaitAgent:
        name = "qa"

        async def execute(self, *args, **kwargs):
            return AgentResult(
                AgentStatus.NEEDS_CLIENT_EXECUTION,
                {
                    "kind": "client_execution_required",
                    "action": "client_execution_required",
                    "tool": "read_file",
                    "task": "read project file",
                    "arguments": {"path": "."},
                    "required_capability": "filesystem",
                },
                next_agent="qa",
            )

    def factory(session_id):
        runtime = AgentRuntime(None, max_iterations=5, session_id=session_id)
        runtime.register_agent("qa", ClientWaitAgent())
        return runtime

    client, manager = _client(monkeypatch, factory, messages, original_identity)
    created = client.post(
        "/v1/agents/runs",
        json={
            "query": "read a project file",
            "session_id": "client-revocation-recovery",
            "background": False,
            "idempotency_key": "client-revocation-recovery",
        },
    ).json()

    assert created["status"] == "waiting_client"
    execution_id = created["pending"]["execution_id"]
    asyncio.run(manager.shutdown())

    revoked_identity = {
        "client_id": "client-revoked",
        "token_id": "token-revoked",
        "role": "client",
        "authorized_capabilities": [],
    }
    recovered_manager = agent_routes.AgentRunManager()
    replay_client, recovered_manager = _client(
        monkeypatch,
        factory,
        messages,
        revoked_identity,
        manager=recovered_manager,
    )
    response = replay_client.post(
        f"/v1/agents/runs/{created['run_id']}/client-results",
        json={
            "session_id": "client-revocation-recovery",
            "execution_id": execution_id,
            "success": True,
            "data": {"files": []},
        },
    )

    assert response.status_code == 403
    record = recovered_manager.runs[created["run_id"]]
    assert record["runtime"].state.status == RuntimeStatus.WAITING_CLIENT
    assert record["runtime"].state.context["pending_client_execution"]["execution_id"] == execution_id
    assert record["runtime"].state.context["client_capabilities"] == []


def test_concurrent_decisions_share_one_host_runtime_recovery(monkeypatch, tmp_path):
    messages = _stub_session_service(monkeypatch)
    monkeypatch.setenv("AGENT_RUN_STORE_PATH", str(tmp_path / "decision-lock-runs.json"))
    identity = {"client_id": "admin", "token_id": "admin", "role": "admin"}
    _, original_runtime = _decision_runtime()

    client, manager = _client(
        monkeypatch,
        lambda session_id: original_runtime,
        messages,
        identity,
    )
    created = client.post(
        "/v1/agents/runs",
        json={
            "query": "hello",
            "session_id": "decision-lock-recovery",
            "background": False,
            "idempotency_key": "decision-lock-recovery",
        },
    ).json()

    assert created["status"] == "waiting_human"
    asyncio.run(manager.shutdown())

    recovered_manager = agent_routes.AgentRunManager()
    recovery = {"calls": 0, "agent": None}

    def recovered_factory(session_id):
        recovery["calls"] += 1
        agent, runtime = _decision_runtime()
        agent.calls = 1
        recovery["agent"] = agent
        return runtime

    monkeypatch.setattr(recovered_manager, "create_runtime", recovered_factory)
    request = agent_routes.DecisionRequest.model_validate({
        "session_id": "decision-lock-recovery",
        "pending_id": created["pending"]["pending_id"],
        "decision": "approve",
    })

    async def submit_twice():
        return await asyncio.gather(
            recovered_manager.decide(
                created["run_id"],
                request,
                client_id="admin",
                client_identity=identity,
            ),
            recovered_manager.decide(
                created["run_id"],
                request,
                client_id="admin",
                client_identity=identity,
            ),
        )

    first, second = asyncio.run(submit_twice())

    assert recovery["calls"] == 1
    assert recovery["agent"].calls == 2
    assert first["status"] == second["status"] == "completed"
    assert len([item for item in messages.messages.values() if item.role.value == "assistant"]) == 1



def test_host_cancel_racing_with_non_idempotent_write_preserves_uncertain_outcome(monkeypatch):
    from application.orchestration.orchestrator import MultiAgentOrchestrator, OrchestrationPolicy
    from application.orchestration.planning import PlanOutput
    from application.orchestration.task_dispatcher import AgentTaskDispatcher
    from application.runtime.task_result_aggregator import TaskResultAggregator

    messages = _stub_session_service(monkeypatch)
    started = threading.Event()
    cleaned = threading.Event()
    plan = PlanOutput({
        "completed": False,
        "plan": [
            {
                "task_id": "T1",
                "description": "commit an external write",
                "agent_type": "llm",
                "dependencies": [],
                "effect": "non_idempotent_write",
                "timeout_seconds": 60,
                "output_schema": {"type": "string"},
            },
            {
                "task_id": "T2",
                "description": "dependent follow-up",
                "agent_type": "rag",
                "dependencies": ["T1"],
                "timeout_seconds": 60,
                "output_schema": {"type": "string"},
            },
        ],
    })

    class SlowWriteAgent:
        name = "task_llm"

        async def execute(self, input_data, context, private_context, stream_callback=None):
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                cleaned.set()

    def factory(session_id):
        runtime = AgentRuntime(None, max_iterations=5, session_id=session_id)
        llm = SlowWriteAgent()
        runtime.register_agent("qa", CompleteAgent())
        runtime.register_agent("task_llm", llm)
        runtime.register_agent("task_rag", CompleteAgent())
        runtime.initialize({
            "orchestration_policy": {
                "max_tasks": 2,
                "max_parallel_tasks": 1,
                "max_replans": 0,
                "total_timeout_seconds": 120,
            },
            "planning_policy": {"max_tasks": 2},
            "session_id": session_id,
        })

        def bind():
            run_id = str(runtime.state.context.get("run_id") or "")
            if not run_id:
                return
            dispatcher = AgentTaskDispatcher(
                run_id,
                {"task_llm": llm, "task_rag": runtime.agents["task_rag"]},
                session_id=session_id,
                runtime_context=dict(runtime.state.context),
            )
            runtime.orchestrator = MultiAgentOrchestrator(
                OrchestrationPolicy(
                    max_tasks=2,
                    max_parallel_tasks=1,
                    max_replans=0,
                    total_timeout_seconds=120,
                ),
                planner=lambda request: plan,
                dispatcher=dispatcher,
                pending_registry=runtime.task_pending_registry,
                observability=runtime.task_observability,
                session_id=session_id,
            )
            runtime.orchestration_dispatcher = dispatcher
            runtime.orchestration_result_aggregator = TaskResultAggregator(dispatcher.result_loader())

        runtime._orchestration_binder = bind
        return runtime

    identity = {"client_id": "admin", "token_id": "admin", "role": "admin"}
    client, manager = _client(monkeypatch, factory, messages, identity)
    created = client.post(
        "/v1/agents/runs",
        json={
            "query": "perform an external write",
            "session_id": "host-cancel-write-boundary",
            "background": True,
            "idempotency_key": "host-cancel-write-boundary",
        },
    )

    assert created.status_code == 200
    run_id = created.json()["run_id"]
    assert started.wait(timeout=5) is True

    cancelled = client.post(f"/v1/agents/runs/{run_id}/cancel")

    assert cancelled.status_code == 200
    body = cancelled.json()
    assert body["status"] == "failed"
    assert body["orchestration"]["status"] == "cancelled"
    assert body["tasks"][0]["status"] == "cancelled"
    assert body["tasks"][0]["error_summary"] == "side_effect_uncertain"
    assert cleaned.is_set()
    runtime = manager.runs[run_id]["runtime"]
    assert runtime.state.context.get("pending_human_tool") is None
    assert runtime.state.context.get("pending_client_execution") is None
    assert runtime.state.context.get("orchestration_pending_tasks") == []



def test_run_request_rejects_legacy_agent_and_execution_mode_fields():
    import pytest

    with pytest.raises(ValueError):
        agent_routes.RunRequest.model_validate({
            "query": "build this project",
            "start_agent": "task_mcp",
        })

    with pytest.raises(ValueError):
        agent_routes.RunRequest.model_validate({
            "query": "build this project",
            "orchestration_policy": {"mode": "single_agent"},
        })


def test_run_request_distinguishes_unspecified_and_empty_agent_allowlists():
    unrestricted = agent_routes.RunRequest.model_validate({"query": "simple request"})
    restricted = agent_routes.RunRequest.model_validate({
        "query": "simple request",
        "orchestration_policy": {"allowed_agents": []},
    })

    assert unrestricted.orchestration_policy.allowed_agents is None
    assert restricted.orchestration_policy.allowed_agents == []



def test_active_run_takeover_requires_a_compatible_orchestration_checkpoint():
    manager = agent_routes.AgentRunManager()
    legacy_pending = {
        "status": "waiting_human",
        "context": {
            "initial_input": "build project",
            "pending_human_tool": {"pending_id": "legacy-pending"},
        },
    }
    orchestration_pending = {
        "status": "waiting_human",
        "context": {
            "initial_input": "build project",
            "orchestration_resume_snapshot": {
                "schema_version": 2,
                "dag": {"schema_version": 2, "tasks": []},
            },
        },
    }

    assert manager._is_resumable_state({}, legacy_pending) is False
    assert manager._is_resumable_state({}, orchestration_pending) is True
