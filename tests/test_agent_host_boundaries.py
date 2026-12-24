import pytest

import ast
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def imports(path):
    tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
    return {
        node.module or ""
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
    } | {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    }


def test_runtime_factory_does_not_depend_on_http_routes_or_conversation_repositories():
    dependencies = imports("clients/agents/runtime_factory.py")

    assert not any("interfaces.http" in value for value in dependencies)
    assert not any("conversation.repository" in value for value in dependencies)


def test_agent_runtime_does_not_depend_on_http_routes_or_concrete_conversation_repositories():
    dependencies = imports("clients/agents/agent_runtime.py")

    assert not any("interfaces.http" in value for value in dependencies)
    assert not any("infrastructure.conversation" in value for value in dependencies)


def test_agent_host_contract_is_the_http_lifecycle_boundary():
    from application.agents.agent_host import AgentHost
    from interfaces.http.routes.agent_routes import AgentRunManager

    assert isinstance(AgentRunManager(), AgentHost)


@pytest.mark.parametrize("name", ("WEB_CONCURRENCY", "UVICORN_WORKERS", "GUNICORN_WORKERS"))
def test_agent_host_rejects_multi_worker_deployment(monkeypatch, name):
    from interfaces.http.routes.agent_routes import _assert_single_process_deployment

    monkeypatch.setenv(name, "2")

    with pytest.raises(RuntimeError, match="multi-worker deployment is unsupported"):
        _assert_single_process_deployment()


def test_agent_host_allows_single_worker_deployment(monkeypatch):
    from interfaces.http.routes.agent_routes import _assert_single_process_deployment

    for name in ("WEB_CONCURRENCY", "UVICORN_WORKERS", "GUNICORN_WORKERS"):
        monkeypatch.setenv(name, "1")

    _assert_single_process_deployment()



def test_run_record_persists_accepting_runtime_worker_identity(monkeypatch):
    from interfaces.http.routes.agent_routes import AgentRunManager

    monkeypatch.setenv("AGENT_HOST_WORKER_ID", "worker-test")
    manager = AgentRunManager()
    record = manager._record(
        "run-worker",
        "session-worker",
        None,
        None,
        client_id="client-1",
    )

    snapshot = manager._build_snapshot(record)
    restored = manager._restore_run_record(snapshot)

    assert record["runtime_owner_worker_id"] == "worker-test"
    assert snapshot["runtime_owner_worker_id"] == "worker-test"
    assert restored["runtime_owner_worker_id"] == "worker-test"



def test_runtime_state_round_trips_cancelled_status():
    from clients.agents.runtime_state import RuntimeState, RuntimeStatus

    state = RuntimeState(status=RuntimeStatus.CANCELLED, error_message="cancelled")

    restored = RuntimeState.from_dict(state.to_dict())

    assert restored.status is RuntimeStatus.CANCELLED
    assert restored.error_message == "cancelled"
