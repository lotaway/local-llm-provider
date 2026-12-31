import pytest

import ast
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def configure_multi_instance_backends(monkeypatch):
    monkeypatch.setenv("REDIS_URL", "redis://127.0.0.1:6379/0")
    for name in (
        "RUN_ADMISSION_BACKEND",
        "RESOURCE_LOCK_BACKEND",
        "GLOBAL_CONCURRENCY_BACKEND",
        "RUN_QUOTA_BACKEND",
    ):
        monkeypatch.setenv(name, "redis")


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

    with pytest.raises(RuntimeError, match="one process per instance"):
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



def test_agent_host_registers_and_releases_runtime_worker_lease(monkeypatch):
    import asyncio
    import json

    from application.runtime.runtime_worker_registry import RedisRuntimeWorkerRegistry
    from interfaces.http.routes.agent_routes import AgentRunManager

    class FakeRedis:
        def __init__(self):
            self.values = {}

        def get(self, key):
            return self.values.get(key)

        def eval(self, script, numkeys, key, *args):
            current = self.values.get(key)
            if "redis.call(\"SET\", KEYS[1], ARGV[1], \"PX\"" in script:
                if current is not None:
                    return 0
                self.values[key] = args[0]
                return 1
            if "entry.last_seen_at = now" in script:
                if current is None:
                    return 0
                entry = json.loads(current)
                if entry["token"] != args[0]:
                    return -1
                entry["last_seen_at"] = float(args[1])
                entry["expires_at"] = float(args[1]) + float(args[2]) / 1000
                self.values[key] = json.dumps(entry)
                return 1
            if "entry.token ~= ARGV[1]" in script:
                if current is None or json.loads(current)["token"] != args[0]:
                    return 0
                self.values.pop(key)
                return 1
            raise AssertionError("unexpected Redis script")

    manager = AgentRunManager()
    redis = FakeRedis()
    registry = RedisRuntimeWorkerRegistry(redis)
    manager.runtime_worker_registry = registry
    manager.runtime_worker_base_url = "http://127.0.0.1:8000"

    async def run():
        await manager.startup()
        assert registry.get(manager.runtime_worker_id)["status"] == "online"
        await manager.shutdown()

    asyncio.run(run())

    assert registry.get(manager.runtime_worker_id) is None




def test_agent_host_initializes_runtime_worker_lifecycle_for_file_store(monkeypatch):
    import asyncio

    from interfaces.http.routes.agent_routes import AgentRunManager

    monkeypatch.setenv("AGENT_RUN_STORE_BACKEND", "file")
    monkeypatch.setenv("AGENT_RUN_STORE_ENABLED", "false")
    monkeypatch.setenv("AGENT_RUN_STORE_PATH", "")
    monkeypatch.setenv("RUN_ADMISSION_BACKEND", "memory")
    monkeypatch.delenv("AGENT_HOST_WORKER_ID", raising=False)
    monkeypatch.delenv("AGENT_HOST_PUBLIC_URL", raising=False)

    manager = AgentRunManager()

    assert manager.runtime_worker_id
    assert manager.runtime_worker_base_url == ""
    assert manager.runtime_worker_registry is None
    assert manager.runtime_worker_lease is None
    assert manager.runtime_worker_heartbeat_task is None

    async def run():
        await manager.startup()
        await manager.shutdown()

    asyncio.run(run())


def test_agent_host_requires_worker_id_when_public_url_is_configured(monkeypatch):
    from interfaces.http.routes.agent_routes import AgentRunManager

    configure_multi_instance_backends(monkeypatch)
    monkeypatch.setenv("AGENT_RUN_STORE_BACKEND", "file")
    monkeypatch.setenv("RUN_ADMISSION_BACKEND", "memory")
    monkeypatch.setenv("AGENT_HOST_PUBLIC_URL", "http://127.0.0.1:8000")
    monkeypatch.delenv("AGENT_HOST_WORKER_ID", raising=False)

    with pytest.raises(RuntimeError, match="AGENT_HOST_WORKER_ID is required"):
        AgentRunManager()


def test_agent_host_requires_redis_store_for_worker_registration(monkeypatch):
    from interfaces.http.routes.agent_routes import AgentRunManager

    configure_multi_instance_backends(monkeypatch)
    monkeypatch.setenv("AGENT_RUN_STORE_BACKEND", "file")
    monkeypatch.setenv("RUN_ADMISSION_BACKEND", "memory")
    monkeypatch.setenv("AGENT_HOST_WORKER_ID", "worker-test")
    monkeypatch.setenv("AGENT_HOST_PUBLIC_URL", "http://127.0.0.1:8000")

    with pytest.raises(RuntimeError, match="requires AGENT_RUN_STORE_BACKEND=redis"):
        AgentRunManager()


def test_runtime_state_round_trips_cancelled_status():
    from clients.agents.runtime_state import RuntimeState, RuntimeStatus

    state = RuntimeState(status=RuntimeStatus.CANCELLED, error_message="cancelled")

    restored = RuntimeState.from_dict(state.to_dict())

    assert restored.status is RuntimeStatus.CANCELLED
    assert restored.error_message == "cancelled"

@pytest.mark.parametrize(
    "missing_backend",
    [
        "RUN_ADMISSION_BACKEND",
        "RESOURCE_LOCK_BACKEND",
        "GLOBAL_CONCURRENCY_BACKEND",
        "RUN_QUOTA_BACKEND",
    ],
)
def test_agent_host_requires_each_shared_backend_for_worker_registration(monkeypatch, missing_backend):
    from interfaces.http.routes.agent_routes import AgentRunManager

    monkeypatch.setenv("REDIS_URL", "redis://127.0.0.1:6379/0")
    monkeypatch.setenv("AGENT_RUN_STORE_BACKEND", "redis")
    monkeypatch.setenv("AGENT_HOST_WORKER_ID", "worker-test")
    monkeypatch.setenv("AGENT_HOST_PUBLIC_URL", "http://127.0.0.1:8000")
    monkeypatch.setenv("AGENT_HOST_INTERNAL_TOKEN", "s" * 32)
    for backend in (
        "RUN_ADMISSION_BACKEND",
        "RESOURCE_LOCK_BACKEND",
        "GLOBAL_CONCURRENCY_BACKEND",
        "RUN_QUOTA_BACKEND",
    ):
        monkeypatch.setenv(backend, "memory" if backend == missing_backend else "redis")

    with pytest.raises(RuntimeError, match=f"{missing_backend}=redis"):
        AgentRunManager()

def test_agent_host_requires_long_internal_token_for_worker_registration(monkeypatch):
    from interfaces.http.routes.agent_routes import AgentRunManager

    configure_multi_instance_backends(monkeypatch)
    monkeypatch.setenv("AGENT_RUN_STORE_BACKEND", "redis")
    monkeypatch.setenv("RUN_ADMISSION_BACKEND", "memory")
    monkeypatch.setenv("AGENT_HOST_WORKER_ID", "worker-test")
    monkeypatch.setenv("AGENT_HOST_PUBLIC_URL", "http://127.0.0.1:8000")
    monkeypatch.setenv("AGENT_HOST_INTERNAL_TOKEN", "too-short")

    with pytest.raises(RuntimeError, match="AGENT_HOST_INTERNAL_TOKEN with at least 32 characters"):
        AgentRunManager()
