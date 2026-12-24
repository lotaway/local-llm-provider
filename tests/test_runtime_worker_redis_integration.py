import os
from uuid import uuid4

import pytest
import redis
from fastapi import HTTPException

from application.runtime.runtime_worker_registry import RedisRuntimeWorkerRegistry
from application.runtime.shared_run_store import RedisRunStore
from interfaces.http.routes.agent_routes import AgentRunManager


pytestmark = pytest.mark.skipif(
    not os.getenv("REDIS_URL", "").strip(),
    reason="REDIS_URL is required for the Redis integration test",
)


def manager_for_worker(worker_id, store, registry):
    manager = object.__new__(AgentRunManager)
    manager.run_store_backend = "redis"
    manager.shared_run_store = store
    manager.runtime_worker_id = worker_id
    manager.runtime_worker_registry = registry
    return manager


def test_independent_host_managers_resolve_and_fail_closed_on_shared_owner_lease():
    redis_url = os.environ["REDIS_URL"]
    client_a = redis.Redis.from_url(redis_url, decode_responses=True)
    client_b = redis.Redis.from_url(redis_url, decode_responses=True)
    namespace = f"runtime-worker-integration:{uuid4().hex}"
    store_a = RedisRunStore(client_a, f"{namespace}:runs:")
    store_b = RedisRunStore(client_b, f"{namespace}:runs:")
    registry_a = RedisRuntimeWorkerRegistry(client_a, f"{namespace}:workers:")
    registry_b = RedisRuntimeWorkerRegistry(client_b, f"{namespace}:workers:")
    owner_id = f"worker-a-{uuid4().hex}"
    run_id = f"run-{uuid4().hex}"
    lease = None
    version = None

    try:
        lease = registry_a.register(owner_id, "http://worker-a:8000", 60)
        snapshot = {
            "run_id": run_id,
            "client_id": "client-a",
            "runtime_owner_worker_id": owner_id,
            "stored_response": {"run_id": run_id, "status": "waiting_human"},
            "runtime_state": {"status": "waiting_human"},
        }
        version = store_a.save(run_id, snapshot)

        owner_manager = manager_for_worker(owner_id, store_a, registry_a)
        proxy_manager = manager_for_worker("worker-b", store_b, registry_b)

        assert owner_manager.get_runtime_owner_worker(
            run_id,
            "client-a",
            {"role": "client"},
        ) is None

        worker = proxy_manager.get_runtime_owner_worker(
            run_id,
            "client-a",
            {"role": "client"},
        )

        assert worker["worker_id"] == owner_id
        assert worker["base_url"] == "http://worker-a:8000"
        assert worker["status"] == "online"

        registry_a.release(owner_id, lease)
        lease = None

        with pytest.raises(HTTPException) as unavailable:
            proxy_manager.get_runtime_owner_worker(
                run_id,
                "client-a",
                {"role": "client"},
            )

        assert unavailable.value.status_code == 503
    finally:
        if lease is not None:
            registry_a.release(owner_id, lease)
        if version is not None:
            store_a.delete(run_id, version)
        client_a.close()
        client_b.close()
