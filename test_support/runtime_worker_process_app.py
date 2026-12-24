import os

import redis
from fastapi import FastAPI

from application.runtime.runtime_worker_registry import RedisRuntimeWorkerRegistry
from application.runtime.shared_run_store import RedisRunStore
from interfaces.http.routes.agent_routes import AgentRunManager, router


worker_id = os.environ["TEST_WORKER_ID"]
public_url = os.environ["TEST_WORKER_PUBLIC_URL"]
redis_client = redis.Redis.from_url(os.environ["REDIS_URL"], decode_responses=True)
run_store = RedisRunStore(redis_client, os.environ["TEST_RUN_STORE_PREFIX"])
worker_registry = RedisRuntimeWorkerRegistry(redis_client, os.environ["TEST_WORKER_REGISTRY_PREFIX"])
manager = object.__new__(AgentRunManager)
manager.run_store_backend = "redis"
manager.shared_run_store = run_store
manager.runtime_worker_registry = worker_registry
manager.runtime_worker_id = worker_id
manager.runtime_worker_internal_token = os.environ["AGENT_HOST_INTERNAL_TOKEN"]
manager.get_run = lambda run_id, client_id="", client_identity=None: {
    "run_id": run_id,
    "status": "waiting_human",
    "owner_worker_id": worker_id,
}

app = FastAPI()
app.include_router(router)
app.state.agent_run_manager = manager
lease_token = None


@app.on_event("startup")
async def register_runtime_worker():
    global lease_token
    lease_token = worker_registry.register(worker_id, public_url, 60)


@app.on_event("shutdown")
async def release_runtime_worker():
    if lease_token:
        worker_registry.release(worker_id, lease_token)


@app.get("/healthz")
def healthz():
    return {"status": "ok", "worker_id": worker_id}
