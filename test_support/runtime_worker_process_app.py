import asyncio
import os
from types import SimpleNamespace

import redis
from fastapi import FastAPI

import infrastructure.external_auth as external_auth

from application.conversation.session_deletion import SessionDeletionService
from application.conversation.session_service import ConversationSessionService
from application.runtime.runtime_worker_registry import RedisRuntimeWorkerRegistry
from application.runtime.shared_run_store import RedisRunStore
from infrastructure.conversation.mongo_memory_repository import (
    MongoConversationMemoryRepository,
    MongoMemoryExtractionJobRepository,
)
from infrastructure.conversation.mongo_message_repository import MongoConversationMessageRepository
from infrastructure.conversation.mongo_session_repository import MongoConversationSessionRepository
from infrastructure.conversation.mongo_session_deletion_repository import MongoSessionDeletionJobRepository
from infrastructure.conversation.mongo_summary_repository import MongoSessionSummaryRepository
from interfaces.http.routes.agent_routes import AgentRunManager, router
from pymongo import MongoClient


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
run_id = os.environ["TEST_RUN_ID"]
session_id = os.environ["TEST_SESSION_ID"]
manager.session_latest = {session_id: run_id}
manager._store_versions = {}
manager.tasks = {}
stored_run = run_store.get(run_id)
stored_snapshot = stored_run[1] if stored_run else {}
manager.runs = (
    {run_id: {"runtime": SimpleNamespace(_active_run_task=None)}}
    if stored_snapshot.get("runtime_owner_worker_id") == worker_id
    else {}
)


def response_for(endpoint):
    return {
        "endpoint": endpoint,
        "run_id": run_id,
        "owner_worker_id": worker_id,
    }


manager.get_run = lambda actual_run_id, *args, **kwargs: response_for("run")
manager.get_context_metadata = lambda actual_run_id, *args, **kwargs: response_for("context")
manager.get_run_events = lambda actual_run_id, *args, **kwargs: response_for("events")


async def decide(actual_run_id, request, **kwargs):
    response = response_for("decision")
    response["decision"] = request.decision
    return response


async def submit_client_result(actual_run_id, request, **kwargs):
    response = response_for("client-result")
    response["execution_id"] = request.execution_id
    return response


async def cancel_run(actual_run_id, **kwargs):
    return response_for("cancel")


manager.decide = decide
manager.submit_client_result = submit_client_result
manager.cancel_run = cancel_run


def get_session_runtime_owner_worker(
    actual_session_id,
    client_id="",
    client_identity=None,
    allow_offline=False,
):
    for actual_run_id, _, snapshot in run_store.list():
        if snapshot.get("session_id") == actual_session_id:
            return manager.get_runtime_owner_worker(
                actual_run_id,
                client_id,
                client_identity,
                allow_offline=allow_offline,
            )
    return None


manager.get_session_runtime_owner_worker = get_session_runtime_owner_worker
manager.get_session_status = lambda session_id, *args, **kwargs: response_for("session-status")


def record_cleanup(step, current_session_id):
    mongo_database["session_deletion_cleanup_steps"].insert_one({
        "step": step,
        "session_id": current_session_id,
        "worker_id": worker_id,
    })


class TestSessionService:
    def __init__(self):
        self.service = ConversationSessionService(MongoConversationSessionRepository(mongo_database))

    def delete(self, session_id, owner_id):
        result = self.service.delete(session_id, owner_id)
        record_cleanup("session", session_id)
        return result

    def get(self, session_id, owner_id):
        return self.service.get(session_id, owner_id)


class TestMessageRepository:
    def __init__(self):
        self.repository = MongoConversationMessageRepository(mongo_database)

    def list_message_ids_for_session(self, session_id, owner_id):
        result = self.repository.list_message_ids_for_session(session_id, owner_id)
        record_cleanup("message_list", session_id)
        return result

    def delete_for_session(self, session_id, owner_id):
        result = self.repository.delete_for_session(session_id, owner_id)
        record_cleanup("message_delete", session_id)
        return result


class TestSummaryRepository:
    def __init__(self):
        self.repository = MongoSessionSummaryRepository(mongo_database)

    def delete_for_session(self, session_id, owner_id):
        result = self.repository.delete_for_session(session_id, owner_id)
        record_cleanup("summary_delete", session_id)
        return result


class TestMemoryRepository:
    def __init__(self):
        self.repository = MongoConversationMemoryRepository(mongo_database)

    def list_for_session(self, session_id, owner_id, message_ids):
        result = self.repository.list_for_session(session_id, owner_id, message_ids)
        record_cleanup("memory_list", session_id)
        return result

    def delete_by_ids(self, owner_id, memory_ids):
        result = self.repository.delete_by_ids(owner_id, memory_ids)
        if memory_ids:
            record_cleanup("memory_delete_by_ids", session_id)
        return result

    def delete_for_session(self, session_id, owner_id):
        result = self.repository.delete_for_session(session_id, owner_id)
        record_cleanup("memory_delete", session_id)
        return result


class TestMemoryJobRepository:
    def __init__(self):
        self.repository = MongoMemoryExtractionJobRepository(mongo_database)

    def delete_for_session(self, session_id, owner_id):
        result = self.repository.delete_for_session(session_id, owner_id)
        record_cleanup("memory_job_delete", session_id)
        return result


class TestRunManager:
    async def delete_session_runs(self, session_id, owner_id):
        deleted = []
        for actual_run_id, version, record in run_store.list():
            record_owner = str(record.get("owner_id") or record.get("client_id") or "")
            if record.get("session_id") != session_id or record_owner != owner_id:
                continue
            if run_store.delete(actual_run_id, version):
                deleted.append(actual_run_id)
        record_cleanup("run_delete", session_id)
        return deleted


mongo_client = MongoClient(os.environ["TEST_MONGODB_URL"], serverSelectionTimeoutMS=5000)
mongo_database = mongo_client[os.environ["TEST_MONGO_DB"]]


def build_session_deletion_service():
    return SessionDeletionService(
        session_service=TestSessionService(),
        deletion_jobs=MongoSessionDeletionJobRepository(mongo_database),
        message_repository=TestMessageRepository(),
        summary_repository=TestSummaryRepository(),
        memory_repository=TestMemoryRepository(),
        memory_job_repository=TestMemoryJobRepository(),
        run_manager=TestRunManager(),
        worker_id=worker_id,
        worker_registry=worker_registry,
    )


manager._session_deletion_service_instance = build_session_deletion_service()
manager._session_deletion_service = lambda: manager._session_deletion_service_instance
external_auth.audit = SimpleNamespace(emit=lambda *args, **kwargs: None)

app = FastAPI()


@app.middleware("http")
async def attach_test_identity(request, call_next):
    request.state.client_identity = {"client_id": "client-a", "role": "client"}
    return await call_next(request)
app.include_router(router)
app.state.agent_run_manager = manager
lease_token = None


@app.on_event("startup")
async def register_runtime_worker():
    global lease_token
    lease_token = worker_registry.register(worker_id, public_url, 300)


@app.on_event("shutdown")
async def release_runtime_worker():
    memory_worker = getattr(manager, "_memory_worker_task", None)
    if memory_worker is not None and not memory_worker.done():
        memory_worker.cancel()
        try:
            await memory_worker
        except asyncio.CancelledError:
            pass
    if lease_token:
        worker_registry.unregister(lease_token)
    redis_client.close()
    mongo_client.close()


@app.get("/healthz")
def healthz():
    return {"status": "ok", "worker_id": worker_id}
