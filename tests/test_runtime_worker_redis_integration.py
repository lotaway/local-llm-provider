import os
import time
from datetime import datetime, timezone
from uuid import uuid4

import pytest
import redis
from fastapi import HTTPException

from application.runtime.runtime_worker_registry import RedisRuntimeWorkerRegistry
from application.runtime.shared_run_store import RedisRunStore
from infrastructure.conversation.mongo_session_deletion_repository import (
    MongoSessionDeletionJobRepository,
)
from interfaces.http.routes.agent_routes import AgentRunManager


pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not os.getenv("REDIS_URL", "").strip(),
        reason="REDIS_URL is required for the Redis integration test",
    ),
]


def manager_for_worker(worker_id, store, registry):
    manager = object.__new__(AgentRunManager)
    manager.run_store_backend = "redis"
    manager.shared_run_store = store
    manager.runtime_worker_id = worker_id
    manager.runtime_worker_registry = registry
    manager.session_latest = {}
    manager._store_versions = {}
    manager.runs = {}
    manager.tasks = {}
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
            "session_id": "session-a",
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

        registry_a.unregister(lease)
        lease = None

        with pytest.raises(HTTPException) as unavailable:
            proxy_manager.get_runtime_owner_worker(
                run_id,
                "client-a",
                {"role": "client"},
            )

        assert unavailable.value.status_code == 503
        assert proxy_manager.get_runtime_owner_worker(
            run_id,
            "client-a",
            {"role": "client"},
            allow_offline=True,
        ) is None
        assert proxy_manager.get_session_runtime_owner_worker(
            "session-a",
            "client-a",
            {"role": "client"},
            allow_offline=True,
        ) is None

        lease = registry_a.register(owner_id, "http://worker-a:8000", 60)
        client_a.pexpire(registry_a._key(owner_id), 1)
        time.sleep(0.02)

        with pytest.raises(HTTPException) as expired:
            proxy_manager.get_runtime_owner_worker(
                run_id,
                "client-a",
                {"role": "client"},
            )

        assert expired.value.status_code == 503
    finally:
        if lease is not None:
            registry_a.unregister(lease)
        if version is not None:
            store_a.delete(run_id, version)
        client_a.close()
        client_b.close()


def _free_port():
    import socket

    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        return server.getsockname()[1]


def _start_worker_process(worker_id, port, run_id, run_prefix, worker_prefix, secret, redis_url, mongo_url, mongo_db, repo_root):
    import subprocess
    import sys

    public_url = f"http://127.0.0.1:{port}"
    env = os.environ.copy()
    env.update({
        "REDIS_URL": redis_url,
        "TEST_MONGODB_URL": mongo_url,
        "TEST_MONGO_DB": mongo_db,
        "TEST_WORKER_ID": worker_id,
        "TEST_RUN_ID": run_id,
        "TEST_SESSION_ID": "session-a",
        "TEST_WORKER_PUBLIC_URL": public_url,
        "TEST_RUN_STORE_PREFIX": run_prefix,
        "TEST_WORKER_REGISTRY_PREFIX": worker_prefix,
        "AGENT_HOST_INTERNAL_TOKEN": secret,
        "AGENT_RUN_STORE_BACKEND": "file",
        "AGENT_HOST_WORKER_ID": "",
        "AGENT_HOST_PUBLIC_URL": "",
        "RUN_ADMISSION_BACKEND": "memory",
        "RESOURCE_LOCK_BACKEND": "memory",
        "GLOBAL_CONCURRENCY_BACKEND": "memory",
        "RUN_QUOTA_BACKEND": "memory",
        "WEB_CONCURRENCY": "1",
        "UVICORN_WORKERS": "1",
        "GUNICORN_WORKERS": "1",
    })
    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "test_support.runtime_worker_process_app:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--log-level",
            "warning",
        ],
        cwd=repo_root,
        env=env,
    )
    return process, public_url


def _wait_for_worker(process, base_url):
    import time

    import httpx

    for _ in range(100):
        if process.poll() is not None:
            raise RuntimeError("Runtime worker process exited before becoming ready")
        try:
            response = httpx.get(f"{base_url}/healthz", timeout=0.5)
            if response.status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.1)
    raise TimeoutError(f"Runtime worker did not become ready: {base_url}")


@pytest.mark.skipif(
    not os.getenv("MONGODB_URL", "").strip(),
    reason="MONGODB_URL is required for the Mongo Session deletion integration",
)
def test_two_host_processes_forward_and_fail_closed_after_owner_crash():
    import subprocess
    from pathlib import Path

    import httpx
    from pymongo import MongoClient

    redis_url = os.environ["REDIS_URL"]
    mongo_url = os.environ["MONGODB_URL"]
    mongo_db = f"runtime_worker_{uuid4().hex}"
    redis_client = redis.Redis.from_url(redis_url, decode_responses=True)
    mongo_client = MongoClient(mongo_url, serverSelectionTimeoutMS=5000)
    mongo_client.admin.command("ping")
    namespace = f"runtime-worker-process:{uuid4().hex}"
    run_prefix = f"{namespace}:runs:"
    worker_prefix = f"{namespace}:workers:"
    secret = uuid4().hex + uuid4().hex
    owner_id = f"owner-{uuid4().hex}"
    proxy_id = f"proxy-{uuid4().hex}"
    run_id = f"run-{uuid4().hex}"
    crash_run_id = f"run-{uuid4().hex}"
    owner_port = _free_port()
    proxy_port = _free_port()
    repo_root = Path(__file__).resolve().parents[1]
    store = RedisRunStore(redis_client, run_prefix)
    version = None
    owner_process = None
    proxy_process = None

    try:
        database = mongo_client[mongo_db]
        now = datetime.now(timezone.utc)
        database["conversation_sessions"].insert_one({
            "_id": "session-a",
            "owner_id": "client-a",
            "owner_type": "client",
            "status": "active",
            "created_at": now,
            "updated_at": now,
            "legal_hold": False,
        })
        database["conversation_sessions"].insert_one({
            "_id": "session-crash",
            "owner_id": "client-a",
            "owner_type": "client",
            "status": "active",
            "created_at": now,
            "updated_at": now,
            "legal_hold": False,
        })
        database["conversation_messages"].insert_one({
            "_id": "message-a",
            "message_id": "message-a",
            "session_id": "session-a",
            "owner_id": "client-a",
            "sequence": 1,
            "role": "user",
            "content": "seed message",
            "content_type": "text",
            "visibility": "user",
            "status": "committed",
            "idempotency_key": "seed-message-a",
            "created_at": now,
            "run_id": "seed-run",
            "metadata": {},
        })
        database["session_summaries"].insert_one({
            "summary_id": "summary-a",
            "session_id": "session-a",
            "owner_id": "client-a",
            "version": 1,
            "idempotency_key": "seed-summary-a",
            "coverage_end_sequence": 1,
        })
        database["conversation_memories"].insert_one({
            "memory_id": "memory-a",
            "owner_id": "client-a",
            "session_id": "session-a",
            "visibility": "private",
            "topic": "seed-topic",
            "status": "active",
            "idempotency_key": "seed-memory-a",
            "source_message_ids": ["message-a"],
        })
        database["conversation_memory_extraction_jobs"].insert_one({
            "job_id": "memory-job-a",
            "owner_id": "client-a",
            "session_id": "session-a",
            "idempotency_key": "seed-memory-job-a",
            "status": "pending",
            "next_attempt_at": now,
            "created_at": now,
        })
        version = store.save(run_id, {
            "run_id": run_id,
            "session_id": "session-a",
            "client_id": "client-a",
            "runtime_owner_worker_id": owner_id,
            "stored_response": {"run_id": run_id, "status": "waiting_human"},
            "runtime_state": {"status": "waiting_human"},
        })
        store.save(crash_run_id, {
            "run_id": crash_run_id,
            "session_id": "session-crash",
            "client_id": "client-a",
            "runtime_owner_worker_id": owner_id,
            "stored_response": {"run_id": crash_run_id, "status": "waiting_human"},
            "runtime_state": {"status": "waiting_human"},
        })

        owner_process, owner_url = _start_worker_process(
            owner_id,
            owner_port,
            run_id,
            run_prefix,
            worker_prefix,
            secret,
            redis_url,
            mongo_url,
            mongo_db,
            repo_root,
        )
        proxy_process, proxy_url = _start_worker_process(
            proxy_id,
            proxy_port,
            run_id,
            run_prefix,
            worker_prefix,
            secret,
            redis_url,
            mongo_url,
            mongo_db,
            repo_root,
        )

        _wait_for_worker(owner_process, owner_url)
        _wait_for_worker(proxy_process, proxy_url)

        headers = {"Authorization": "Bearer client-token"}
        direct = httpx.get(f"{owner_url}/v1/agents/runs/{run_id}", headers=headers, timeout=5)
        assert direct.status_code == 200
        forged = httpx.get(
            f"{owner_url}/v1/agents/runs/{run_id}",
            headers={**headers, "X-Agent-Host-Forward-Token": "forged"},
            timeout=5,
        )
        assert forged.status_code == 403

        requests = [
            ("GET", f"/v1/agents/runs/{run_id}", None, "run"),
            ("GET", f"/v1/agents/runs/{run_id}/context", None, "context"),
            ("GET", f"/v1/agents/runs/{run_id}/events?after_event_id=event-0&limit=5", None, "events"),
            (
                "POST",
                f"/v1/agents/runs/{run_id}/decisions",
                {"session_id": "session-a", "pending_id": "pending-1", "decision": "approve"},
                "decision",
            ),
            (
                "POST",
                f"/v1/agents/runs/{run_id}/client-results",
                {"session_id": "session-a", "execution_id": "execution-1", "success": True, "data": {}},
                "client-result",
            ),
            ("POST", f"/v1/agents/runs/{run_id}/cancel", None, "cancel"),
            ("GET", "/v1/agents/sessions/session-a/status", None, "session-status"),
        ]

        for method, path, payload, endpoint in requests:
            response = httpx.request(
                method,
                f"{proxy_url}{path}",
                headers=headers,
                json=payload,
                timeout=5,
            )
            assert response.status_code == 200
            assert response.json()["owner_worker_id"] == owner_id
            assert response.json()["endpoint"] == endpoint
            if endpoint == "decision":
                assert response.json()["decision"] == "approve"
            if endpoint == "client-result":
                assert response.json()["execution_id"] == "execution-1"
        deletion = httpx.delete(
            f"{proxy_url}/v1/agents/sessions/session-a",
            headers=headers,
            timeout=10,
        )

        assert deletion.status_code == 200
        assert deletion.json()["session_id"] == "session-a"
        assert deletion.json()["status"] == "completed"

        job = mongo_client[mongo_db]["conversation_session_deletion_jobs"].find_one({
            "session_id": "session-a",
            "owner_id": "client-a",
        })

        assert job["runtime_owner_worker_id"] == owner_id
        assert job["status"] == "completed"
        assert job["attempts"] == 1

        cleanup_steps = list(
            mongo_client[mongo_db]["session_deletion_cleanup_steps"].find({
                "session_id": "session-a",
            })
        )
        expected_steps = {
            "session",
            "run_delete",
            "message_list",
            "memory_list",
            "memory_delete_by_ids",
            "memory_delete",
            "memory_job_delete",
            "summary_delete",
            "message_delete",
        }
        assert {item["step"] for item in cleanup_steps} == expected_steps
        assert len(cleanup_steps) == len(expected_steps)
        assert {item["worker_id"] for item in cleanup_steps} == {owner_id}
        assert store.get(run_id) is None
        assert store.get(crash_run_id) is not None
        assert database["conversation_sessions"].find_one({"_id": "session-a"})["status"] == "deleted"
        assert database["conversation_messages"].count_documents({"session_id": "session-a", "owner_id": "client-a"}) == 0
        assert database["session_summaries"].count_documents({"session_id": "session-a", "owner_id": "client-a"}) == 0
        assert database["conversation_memories"].count_documents({"session_id": "session-a", "owner_id": "client-a"}) == 0
        assert database["conversation_memory_extraction_jobs"].count_documents({"session_id": "session-a", "owner_id": "client-a"}) == 0

        owner_process.kill()
        owner_process.wait(timeout=5)
        owner_process = None
        redis_client.pexpire(
            RedisRuntimeWorkerRegistry(redis_client, worker_prefix)._key(owner_id),
            1,
        )
        time.sleep(0.02)

        unavailable = httpx.get(
            f"{proxy_url}/v1/agents/runs/{crash_run_id}",
            headers={"Authorization": "Bearer client-token"},
            timeout=5,
        )

        assert unavailable.status_code == 503

        takeover = httpx.delete(
            f"{proxy_url}/v1/agents/sessions/session-crash",
            headers={"Authorization": "Bearer client-token"},
            timeout=10,
        )

        assert takeover.status_code == 200
        assert takeover.json()["status"] == "completed"
        takeover_job = database["conversation_session_deletion_jobs"].find_one({
            "session_id": "session-crash",
            "owner_id": "client-a",
        })
        assert takeover_job["runtime_owner_worker_id"] == proxy_id
        assert takeover_job["status"] == "completed"
        assert store.get(crash_run_id) is None
        assert database["conversation_sessions"].find_one({"_id": "session-crash"})["status"] == "deleted"
    finally:
        for process in (owner_process, proxy_process):
            if process is not None and process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
        keys = list(redis_client.scan_iter(match=f"{namespace}:*"))
        if keys:
            redis_client.delete(*keys)
        redis_client.close()
        mongo_client.drop_database(mongo_db)
        mongo_client.close()


@pytest.mark.skipif(
    not os.getenv("MONGODB_URL", "").strip(),
    reason="MONGODB_URL is required for the Mongo Session deletion integration",
)
def test_session_deletion_job_moves_to_live_worker_after_owner_lease_expires():
    from datetime import datetime, timezone

    from pymongo import MongoClient

    redis_client = redis.Redis.from_url(os.environ["REDIS_URL"], decode_responses=True)
    mongo_client = MongoClient(os.environ["MONGODB_URL"], serverSelectionTimeoutMS=5000)
    namespace = f"session-deletion-takeover:{uuid4().hex}"
    database_name = f"session_deletion_takeover_{uuid4().hex}"
    owner_id = f"owner-{uuid4().hex}"
    replacement_id = f"replacement-{uuid4().hex}"
    owner_registry = RedisRuntimeWorkerRegistry(redis_client, f"{namespace}:workers:")
    replacement_registry = RedisRuntimeWorkerRegistry(redis_client, f"{namespace}:workers:")
    owner_lease = None
    replacement_lease = None

    try:
        owner_lease = owner_registry.register(owner_id, "http://owner:8000", 30)
        repository = MongoSessionDeletionJobRepository(mongo_client[database_name])
        session_id = f"session-{uuid4().hex}"
        job = repository.enqueue(session_id, "client-a", owner_id)

        redis_client.pexpire(owner_registry._key(owner_id), 1)
        time.sleep(0.02)
        replacement_lease = replacement_registry.register(
            replacement_id,
            "http://replacement:8000",
            30,
        )
        online_ids = [
            item["worker_id"]
            for item in replacement_registry.list_online()
        ]

        claimed = repository.claim_next(replacement_id, online_ids)

        assert job["runtime_owner_worker_id"] == owner_id
        assert owner_id not in online_ids
        assert replacement_id in online_ids
        assert claimed["job_id"] == job["job_id"]
        assert claimed["runtime_owner_worker_id"] == replacement_id
        assert claimed["status"] == "processing"
    finally:
        if owner_lease is not None:
            owner_registry.unregister(owner_lease)
        if replacement_lease is not None:
            replacement_registry.unregister(replacement_lease)
        mongo_client.drop_database(database_name)
        mongo_client.close()
        redis_client.close()
