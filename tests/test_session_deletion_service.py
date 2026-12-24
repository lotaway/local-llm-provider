import asyncio

from application.conversation.session_deletion import SessionDeletionService
from domain.conversation.session_errors import SessionNotFound


class Sessions:
    def __init__(self):
        self.deleted = []

    def delete(self, session_id, owner_id):
        self.deleted.append((session_id, owner_id))

    def get(self, session_id, owner_id):
        if (session_id, owner_id) not in self.deleted:
            raise SessionNotFound("Session not found")
        return object()


class Jobs:
    def __init__(self):
        self.job = None

    def enqueue(self, session_id, owner_id, runtime_owner_worker_id=None):
        if self.job is None:
            self.job = {
                "job_id": "job-1",
                "session_id": session_id,
                "owner_id": owner_id,
                "runtime_owner_worker_id": runtime_owner_worker_id,
                "status": "awaiting_runs",
                "runs_cleared": False,
                "attempts": 0,
            }
        return dict(self.job)

    def mark_runs_cleared(self, job_id, worker_id=None):
        if worker_id and self.job.get("runtime_owner_worker_id") != worker_id:
            return False
        self.job["status"] = "processing"
        self.job["runs_cleared"] = True
        return True

    def claim_next(self, worker_id=None, online_worker_ids=None):
        owner_id = self.job.get("runtime_owner_worker_id") if self.job else None
        if self.job and worker_id and owner_id not in {None, worker_id}:
            if online_worker_ids is None or owner_id in online_worker_ids:
                return None
        if self.job and worker_id and owner_id != worker_id:
            self.job["runtime_owner_worker_id"] = worker_id
        if self.job and self.job["status"] in {"awaiting_runs", "pending", "retry"}:
            self.job["status"] = "processing"
            self.job["attempts"] += 1
            return dict(self.job)
        return None

    def complete(self, job_id, worker_id=None):
        if worker_id and self.job.get("runtime_owner_worker_id") != worker_id:
            return False
        self.job["status"] = "completed"
        return True

    def retry(self, job, error_type):
        self.job["status"] = "retry"
        self.job["last_error_type"] = error_type

    def get_for_session(self, session_id, owner_id):
        if self.job and self.job["session_id"] == session_id and self.job["owner_id"] == owner_id:
            return dict(self.job)
        return None


class RunManager:
    def __init__(self):
        self.deleted = []

    async def delete_session_runs(self, session_id, owner_id):
        self.deleted.append((session_id, owner_id))
        self.loop = asyncio.get_running_loop()


class Repository:
    def __init__(self, fail=False):
        self.fail = fail
        self.deleted = []

    def delete_for_session(self, session_id, owner_id):
        if self.fail:
            raise ConnectionError("temporary storage failure")
        self.deleted.append((session_id, owner_id))
        return 1

    def list_message_ids_for_session(self, session_id, owner_id):
        return ["message-1"]

    def list_for_session(self, session_id, owner_id, source_message_ids=None):
        return [{"memory_id": "memory-1"}]

    def delete_by_ids(self, owner_id, memory_ids):
        self.deleted.append((owner_id, tuple(memory_ids)))
        return len(memory_ids)


class Indexer:
    def __init__(self):
        self.calls = 0

    def delete_scope(self, owner_id, session_id):
        self.calls += 1
        if self.calls == 1:
            raise ConnectionError("index unavailable")
        return {"milvus": 1, "elasticsearch": 1, "neo4j": 1}

    def delete_memory_ids(self, owner_id, memory_ids):
        return {"milvus": 1, "elasticsearch": 1, "neo4j": 1}


def build_service(indexer=None, messages=None, worker_id=None, jobs=None, worker_registry=None):
    sessions = Sessions()
    jobs = jobs or Jobs()
    run_manager = RunManager()
    summaries = Repository()
    memories = Repository()
    memory_jobs = Repository()
    messages = messages or Repository()
    service = SessionDeletionService(
        sessions,
        jobs,
        messages,
        summaries,
        memories,
        memory_jobs,
        run_manager,
        indexer,
        worker_id=worker_id,
        worker_registry=worker_registry,
    )
    return service, sessions, jobs, run_manager, messages, summaries, memories, memory_jobs


def test_session_deletion_retries_index_failure_before_removing_source_records():
    indexer = Indexer()
    service, sessions, jobs, runs, messages, summaries, memories, memory_jobs = build_service(indexer)

    result = asyncio.run(service.delete("session-1", "owner-1"))

    assert result["status"] == "retry"
    assert sessions.deleted == [("session-1", "owner-1")]
    assert runs.deleted == [("session-1", "owner-1")]
    assert messages.deleted == []
    assert summaries.deleted == []
    assert memories.deleted == []

    assert service.process_next() is True

    assert jobs.job["status"] == "completed"
    assert messages.deleted == [("session-1", "owner-1")]
    assert summaries.deleted == [("session-1", "owner-1")]
    assert memories.deleted == [
        ("owner-1", ("memory-1",)),
        ("session-1", "owner-1"),
    ]
    assert memory_jobs.deleted == [("session-1", "owner-1")]


def test_session_deletion_is_idempotent_for_completed_jobs():
    service, sessions, jobs, runs, *_ = build_service()

    first = asyncio.run(service.delete("session-1", "owner-1"))
    second = asyncio.run(service.delete("session-1", "owner-1"))

    assert first["job_id"] == second["job_id"]
    assert jobs.job["status"] == "completed"
    assert len(runs.deleted) == 1



def test_session_deletion_job_is_claimed_only_by_assigned_runtime_worker():
    jobs = Jobs()
    owner_service, *_ = build_service(worker_id="worker-a", jobs=jobs)
    other_service, *_ = build_service(worker_id="worker-b", jobs=jobs)
    jobs.enqueue("session-1", "owner-1", "worker-a")

    assert other_service.process_next() is False
    assert owner_service.process_next() is True
    assert jobs.job["runtime_owner_worker_id"] == "worker-a"
    assert jobs.job["status"] == "completed"



def test_session_deletion_status_is_owner_scoped():
    service, sessions, jobs, *_ = build_service()

    asyncio.run(service.delete("session-1", "owner-1"))

    assert service.get_status("session-1", "owner-1")["status"] == "completed"
    try:
        service.get_status("session-1", "owner-2")
    except SessionNotFound:
        pass
    else:
        raise AssertionError("foreign owner must not read deletion status")


def test_session_run_cleanup_uses_the_callers_event_loop():
    service, _, _, runs, *_ = build_service()

    async def run():
        current_loop = asyncio.get_running_loop()
        await service.delete("session-1", "owner-1")
        assert runs.loop is current_loop

    asyncio.run(run())


def test_session_deletion_service_takes_over_job_after_owner_worker_disappears():
    class WorkerRegistry:
        def list_online(self):
            return [{"worker_id": "worker-b"}]

    jobs = Jobs()
    jobs.enqueue("session-1", "owner-1", "worker-a")
    service, _, _, runs, *_ = build_service(
        worker_id="worker-b",
        jobs=jobs,
        worker_registry=WorkerRegistry(),
    )

    assert asyncio.run(service.process_next_async()) is True
    assert jobs.job["runtime_owner_worker_id"] == "worker-b"
    assert jobs.job["status"] == "completed"
    assert runs.deleted == [("session-1", "owner-1")]


def test_stale_session_deletion_worker_stops_after_job_owner_changes():
    jobs = Jobs()
    jobs.enqueue("session-1", "owner-1", "worker-a")

    class ReassigningRunManager:
        async def delete_session_runs(self, session_id, owner_id):
            jobs.job["runtime_owner_worker_id"] = "worker-b"

    service, _, _, _, messages, *_ = build_service(
        worker_id="worker-a",
        jobs=jobs,
        worker_registry=type("Registry", (), {
            "list_online": lambda self: [{"worker_id": "worker-a"}, {"worker_id": "worker-b"}]
        })(),
    )
    service._run_manager = ReassigningRunManager()

    assert asyncio.run(service.process_next_async()) is True
    assert jobs.job["runtime_owner_worker_id"] == "worker-b"
    assert jobs.job["runs_cleared"] is False
    assert messages.deleted == []


def test_session_deletion_worker_fails_closed_when_worker_registry_is_unavailable():
    jobs = Jobs()
    jobs.enqueue("session-1", "owner-1", "worker-a")

    class UnavailableRegistry:
        def list_online(self):
            raise ConnectionError("Redis unavailable")

    service, _, _, runs, *_ = build_service(
        worker_id="worker-b",
        jobs=jobs,
        worker_registry=UnavailableRegistry(),
    )

    try:
        asyncio.run(service.process_next_async())
    except ConnectionError:
        pass
    else:
        raise AssertionError("worker registry failure must block takeover")

    assert jobs.job["runtime_owner_worker_id"] == "worker-a"
    assert runs.deleted == []
