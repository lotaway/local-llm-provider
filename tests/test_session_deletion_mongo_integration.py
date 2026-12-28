import multiprocessing
import os
from datetime import datetime, timedelta, timezone
from uuid import uuid4

import pytest
from pymongo import MongoClient

from infrastructure.conversation.mongo_session_deletion_repository import (
    MongoSessionDeletionJobRepository,
)


MONGODB_URL = os.getenv("MONGODB_URL", "").strip()

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not MONGODB_URL,
        reason="MONGODB_URL is required for the Mongo Session deletion integration test",
    ),
]


def _claim_job(mongodb_url, database_name, worker_id, result_queue):
    client = MongoClient(mongodb_url, serverSelectionTimeoutMS=3000, tz_aware=True)
    try:
        repository = MongoSessionDeletionJobRepository(client[database_name])
        result_queue.put(repository.claim_next(worker_id))
    finally:
        client.close()


def test_expired_session_deletion_lease_is_reclaimed_by_same_worker_after_process_restart():
    client = MongoClient(MONGODB_URL, serverSelectionTimeoutMS=3000, tz_aware=True)
    database_name = f"session_deletion_integration_{uuid4().hex}"
    database = client[database_name]
    collection = database["conversation_session_deletion_jobs"]
    worker_id = f"worker-{uuid4().hex}"
    session_id = f"session-{uuid4().hex}"
    owner_id = f"owner-{uuid4().hex}"

    try:
        repository = MongoSessionDeletionJobRepository(database)
        repository.enqueue(session_id, owner_id, worker_id)
        claimed = repository.claim_next(worker_id)

        assert claimed is not None
        assert claimed["runtime_owner_worker_id"] == worker_id
        assert claimed["status"] == "processing"

        collection.update_one(
            {"job_id": claimed["job_id"]},
            {"$set": {"lease_expires_at": datetime.now(timezone.utc) - timedelta(seconds=1)}},
        )

        context = multiprocessing.get_context("spawn")
        queue = context.Queue()
        other_worker = context.Process(
            target=_claim_job,
            args=(MONGODB_URL, database_name, f"other-{uuid4().hex}", queue),
        )
        other_worker.start()
        other_worker.join(timeout=15)
        if other_worker.is_alive():
            other_worker.terminate()
            other_worker.join(timeout=5)

        assert other_worker.exitcode == 0
        assert queue.get(timeout=2) is None

        restarted_worker = context.Process(
            target=_claim_job,
            args=(MONGODB_URL, database_name, worker_id, queue),
        )
        restarted_worker.start()
        restarted_worker.join(timeout=15)
        if restarted_worker.is_alive():
            restarted_worker.terminate()
            restarted_worker.join(timeout=5)

        assert restarted_worker.exitcode == 0
        reclaimed = queue.get(timeout=2)
        assert reclaimed["job_id"] == claimed["job_id"]
        assert reclaimed["runtime_owner_worker_id"] == worker_id
        assert reclaimed["status"] == "processing"
        assert reclaimed["attempts"] == 2
        assert reclaimed["lease_expires_at"] > datetime.now(timezone.utc)
    finally:
        client.drop_database(database_name)
        client.close()
