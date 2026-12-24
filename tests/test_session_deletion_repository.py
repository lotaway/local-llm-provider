from datetime import datetime, timezone
from unittest.mock import Mock

from infrastructure.conversation.mongo_session_deletion_repository import (
    MongoSessionDeletionJobRepository,
)


def test_session_deletion_job_is_owner_scoped_and_idempotent():
    jobs = Mock()
    jobs.find_one.return_value = None
    jobs.find_one_and_update.return_value = {
        "job_id": "job-1",
        "session_id": "session-1",
        "owner_id": "owner-a",
        "status": "awaiting_runs",
    }
    repository = MongoSessionDeletionJobRepository({"conversation_session_deletion_jobs": jobs})

    result = repository.enqueue("session-1", "owner-a")

    assert result["job_id"] == "job-1"
    assert jobs.find_one_and_update.call_args.args[0] == {
        "owner_id": "owner-a",
        "session_id": "session-1",
    }
    assert jobs.create_index.call_args_list[0].kwargs["unique"] is True


def test_session_deletion_job_claim_uses_expiring_lease():
    jobs = Mock()
    jobs.find_one_and_update.return_value = {"job_id": "job-1", "status": "processing"}
    repository = MongoSessionDeletionJobRepository({"conversation_session_deletion_jobs": jobs})

    repository.claim_next()

    query = jobs.find_one_and_update.call_args.args[0]
    update = jobs.find_one_and_update.call_args.args[1]

    assert query["$or"][3]["status"] == "processing"
    assert update["$inc"] == {"attempts": 1}
    assert update["$set"]["lease_expires_at"] > datetime.now(timezone.utc)



def test_session_deletion_claim_is_scoped_to_runtime_worker():
    jobs = Mock()
    jobs.find_one_and_update.return_value = {"job_id": "job-1", "status": "processing"}
    repository = MongoSessionDeletionJobRepository({"conversation_session_deletion_jobs": jobs})

    repository.claim_next("worker-a")

    query = jobs.find_one_and_update.call_args.args[0]
    update = jobs.find_one_and_update.call_args.args[1]

    assert query["$and"][1]["$or"] == [
        {"runtime_owner_worker_id": "worker-a"},
        {"runtime_owner_worker_id": {"$exists": False}},
        {"runtime_owner_worker_id": None},
    ]
    assert update["$set"]["runtime_owner_worker_id"] == "worker-a"


def test_session_deletion_enqueue_persists_runtime_worker_owner():
    jobs = Mock()
    jobs.find_one.return_value = None
    jobs.find_one_and_update.return_value = {
        "job_id": "job-1",
        "session_id": "session-1",
        "owner_id": "owner-a",
        "runtime_owner_worker_id": "worker-a",
    }
    repository = MongoSessionDeletionJobRepository({"conversation_session_deletion_jobs": jobs})

    repository.enqueue("session-1", "owner-a", "worker-a")

    assert jobs.find_one_and_update.call_args.args[1]["$setOnInsert"]["runtime_owner_worker_id"] == "worker-a"



def test_session_deletion_job_retries_with_bounded_backoff():
    jobs = Mock()
    repository = MongoSessionDeletionJobRepository({"conversation_session_deletion_jobs": jobs})
    job = {"job_id": "job-1", "attempts": 2}

    repository.retry(job, "ConnectionError")

    query = jobs.update_one.call_args.args[0]
    update = jobs.update_one.call_args.args[1]

    assert query == {"job_id": "job-1", "status": "processing"}
    assert update["$set"]["status"] == "retry"
    assert update["$set"]["last_error_type"] == "ConnectionError"
    assert update["$set"]["next_attempt_at"] > datetime.now(timezone.utc)


def test_failed_session_deletion_job_can_be_requeued_by_owner():
    jobs = Mock()
    jobs.find_one.side_effect = [
        {"job_id": "job-1", "status": "failed"},
        {"job_id": "job-1", "status": "pending", "attempts": 0},
    ]
    repository = MongoSessionDeletionJobRepository({"conversation_session_deletion_jobs": jobs})

    result = repository.enqueue("session-1", "owner-a")

    assert result["status"] == "pending"
    assert jobs.update_one.call_args.args[0] == {"job_id": "job-1", "status": "failed"}
    assert jobs.update_one.call_args.args[1]["$set"]["attempts"] == 0
