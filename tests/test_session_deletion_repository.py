from datetime import datetime, timezone
from unittest.mock import Mock

from infrastructure.conversation.mongo_session_deletion_repository import (
    MongoSessionDeletionJobRepository,
)


def test_session_deletion_job_is_owner_scoped_and_idempotent():
    jobs = Mock()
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

    assert {"status": "processing", "lease_expires_at": {"$lte": query["$or"][2]["lease_expires_at"]["$lte"]}} not in query["$or"]
    assert query["$or"][2]["status"] == "processing"
    assert update["$inc"] == {"attempts": 1}
    assert update["$set"]["lease_expires_at"] > datetime.now(timezone.utc)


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
