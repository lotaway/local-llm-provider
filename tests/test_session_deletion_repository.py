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


def test_expired_deletion_lease_is_reclaimed_only_by_same_runtime_worker():
    from copy import deepcopy
    from datetime import timedelta

    class Collection:
        def __init__(self, document):
            self.document = deepcopy(document)

        def create_index(self, *args, **kwargs):
            return None

        def _matches(self, document, query):
            for key, expected in query.items():
                if key == "$and":
                    if not all(self._matches(document, item) for item in expected):
                        return False
                    continue
                if key == "$or":
                    if not any(self._matches(document, item) for item in expected):
                        return False
                    continue
                actual = document.get(key)
                if isinstance(expected, dict):
                    if "$exists" in expected and (key in document) != expected["$exists"]:
                        return False
                    if "$lte" in expected and not (actual is not None and actual <= expected["$lte"]):
                        return False
                    if "$nin" in expected and actual in expected["$nin"]:
                        return False
                elif actual != expected:
                    return False
            return True

        def find_one_and_update(self, query, update, **kwargs):
            if not self._matches(self.document, query):
                return None
            self.document.update(deepcopy(update.get("$set", {})))
            for key, value in update.get("$inc", {}).items():
                self.document[key] = int(self.document.get(key) or 0) + value
            return deepcopy(self.document)

    now = datetime.now(timezone.utc)
    collection = Collection({
        "job_id": "job-1",
        "session_id": "session-1",
        "owner_id": "owner-a",
        "runtime_owner_worker_id": "worker-a",
        "status": "processing",
        "attempts": 1,
        "lease_expires_at": now - timedelta(seconds=1),
        "created_at": now - timedelta(minutes=1),
    })
    repository = MongoSessionDeletionJobRepository({"conversation_session_deletion_jobs": collection})

    assert repository.claim_next("worker-b") is None

    reclaimed = repository.claim_next("worker-a")

    assert reclaimed["runtime_owner_worker_id"] == "worker-a"
    assert reclaimed["status"] == "processing"
    assert reclaimed["attempts"] == 2
    assert reclaimed["lease_expires_at"] > now


def test_session_deletion_job_can_be_taken_over_when_assigned_worker_is_offline():
    from copy import deepcopy

    class Collection:
        def __init__(self, document):
            self.document = deepcopy(document)

        def create_index(self, *args, **kwargs):
            return None

        def _matches(self, document, query):
            for key, expected in query.items():
                if key == "$and":
                    if not all(self._matches(document, item) for item in expected):
                        return False
                    continue
                if key == "$or":
                    if not any(self._matches(document, item) for item in expected):
                        return False
                    continue
                actual = document.get(key)
                if isinstance(expected, dict):
                    if "$exists" in expected and (key in document) != expected["$exists"]:
                        return False
                    if "$lte" in expected and not (actual is not None and actual <= expected["$lte"]):
                        return False
                    if "$nin" in expected and actual in expected["$nin"]:
                        return False
                elif actual != expected:
                    return False
            return True

        def find_one_and_update(self, query, update, **kwargs):
            if not self._matches(self.document, query):
                return None
            self.document.update(deepcopy(update.get("$set", {})))
            for key, value in update.get("$inc", {}).items():
                self.document[key] = int(self.document.get(key) or 0) + value
            return deepcopy(self.document)

    now = datetime.now(timezone.utc)
    collection = Collection({
        "job_id": "job-1",
        "session_id": "session-1",
        "owner_id": "owner-a",
        "runtime_owner_worker_id": "worker-a",
        "status": "pending",
        "attempts": 0,
        "next_attempt_at": now,
        "created_at": now,
    })
    repository = MongoSessionDeletionJobRepository({"conversation_session_deletion_jobs": collection})

    claimed = repository.claim_next("worker-b", ["worker-b"])

    assert claimed["runtime_owner_worker_id"] == "worker-b"
    assert claimed["status"] == "processing"
    assert claimed["attempts"] == 1


def test_session_deletion_progress_and_completion_are_fenced_by_worker_owner():
    jobs = Mock()
    jobs.update_one.return_value.modified_count = 1
    repository = MongoSessionDeletionJobRepository({"conversation_session_deletion_jobs": jobs})

    assert repository.mark_runs_cleared("job-1", "worker-a") is True
    assert jobs.update_one.call_args.args[0] == {
        "job_id": "job-1",
        "status": "processing",
        "runtime_owner_worker_id": "worker-a",
    }

    assert repository.complete("job-1", "worker-a") is True
    assert jobs.update_one.call_args.args[0] == {
        "job_id": "job-1",
        "status": "processing",
        "runtime_owner_worker_id": "worker-a",
    }


def test_session_deletion_retry_is_fenced_by_claiming_worker():
    jobs = Mock()
    repository = MongoSessionDeletionJobRepository({"conversation_session_deletion_jobs": jobs})

    repository.retry(
        {
            "job_id": "job-1",
            "attempts": 2,
            "runtime_owner_worker_id": "worker-a",
        },
        "ConnectionError",
    )

    assert jobs.update_one.call_args.args[0] == {
        "job_id": "job-1",
        "status": "processing",
        "runtime_owner_worker_id": "worker-a",
    }
