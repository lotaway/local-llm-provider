from datetime import datetime, timedelta, timezone
from typing import Any
from uuid import uuid4

from pymongo import ReturnDocument
from pymongo.errors import DuplicateKeyError
from pymongo.collection import Collection


class MongoSessionDeletionJobRepository:
    MAX_ATTEMPTS = 12
    LEASE_SECONDS = 300

    def __init__(self, database: Any):
        self._jobs: Collection = database["conversation_session_deletion_jobs"]
        self._jobs.create_index([("owner_id", 1), ("session_id", 1)], unique=True)
        self._jobs.create_index([("status", 1), ("next_attempt_at", 1), ("created_at", 1)])
        self._jobs.create_index([("status", 1), ("lease_expires_at", 1)])
        self._jobs.create_index([("runtime_owner_worker_id", 1), ("status", 1), ("next_attempt_at", 1), ("created_at", 1)])
        self._jobs.create_index([("runtime_owner_worker_id", 1), ("status", 1), ("lease_expires_at", 1)])

    def enqueue(
        self,
        session_id: str,
        owner_id: str,
        runtime_owner_worker_id: str | None = None,
    ) -> dict[str, Any]:
        if not session_id or not owner_id:
            raise ValueError("session_id and owner_id are required")
        now = datetime.now(timezone.utc)
        existing = self._jobs.find_one({"owner_id": owner_id, "session_id": session_id})
        if existing is not None:
            if existing.get("status") == "failed":
                updates = {
                    "status": "pending",
                    "attempts": 0,
                    "next_attempt_at": now,
                    "updated_at": now,
                    "last_error_type": None,
                }
                if runtime_owner_worker_id and not existing.get("runtime_owner_worker_id"):
                    updates["runtime_owner_worker_id"] = runtime_owner_worker_id
                self._jobs.update_one(
                    {"job_id": existing["job_id"], "status": "failed"},
                    {"$set": updates},
                )
                return self.get_for_session(session_id, owner_id)
            if runtime_owner_worker_id and not existing.get("runtime_owner_worker_id"):
                self._jobs.update_one(
                    {"job_id": existing["job_id"]},
                    {"$set": {"runtime_owner_worker_id": runtime_owner_worker_id}},
                )
                existing["runtime_owner_worker_id"] = runtime_owner_worker_id
            return existing
        try:
            return self._jobs.find_one_and_update(
                {"owner_id": owner_id, "session_id": session_id},
                {
                    "$setOnInsert": {
                        "job_id": str(uuid4()),
                        "session_id": session_id,
                        "owner_id": owner_id,
                        "runtime_owner_worker_id": runtime_owner_worker_id,
                        "status": "awaiting_runs",
                        "attempts": 0,
                        "next_attempt_at": now,
                        "created_at": now,
                        "updated_at": now,
                    }
                },
                upsert=True,
                return_document=ReturnDocument.AFTER,
            )
        except DuplicateKeyError:
            return self.get_for_session(session_id, owner_id)

    def mark_runs_cleared(self, job_id: str, worker_id: str | None = None) -> bool:
        now = datetime.now(timezone.utc)
        query = {"job_id": job_id, "status": "processing"}
        if worker_id:
            query["runtime_owner_worker_id"] = worker_id
        result = self._jobs.update_one(
            query,
            {"$set": {"runs_cleared": True, "updated_at": now}},
        )
        return result.modified_count == 1

    def claim_next(
        self,
        worker_id: str | None = None,
        online_worker_ids: list[str] | None = None,
    ) -> dict[str, Any] | None:
        now = datetime.now(timezone.utc)
        eligible = {
            "$or": [
                {"status": "awaiting_runs"},
                {"status": "pending", "next_attempt_at": {"$lte": now}},
                {"status": "retry", "next_attempt_at": {"$lte": now}},
                {"status": "processing", "lease_expires_at": {"$lte": now}},
            ]
        }
        query = eligible
        updates = {
            "status": "processing",
            "lease_expires_at": now + timedelta(seconds=self.LEASE_SECONDS),
            "last_attempt_at": now,
            "updated_at": now,
        }
        if worker_id:
            owner_scope = [
                {"runtime_owner_worker_id": worker_id},
                {"runtime_owner_worker_id": {"$exists": False}},
                {"runtime_owner_worker_id": None},
            ]
            if online_worker_ids is not None:
                online_ids = list(dict.fromkeys(str(item) for item in online_worker_ids if item))
                if worker_id not in online_ids:
                    raise RuntimeError("Current Runtime worker is not registered online")
                owner_scope.append({"runtime_owner_worker_id": {"$nin": online_ids}})
            query = {
                "$and": [
                    eligible,
                    {"$or": owner_scope},
                ]
            }
            updates["runtime_owner_worker_id"] = worker_id
        return self._jobs.find_one_and_update(
            query,
            {"$set": updates, "$inc": {"attempts": 1}},
            sort=[("created_at", 1)],
            return_document=ReturnDocument.AFTER,
        )

    def complete(self, job_id: str, worker_id: str | None = None) -> bool:
        now = datetime.now(timezone.utc)
        query = {"job_id": job_id, "status": "processing"}
        if worker_id:
            query["runtime_owner_worker_id"] = worker_id
        result = self._jobs.update_one(
            query,
            {"$set": {
                "status": "completed",
                "completed_at": now,
                "updated_at": now,
                "lease_expires_at": None,
                "last_error_type": None,
            }},
        )
        return result.modified_count == 1

    def retry(self, job: dict[str, Any], error_type: str) -> None:
        attempts = int(job.get("attempts") or 1)
        failed = attempts >= self.MAX_ATTEMPTS
        now = datetime.now(timezone.utc)
        delay = min(3600, 5 * (2 ** min(attempts, 9)))
        query = {"job_id": job["job_id"], "status": "processing"}
        if job.get("runtime_owner_worker_id"):
            query["runtime_owner_worker_id"] = job["runtime_owner_worker_id"]
        self._jobs.update_one(
            query,
            {"$set": {
                "status": "failed" if failed else "retry",
                "next_attempt_at": now + timedelta(seconds=delay),
                "updated_at": now,
                "lease_expires_at": None,
                "last_error_type": str(error_type)[:100],
            }},
        )

    def get_for_session(self, session_id: str, owner_id: str) -> dict[str, Any] | None:
        return self._jobs.find_one({"session_id": session_id, "owner_id": owner_id})
