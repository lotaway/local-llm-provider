import hashlib
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from typing import Any
from uuid import uuid4

from pymongo import ReturnDocument
from pymongo.collection import Collection
from pymongo.errors import DuplicateKeyError

from domain.sensitive_data import redact_persisted_data, redact_persisted_text

from domain.conversation.memory_candidate import ConversationMemoryCandidate
from domain.conversation.memory_extraction import ConversationMemoryRepository, MemoryExtractionJobRepository


class MongoConversationMemoryRepository(ConversationMemoryRepository):
    def __init__(self, database: Any):
        self._memories: Collection = database["conversation_memories"]
        self._sessions: Collection = database["conversation_sessions"]
        self._create_indexes()

    def _create_indexes(self) -> None:
        self._memories.create_index("memory_id", unique=True)
        try:
            self._memories.drop_index("idempotency_key_1")
        except Exception:
            pass
        self._memories.create_index([("owner_id", 1), ("idempotency_key", 1)], unique=True)
        self._memories.create_index([("owner_id", 1), ("topic", 1), ("status", 1)])
        self._memories.create_index([("owner_id", 1), ("topic", 1)], unique=True, partialFilterExpression={"status": "active"})
        self._memories.create_index([("owner_id", 1), ("status", 1), ("expires_at", 1)])

    def save_or_supersede(self, candidate: ConversationMemoryCandidate) -> dict[str, Any]:
        candidate = replace(
            candidate,
            content=redact_persisted_text(candidate.content),
            feedback_signal=redact_persisted_data(dict(candidate.feedback_signal)),
        )
        if candidate.session_id:
            session = self._sessions.find_one({
                "_id": candidate.session_id,
                "owner_id": candidate.owner_id,
            })
            if session is None or session.get("status") == "deleted":
                raise ValueError("Cannot create memory for a missing or deleted Session")
        existing = self._memories.find_one({
            "owner_id": candidate.owner_id,
            "idempotency_key": candidate.idempotency_key,
        })
        if existing:
            return existing
        for _ in range(3):
            previous = self._memories.find_one(
                {"owner_id": candidate.owner_id, "topic": candidate.topic, "visibility": "private"},
                sort=[("version", -1)],
            )
            active = previous if previous and previous.get("status") == "active" else None
            if active and self._is_expired(active):
                self._memories.update_one(
                    {"memory_id": active["memory_id"], "status": "active"},
                    {"$set": {"status": "expired", "updated_at": datetime.now(timezone.utc)}},
                )
                active = None
            if active and active.get("content") == candidate.content:
                return active
            memory_id = str(uuid4())
            record = self._record(candidate, memory_id, previous)
            if active:
                self._memories.update_one(
                    {"memory_id": active["memory_id"], "status": "active"},
                    {"$set": {
                        "status": "superseded",
                        "superseded_by": record["topic_version"],
                        "updated_at": datetime.now(timezone.utc),
                    }},
                )
            try:
                self._memories.insert_one(record)
                return record
            except DuplicateKeyError:
                existing = self._memories.find_one({
                    "owner_id": candidate.owner_id,
                    "idempotency_key": candidate.idempotency_key,
                })
                if existing:
                    return existing
        raise RuntimeError("conversation memory version conflict")

    @staticmethod
    def _is_expired(memory: dict) -> bool:
        expires_at = memory.get("expires_at")
        if expires_at is None:
            return False
        if isinstance(expires_at, str):
            expires_at = datetime.fromisoformat(expires_at)
        if expires_at.tzinfo is None:
            expires_at = expires_at.replace(tzinfo=timezone.utc)
        return expires_at <= datetime.now(timezone.utc)

    @staticmethod
    def _record(candidate: ConversationMemoryCandidate, memory_id: str, previous: dict | None) -> dict:
        now = datetime.now(timezone.utc)
        scope = "|".join(("private", candidate.owner_id, candidate.session_id or ""))
        scope_id = hashlib.sha256(scope.encode()).hexdigest()[:16]
        version = int(previous.get("version", 0)) + 1 if previous else 1
        topic_version = f"{scope_id}::{candidate.topic}_v{version}"
        return {
            "memory_id": memory_id,
            "topic_version": topic_version,
            "owner_id": candidate.owner_id,
            "session_id": candidate.session_id,
            "run_id": candidate.run_id,
            "topic": candidate.topic,
            "category": candidate.category,
            "content": candidate.content,
            "source_message_ids": list(candidate.source_message_ids),
            "confidence": candidate.confidence,
            "importance": candidate.importance,
            "visibility": candidate.visibility,
            "source_type": "long_term_memory",
            "status": "active",
            "version": version,
            "supersedes_id": previous.get("topic_version") if previous else None,
            "supersedes_memory_id": previous.get("memory_id") if previous else None,
            "superseded_by": None,
            "expires_at": candidate.expires_at,
            "permanent": candidate.permanent,
            "feedback_signal": dict(candidate.feedback_signal or {}),
            "idempotency_key": candidate.idempotency_key,
            "created_at": candidate.created_at or now,
            "updated_at": now,
        }

    def list_for_session(
        self, session_id: str, owner_id: str, source_message_ids: list[str] | None = None
    ) -> list[dict[str, Any]]:
        if not session_id or not owner_id:
            raise ValueError("session_id and owner_id are required")
        scopes = [{"session_id": session_id}]
        if source_message_ids:
            scopes.append({"source_message_ids": {"$in": list(source_message_ids)}})
        return list(self._memories.find({
            "owner_id": owner_id,
            "visibility": "private",
            "$or": scopes,
        }))

    def delete_by_ids(self, owner_id: str, memory_ids: list[str]) -> int:
        if not owner_id or not memory_ids:
            return 0
        result = self._memories.delete_many({
            "owner_id": owner_id,
            "visibility": "private",
            "memory_id": {"$in": list(memory_ids)},
        })
        return int(result.deleted_count)

    def delete_for_session(self, session_id: str, owner_id: str) -> int:
        if not session_id or not owner_id:
            raise ValueError("session_id and owner_id are required")
        result = self._memories.delete_many({
            "session_id": session_id,
            "owner_id": owner_id,
            "visibility": "private",
        })
        return int(result.deleted_count)

    def get_by_id(self, memory_id: str, owner_id: str) -> dict[str, Any] | None:
        return self._memories.find_one({
            "memory_id": memory_id,
            "owner_id": owner_id,
            "visibility": "private",
            "status": "active",
            "$or": [
                {"expires_at": None},
                {"expires_at": {"$exists": False}},
                {"expires_at": {"$gt": datetime.now(timezone.utc)}},
            ],
        })

    def invalidate(self, memory_id: str, owner_id: str, reason: str) -> bool:
        result = self._memories.update_one(
            {"memory_id": memory_id, "owner_id": owner_id, "status": "active"},
            {"$set": {
                "status": "invalidated",
                "invalidation_reason": reason[:300],
                "invalidated_at": datetime.now(timezone.utc),
                "updated_at": datetime.now(timezone.utc),
            }},
        )
        return result.modified_count == 1

    def list_active(self, owner_id: str, limit: int = 100) -> list[dict[str, Any]]:
        now = datetime.now(timezone.utc)
        cursor = self._memories.find({
            "owner_id": owner_id,
            "visibility": "private",
            "status": "active",
            "$or": [
                {"expires_at": None},
                {"expires_at": {"$exists": False}},
                {"expires_at": {"$gt": now}},
            ],
        }).sort("updated_at", -1).limit(max(1, min(limit, 100)))
        return list(cursor)

    def active_memory_ids(self, owner_id: str, memory_ids: list[str]) -> set[str]:
        if not memory_ids:
            return set()
        now = datetime.now(timezone.utc)
        query = {
            "owner_id": owner_id,
            "visibility": "private",
            "memory_id": {"$in": memory_ids},
            "status": "active",
            "$or": [
                {"expires_at": None},
                {"expires_at": {"$exists": False}},
                {"expires_at": {"$gt": now}},
            ],
        }
        return {item["memory_id"] for item in self._memories.find(query, {"memory_id": 1})}


class MongoMemoryExtractionJobRepository(MemoryExtractionJobRepository):
    MAX_ATTEMPTS = 5
    LEASE_SECONDS = 300

    def __init__(self, database: Any):
        self._jobs: Collection = database["conversation_memory_extraction_jobs"]
        self._create_indexes()

    def _create_indexes(self) -> None:
        try:
            self._jobs.drop_index("idempotency_key_1")
        except Exception:
            pass
        self._jobs.create_index([("owner_id", 1), ("idempotency_key", 1)], unique=True)
        self._jobs.create_index([("status", 1), ("next_attempt_at", 1), ("created_at", 1)])
        self._jobs.create_index([("status", 1), ("lease_expires_at", 1)])

    def enqueue(self, run_id: str, session_id: str, owner_id: str, run_status: str) -> dict[str, Any]:
        now = datetime.now(timezone.utc)
        key = f"{owner_id}:{session_id}:{run_id}:memory-extraction:v1"
        try:
            return self._jobs.find_one_and_update(
                {"owner_id": owner_id, "idempotency_key": key},
                {"$setOnInsert": {
                    "job_id": str(uuid4()),
                    "idempotency_key": key,
                    "run_id": run_id,
                    "session_id": session_id,
                    "owner_id": owner_id,
                    "run_status": run_status,
                    "status": "pending",
                    "attempts": 0,
                    "max_attempts": self.MAX_ATTEMPTS,
                    "next_attempt_at": now,
                    "created_at": now,
                    "updated_at": now,
                }},
                upsert=True,
                return_document=ReturnDocument.AFTER,
            )
        except DuplicateKeyError:
            return self._jobs.find_one({"owner_id": owner_id, "idempotency_key": key})

    def delete_for_session(self, session_id: str, owner_id: str) -> int:
        if not session_id or not owner_id:
            raise ValueError("session_id and owner_id are required")
        result = self._jobs.delete_many({"session_id": session_id, "owner_id": owner_id})
        return int(result.deleted_count)

    def claim_next(self) -> dict[str, Any] | None:
        now = datetime.now(timezone.utc)
        self._jobs.update_many(
            {"status": "processing", "lease_expires_at": {"$lte": now}, "attempts": {"$gte": self.MAX_ATTEMPTS}},
            {"$set": {"status": "failed", "updated_at": now}, "$unset": {"lease_expires_at": ""}},
        )
        return self._jobs.find_one_and_update(
            {"$or": [
                {"status": {"$in": ["pending", "retry"]}, "next_attempt_at": {"$lte": now}, "attempts": {"$lt": self.MAX_ATTEMPTS}},
                {"status": "processing", "lease_expires_at": {"$lte": now}, "attempts": {"$lt": self.MAX_ATTEMPTS}},
            ]},
            {"$set": {
                "status": "processing",
                "lease_expires_at": now + timedelta(seconds=self.LEASE_SECONDS),
                "updated_at": now,
            }, "$inc": {"attempts": 1}},
            sort=[("created_at", 1)],
            return_document=ReturnDocument.AFTER,
        )

    def complete(self, job_id: str) -> None:
        self._jobs.update_one(
            {"job_id": job_id, "status": "processing"},
            {"$set": {
                "status": "completed",
                "completed_at": datetime.now(timezone.utc),
                "updated_at": datetime.now(timezone.utc),
            }, "$unset": {"lease_expires_at": ""}},
        )

    def retry(self, job: dict[str, Any], error_type: str) -> None:
        attempts = int(job.get("attempts", 1))
        exhausted = attempts >= int(job.get("max_attempts", self.MAX_ATTEMPTS))
        now = datetime.now(timezone.utc)
        delay = min(300, 2 ** attempts * 5)
        self._jobs.update_one(
            {"job_id": job["job_id"], "status": "processing"},
            {"$set": {
                "status": "failed" if exhausted else "retry",
                "next_attempt_at": now + timedelta(seconds=delay),
                "last_error_type": error_type,
                "updated_at": now,
            }, "$unset": {"lease_expires_at": ""}},
        )
