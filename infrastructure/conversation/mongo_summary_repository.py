from datetime import datetime, timezone
from typing import Any

from pymongo import ReturnDocument
from pymongo.errors import DuplicateKeyError

from domain.conversation.summary import SessionSummary, SummaryAssertion
from domain.conversation.summary_errors import SessionSummaryConflict


class MongoSessionSummaryRepository:
    def __init__(self, database: Any):
        self._summaries = database["session_summaries"]
        self._states = database["session_summary_states"]
        self._counters = database["session_summary_counters"]
        self._create_indexes()

    def _create_indexes(self) -> None:
        self._summaries.create_index("summary_id", unique=True)
        self._summaries.create_index(
            [("session_id", 1), ("owner_id", 1), ("version", 1)], unique=True
        )
        self._summaries.create_index(
            [("session_id", 1), ("owner_id", 1), ("idempotency_key", 1)], unique=True
        )
        self._summaries.create_index(
            [("session_id", 1), ("owner_id", 1), ("coverage_end_sequence", -1)]
        )
        self._states.create_index([("session_id", 1), ("owner_id", 1)], unique=True)
        self._counters.create_index([("session_id", 1), ("owner_id", 1)], unique=True)

    def delete_for_session(self, session_id: str, owner_id: str) -> int:
        if not session_id or not owner_id:
            raise ValueError("session_id and owner_id are required")
        deleted = self._summaries.delete_many({"session_id": session_id, "owner_id": owner_id})
        self._states.delete_one({"session_id": session_id, "owner_id": owner_id})
        self._counters.delete_one({"session_id": session_id, "owner_id": owner_id})
        return int(deleted.deleted_count)

    def next_version(self, session_id: str, owner_id: str) -> int:
        record = self._counters.find_one_and_update(
            {"session_id": session_id, "owner_id": owner_id},
            {"$inc": {"version": 1}},
            upsert=True,
            return_document=ReturnDocument.AFTER,
        )
        return int(record["version"])

    def create_version(self, summary: SessionSummary) -> SessionSummary:
        try:
            self._summaries.insert_one(self._to_document(summary))
        except DuplicateKeyError:
            existing = self.get_by_idempotency(
                summary.session_id, summary.owner_id, summary.idempotency_key
            )
            if existing is not None and self._same_idempotent_payload(existing, summary):
                return existing
            if existing is not None:
                raise SessionSummaryConflict("Summary idempotency payload mismatch")
            raise
        return summary

    def get_by_idempotency(self, session_id: str, owner_id: str, key: str):
        record = self._summaries.find_one({
            "session_id": session_id, "owner_id": owner_id, "idempotency_key": key,
        })
        return self._from_document(record) if record else None

    def get_version(self, summary_id: str, owner_id: str):
        record = self._summaries.find_one({"summary_id": summary_id, "owner_id": owner_id})
        return self._from_document(record) if record else None

    def get_active(self, session_id: str, owner_id: str, at_or_before_sequence: int):
        state = self._states.find_one({"session_id": session_id, "owner_id": owner_id})
        summary = self.get_version(state["active_summary_id"], owner_id) if state else None
        return self._resolve_coverage(
            summary, session_id, owner_id, at_or_before_sequence
        )

    def _resolve_coverage(self, summary, session_id: str, owner_id: str, sequence: int):
        while summary is not None:
            if summary.session_id != session_id or summary.owner_id != owner_id:
                return None
            if summary.coverage_end_sequence <= sequence:
                return summary
            if summary.supersedes_id is None:
                return None
            summary = self.get_version(summary.supersedes_id, owner_id)
        return None

    def list_versions(self, session_id: str, owner_id: str, limit: int):
        self._validate_limit(limit)
        records = self._summaries.find(
            {"session_id": session_id, "owner_id": owner_id}
        ).sort("version", -1).limit(limit)
        return tuple(self._from_document(record) for record in records)

    def compare_and_set_active(
        self, session_id: str, owner_id: str,
        expected_summary_id: str | None, next_summary_id: str,
    ) -> bool:
        if not self._owned_summary_exists(session_id, owner_id, next_summary_id):
            return False
        return self._update_active_pointer(
            session_id, owner_id, expected_summary_id, next_summary_id
        )

    def _update_active_pointer(self, session_id, owner_id, expected_id, next_id) -> bool:
        query = self._active_pointer_query(session_id, owner_id, expected_id)
        try:
            result = self._states.update_one(
                query, self._active_pointer_update(session_id, owner_id, next_id),
                upsert=expected_id is None,
            )
        except DuplicateKeyError:
            return False
        return result.modified_count == 1 or result.upserted_id is not None

    @staticmethod
    def _active_pointer_query(session_id, owner_id, expected_id):
        query = {"session_id": session_id, "owner_id": owner_id}
        query["active_summary_id"] = {"$exists": False} if expected_id is None else expected_id
        return query

    @staticmethod
    def _active_pointer_update(session_id, owner_id, next_id):
        return {
            "$set": {
                "active_summary_id": next_id,
                "updated_at": datetime.now(timezone.utc),
            },
            "$setOnInsert": {"session_id": session_id, "owner_id": owner_id},
        }

    def _owned_summary_exists(self, session_id, owner_id, summary_id):
        return self._summaries.find_one({
            "summary_id": summary_id, "session_id": session_id, "owner_id": owner_id,
        }) is not None

    @staticmethod
    def _same_idempotent_payload(existing, requested):
        fields = (
            "coverage_start_sequence", "coverage_end_sequence",
            "source_message_ids", "model_id", "prompt_version", "supersedes_id",
        )
        return all(getattr(existing, field) == getattr(requested, field) for field in fields)

    @staticmethod
    def _to_document(summary: SessionSummary) -> dict[str, Any]:
        document = {
            name: getattr(summary, name)
            for name in (
                "summary_id", "session_id", "owner_id", "owner_type", "version",
                "schema_version", "coverage_start_sequence", "coverage_end_sequence",
                "source_message_ids", "summary_text", "model_id", "prompt_version",
                "idempotency_key", "generated_at", "supersedes_id",
            )
        }
        document["source_message_ids"] = list(summary.source_message_ids)
        for name in ("facts", "preferences", "open_tasks", "uncertainties"):
            document[name] = [
                {"content": item.content, "source_message_ids": list(item.source_message_ids),
                 "confidence": item.confidence}
                for item in getattr(summary, name)
            ]
        return document

    @staticmethod
    def _from_document(document: dict[str, Any]) -> SessionSummary:
        generated_at = document["generated_at"]
        if generated_at.tzinfo is None:
            generated_at = generated_at.replace(tzinfo=timezone.utc)
        return SessionSummary(
            **{
                key: document[key]
                for key in (
                    "summary_id", "session_id", "owner_id", "owner_type", "version",
                    "schema_version", "coverage_start_sequence", "coverage_end_sequence",
                    "source_message_ids", "summary_text", "model_id", "prompt_version",
                    "idempotency_key", "supersedes_id",
                )
            },
            generated_at=generated_at,
            facts=MongoSessionSummaryRepository._assertions(document, "facts"),
            preferences=MongoSessionSummaryRepository._assertions(document, "preferences"),
            open_tasks=MongoSessionSummaryRepository._assertions(document, "open_tasks"),
            uncertainties=MongoSessionSummaryRepository._assertions(document, "uncertainties"),
        )

    @staticmethod
    def _assertions(document: dict[str, Any], section: str):
        return tuple(SummaryAssertion(**item) for item in document.get(section, []))

    @staticmethod
    def _validate_limit(limit: int) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 100:
            raise ValueError("summary version limit must be between 1 and 100")
