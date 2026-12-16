from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from pymongo import ReturnDocument
from pymongo.collection import Collection
from pymongo.errors import DuplicateKeyError

from domain.conversation.errors import IdempotencyConflict
from domain.conversation.message import (
    ConversationMessage,
    ConversationMessageContentType,
    ConversationMessageDraft,
    ConversationMessageRole,
    ConversationMessageStatus,
    ConversationMessageVisibility,
)
from domain.conversation.ports import ConversationMessagePage, ConversationMessageRepository
from repositories.conversation_message_record import build_conversation_message_record


class MongoConversationMessageRepository(ConversationMessageRepository):
    def __init__(self, database: Any):
        self._messages: Collection = database["conversation_messages"]
        self._sequences: Collection = database["conversation_message_sequences"]
        self._create_indexes()

    def _create_indexes(self) -> None:
        self._messages.create_index([("session_id", 1), ("sequence", 1)], unique=True)
        self._messages.create_index([("session_id", 1), ("idempotency_key", 1)], unique=True)
        self._messages.create_index([("owner_id", 1), ("session_id", 1), ("sequence", -1)])
        self._messages.create_index([("session_id", 1), ("visibility", 1), ("status", 1)])

    def append(self, draft: ConversationMessageDraft) -> ConversationMessage:
        existing = self.get_by_idempotency_key(
            draft.session_id, draft.owner_id, draft.idempotency_key
        )
        if existing is not None:
            return self._return_existing(existing, draft)
        return self._insert_new_message(draft)

    def _insert_new_message(self, draft: ConversationMessageDraft) -> ConversationMessage:
        message = draft.to_message(
            self._next_sequence(draft.session_id), str(uuid4()), datetime.now(timezone.utc)
        )
        try:
            self._messages.insert_one(build_conversation_message_record(message))
            return message
        except DuplicateKeyError:
            return self._resolve_duplicate(draft)

    def _next_sequence(self, session_id: str) -> int:
        try:
            return self._increment_sequence(session_id, upsert=True)
        except DuplicateKeyError:
            return self._increment_sequence(session_id, upsert=False)

    def _increment_sequence(self, session_id: str, upsert: bool) -> int:
        counter = self._sequences.find_one_and_update(
            {"_id": session_id},
            {"$inc": {"sequence": 1}},
            upsert=upsert,
            return_document=ReturnDocument.AFTER,
        )
        return int(counter["sequence"])

    def _resolve_duplicate(self, draft: ConversationMessageDraft) -> ConversationMessage:
        existing = self.get_by_idempotency_key(
            draft.session_id, draft.owner_id, draft.idempotency_key
        )
        if existing is None:
            raise RuntimeError("message sequence uniqueness conflict")
        return self._return_existing(existing, draft)

    def _return_existing(
        self, existing: ConversationMessage, draft: ConversationMessageDraft
    ) -> ConversationMessage:
        if not self._matches_draft(existing, draft):
            raise IdempotencyConflict("idempotency_key was used with a different message")
        return existing

    @staticmethod
    def _matches_draft(message: ConversationMessage, draft: ConversationMessageDraft) -> bool:
        return (
            message.owner_id == draft.owner_id
            and message.role is draft.role
            and message.content == draft.content
            and message.content_type is draft.content_type
            and message.visibility is draft.visibility
            and dict(message.metadata) == dict(draft.metadata)
        )

    def list_message_ids_for_session(self, session_id: str, owner_id: str) -> list[str]:
        if not session_id or not owner_id:
            raise ValueError("session_id and owner_id are required")
        return [
            str(record["message_id"])
            for record in self._messages.find(
                {"session_id": session_id, "owner_id": owner_id},
                {"message_id": 1},
            )
            if record.get("message_id")
        ]

    def delete_for_session(self, session_id: str, owner_id: str) -> int:
        if not session_id or not owner_id:
            raise ValueError("session_id and owner_id are required")
        result = self._messages.delete_many({"session_id": session_id, "owner_id": owner_id})
        self._sequences.delete_one({"_id": session_id})
        return int(result.deleted_count)

    def latest_sequence(self, session_id: str, owner_id: str) -> int:
        query = self._build_query(session_id, owner_id, None, None, None)
        record = self._messages.find_one(
            query, projection={"sequence": 1}, sort=[("sequence", -1)]
        )
        return int(record["sequence"]) if record else 0

    def recent_messages(
        self, session_id: str, owner_id: str, limit: int, visibility: str | None = None
    ) -> tuple[ConversationMessage, ...]:
        query = self._build_query(session_id, owner_id, None, None, visibility)
        records = list(self._messages.find(query).sort("sequence", -1).limit(limit))
        return tuple(self._to_message(record) for record in reversed(records))

    def get_by_idempotency_key(
        self, session_id: str, owner_id: str, idempotency_key: str
    ) -> ConversationMessage | None:
        record = self._messages.find_one({
            "session_id": session_id,
            "owner_id": owner_id,
            "idempotency_key": idempotency_key,
        })
        return self._to_message(record) if record else None

    def list_messages(
        self,
        session_id: str,
        owner_id: str,
        after_sequence: int | None,
        before_sequence: int | None,
        limit: int,
        visibility: str | None = None,
        direction: str = "asc",
        run_id: str | None = None,
    ) -> ConversationMessagePage:
        query = self._build_query(
            session_id, owner_id, after_sequence, before_sequence, visibility, run_id
        )
        order = -1 if direction == "desc" else 1
        records = list(self._messages.find(query).sort("sequence", order).limit(limit + 1))
        return self._build_page(records, limit)

    @staticmethod
    def _build_query(
        session_id: str,
        owner_id: str,
        after_sequence: int | None,
        before_sequence: int | None,
        visibility: str | None,
        run_id: str | None = None,
    ) -> dict:
        query = {"session_id": session_id, "owner_id": owner_id, "status": "committed"}
        if after_sequence is not None:
            query["sequence"] = {"$gt": after_sequence}
        if before_sequence is not None:
            query.setdefault("sequence", {})["$lt"] = before_sequence
        if visibility is not None:
            query["visibility"] = visibility
        if run_id is not None:
            query["run_id"] = run_id
        return query

    def _build_page(self, records: list[dict], limit: int) -> ConversationMessagePage:
        has_more = len(records) > limit
        messages = tuple(self._to_message(record) for record in records[:limit])
        next_sequence = messages[-1].sequence if messages else None
        return ConversationMessagePage(messages, has_more, next_sequence)

    def _to_message(self, record: dict) -> ConversationMessage:
        created_at = record["created_at"]
        if created_at.tzinfo is None:
            created_at = created_at.replace(tzinfo=timezone.utc)
        return ConversationMessage(
            message_id=record["_id"],
            session_id=record["session_id"],
            owner_id=record["owner_id"],
            sequence=record["sequence"],
            role=ConversationMessageRole(record["role"]),
            content=record["content"],
            content_type=ConversationMessageContentType(record["content_type"]),
            visibility=ConversationMessageVisibility(record["visibility"]),
            status=ConversationMessageStatus(record["status"]),
            idempotency_key=record["idempotency_key"],
            created_at=created_at,
            run_id=record.get("run_id"),
            metadata=record.get("metadata") or {},
        )
