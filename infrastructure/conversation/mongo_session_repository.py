from datetime import datetime, timezone
from typing import Any

from pymongo.collection import Collection
from pymongo.errors import DuplicateKeyError

from domain.conversation.session import ConversationSession, SessionStatus
from domain.conversation.session_ports import ConversationSessionRepository


class MongoConversationSessionRepository(ConversationSessionRepository):
    def __init__(self, database: Any):
        self._sessions: Collection = database["conversation_sessions"]
        self._create_indexes()

    def _create_indexes(self) -> None:
        self._sessions.create_index([("owner_id", 1), ("updated_at", -1), ("_id", -1)])
        self._sessions.create_index([("owner_id", 1), ("status", 1)])

    def create(self, session: ConversationSession) -> ConversationSession:
        try:
            self._sessions.insert_one(self._to_record(session))
        except DuplicateKeyError:
            existing = self.get(session.session_id, session.owner_id)
            if existing is None:
                raise
            return existing
        return session

    def get(self, session_id: str, owner_id: str) -> ConversationSession | None:
        record = self._sessions.find_one({"_id": session_id, "owner_id": owner_id})
        return self._to_session(record) if record else None

    def list_for_owner(
        self, owner_id: str, limit: int, offset: int, status: SessionStatus | None = None
    ) -> tuple[ConversationSession, ...]:
        query = self._owner_query(owner_id, status)
        records = self._sessions.find(query).sort(
            [("updated_at", -1), ("_id", -1)]
        ).skip(offset).limit(limit)
        return tuple(self._to_session(record) for record in records)

    @staticmethod
    def _owner_query(owner_id: str, status: SessionStatus | None) -> dict:
        query = {"owner_id": owner_id}
        if status is not None:
            query["status"] = status.value
        else:
            query["status"] = {"$ne": SessionStatus.DELETED.value}
        return query

    def set_legal_hold(self, session_id: str, enabled: bool):
        now = datetime.now(timezone.utc)
        self._sessions.update_one(
            {"_id": session_id},
            {"$set": {"legal_hold": bool(enabled), "updated_at": now}},
        )
        record = self._sessions.find_one({"_id": session_id})
        return self._to_session(record) if record else None

    def update_status(
        self, session_id: str, owner_id: str, expected: SessionStatus,
        status: SessionStatus, updated_at: datetime
    ) -> ConversationSession | None:
        result = self._sessions.update_one(
            {"_id": session_id, "owner_id": owner_id, "status": expected.value},
            {"$set": {"status": status.value, "updated_at": updated_at}},
        )
        if result.modified_count != 1:
            return None
        return self.get(session_id, owner_id)

    @staticmethod
    def _to_record(session: ConversationSession) -> dict:
        return {
            "_id": session.session_id,
            "owner_id": session.owner_id,
            "owner_type": session.owner_type,
            "status": session.status.value,
            "created_at": session.created_at,
            "updated_at": session.updated_at,
            "legal_hold": session.legal_hold,
        }

    @staticmethod
    def _to_session(record: dict) -> ConversationSession:
        created_at = MongoConversationSessionRepository._utc(record["created_at"])
        updated_at = MongoConversationSessionRepository._utc(record["updated_at"])
        return ConversationSession(
            session_id=record["_id"], owner_id=record["owner_id"],
            owner_type=record["owner_type"], status=SessionStatus(record["status"]),
            created_at=created_at, updated_at=updated_at,
            legal_hold=bool(record.get("legal_hold", False)),
        )

    @staticmethod
    def _utc(value: datetime) -> datetime:
        return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value
