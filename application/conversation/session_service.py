import os
from datetime import datetime, timezone
from uuid import uuid4

from domain.conversation.session import ConversationSession, SessionStatus
from domain.conversation.session_errors import SessionNotFound, SessionStateConflict
from domain.conversation.session_ports import ConversationSessionRepository


class ConversationSessionService:
    def __init__(self, repository: ConversationSessionRepository):
        self._repository = repository

    def create(
        self, owner_id: str, owner_type: str, session_id: str | None = None
    ) -> ConversationSession:
        self._validate_identity(owner_id, owner_type)
        if session_id is not None:
            self._validate_session_id(session_id)
            existing = self._repository.get(session_id, owner_id)
            if existing is not None:
                return existing
        now = datetime.now(timezone.utc)
        session = ConversationSession(
            session_id=session_id or str(uuid4()), owner_id=owner_id,
            owner_type=owner_type, status=SessionStatus.ACTIVE,
            created_at=now, updated_at=now,
        )
        return self._repository.create(session)

    def get(self, session_id: str, owner_id: str) -> ConversationSession:
        self._validate_identity(owner_id, "owner")
        self._validate_session_id(session_id)
        session = self._repository.get(session_id, owner_id)
        if session is None:
            raise SessionNotFound("Session not found")
        return session

    def list_for_owner(
        self, owner_id: str, limit: int = 50, offset: int = 0,
        status: SessionStatus | None = None,
    ):
        self._validate_identity(owner_id, "owner")
        self._validate_pagination(limit, offset)
        return self._repository.list_for_owner(owner_id, limit, offset, status)

    def archive(self, session_id: str, owner_id: str) -> ConversationSession:
        session = self.get(session_id, owner_id)
        if session.status is SessionStatus.DELETED:
            raise SessionStateConflict("Deleted Session cannot be archived")
        if session.status is SessionStatus.ARCHIVED:
            return session
        updated = self._repository.update_status(
            session_id, owner_id, SessionStatus.ACTIVE,
            SessionStatus.ARCHIVED, datetime.now(timezone.utc),
        )
        if updated is None:
            return self._resolve_archive_race(session_id, owner_id)
        return updated

    def set_legal_hold(
        self, session_id: str, enabled: bool, actor_role: str
    ) -> ConversationSession:
        if actor_role != "admin":
            raise PermissionError("Admin role is required to change legal hold")
        self._validate_session_id(session_id)
        setter = getattr(self._repository, "set_legal_hold", None)
        if not callable(setter):
            raise RuntimeError("Session repository does not support legal hold")
        session = setter(session_id, bool(enabled))
        if session is None:
            raise SessionNotFound("Session not found")
        return session

    def delete(self, session_id: str, owner_id: str) -> ConversationSession:
        session = self.get(session_id, owner_id)
        if session.status is SessionStatus.DELETED:
            return session
        if session.legal_hold:
            raise SessionStateConflict("Session is under legal hold")
        updated = self._repository.update_status(
            session_id, owner_id, session.status,
            SessionStatus.DELETED, datetime.now(timezone.utc),
        )
        if updated is not None:
            return updated
        current = self.get(session_id, owner_id)
        if current.status is SessionStatus.DELETED:
            return current
        raise SessionStateConflict("Session state changed during deletion")

    def _resolve_archive_race(self, session_id: str, owner_id: str) -> ConversationSession:
        current = self.get(session_id, owner_id)
        if current.status is SessionStatus.ARCHIVED:
            return current
        raise SessionStateConflict("Session state changed during archive")

    @staticmethod
    def _validate_identity(owner_id: str, owner_type: str) -> None:
        if any(not isinstance(value, str) or not value.strip() for value in (owner_id, owner_type)):
            raise ValueError("owner identity is required")

    @staticmethod
    def _validate_session_id(session_id: str) -> None:
        if not isinstance(session_id, str) or not session_id.strip() or session_id != session_id.strip():
            raise ValueError("session_id must be a trimmed non-empty string")

    @staticmethod
    def _validate_pagination(limit: int, offset: int) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 100:
            raise ValueError("limit must be between 1 and 100")
        try:
            maximum_offset = int(os.getenv("MAX_SESSION_PAGE_OFFSET", "100000"))
        except (TypeError, ValueError):
            maximum_offset = 100000
        maximum_offset = min(max(maximum_offset, 0), 10000000)
        if isinstance(offset, bool) or not isinstance(offset, int) or not 0 <= offset <= maximum_offset:
            raise ValueError("offset exceeds the configured pagination limit")
