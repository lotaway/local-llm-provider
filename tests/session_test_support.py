from datetime import datetime, timezone
from types import SimpleNamespace
from uuid import uuid4

from domain.conversation.errors import IdempotencyConflict
from domain.conversation.session import SessionStatus
from interfaces.http.routes import session_routes


class StubSessionService:
    def get(self, session_id, owner_id):
        return SimpleNamespace(status=SessionStatus.ACTIVE)

    def create(self, owner_id, owner_type, session_id=None):
        return SimpleNamespace(session_id=session_id or "generated-session")


class StubMessageService:
    def __init__(self):
        self.messages = {}

    def get_by_idempotency_key(self, session_id, owner_id, key):
        return self.messages.get((session_id, owner_id, key))

    def append(self, draft):
        key = (draft.session_id, draft.owner_id, draft.idempotency_key)
        existing = self.messages.get(key)
        if existing is not None:
            return self._replay(existing, draft)
        message = draft.to_message(1, str(uuid4()), datetime.now(timezone.utc))
        self.messages[key] = message
        return message

    @staticmethod
    def _replay(existing, draft):
        if existing.content != draft.content:
            raise IdempotencyConflict("idempotency payload mismatch")
        return existing


def stub_conversation_services(monkeypatch):
    message_service = StubMessageService()
    monkeypatch.setattr(session_routes, "_session_service", lambda: StubSessionService())
    monkeypatch.setattr(session_routes, "_message_service", lambda: message_service)
    return message_service
