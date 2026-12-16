from datetime import datetime, timezone

import pytest

from application.conversation.session_service import ConversationSessionService
from bootstrap.container import Container
from domain.conversation.session import ConversationSession, SessionStatus
from domain.conversation.session_errors import SessionNotFound, SessionStateConflict
from domain.conversation.session_ports import ConversationSessionRepository


class MemorySessionRepository(ConversationSessionRepository):
    def __init__(self):
        self.sessions = {}

    def create(self, session):
        self.sessions[session.session_id] = session
        return session

    def get(self, session_id, owner_id):
        session = self.sessions.get(session_id)
        return session if session and session.owner_id == owner_id else None

    def list_for_owner(self, owner_id, limit, offset, status):
        sessions = [item for item in self.sessions.values() if item.owner_id == owner_id]
        if status is not None:
            sessions = [item for item in sessions if item.status is status]
        return tuple(sessions[offset:offset + limit])

    def update_status(self, session_id, owner_id, expected, status, updated_at):
        session = self.get(session_id, owner_id)
        if session is None or session.status is not expected:
            return None
        updated = ConversationSession(
            session_id=session.session_id, owner_id=session.owner_id,
            owner_type=session.owner_type, status=status,
            created_at=session.created_at, updated_at=updated_at,
        )
        self.sessions[session_id] = updated
        return updated


def build_service():
    repository = MemorySessionRepository()
    return ConversationSessionService(repository), repository



def test_create_with_stable_id_returns_existing_session():
    service, _ = build_service()

    first = service.create("client-a", "client", "stable-session")
    retry = service.create("client-a", "client", "stable-session")

    assert retry == first

def test_create_assigns_server_identity_and_active_status():
    service, _ = build_service()

    session = service.create("client-a", "client")

    assert session.session_id
    assert session.owner_id == "client-a"
    assert session.owner_type == "client"
    assert session.status is SessionStatus.ACTIVE


def test_get_and_list_are_scoped_to_owner():
    service, _ = build_service()
    owned = service.create("client-a", "client")
    service.create("client-b", "client")

    assert service.get(owned.session_id, "client-a") == owned
    assert service.list_for_owner("client-a") == (owned,)
    with pytest.raises(SessionNotFound):
        service.get(owned.session_id, "client-b")


def test_archive_is_idempotent_and_blocks_deleted_session():
    service, repository = build_service()
    session = service.create("client-a", "client")

    archived = service.archive(session.session_id, "client-a")

    assert archived.status is SessionStatus.ARCHIVED
    assert service.archive(session.session_id, "client-a") == archived
    repository.sessions[session.session_id] = ConversationSession(
        session_id=session.session_id, owner_id=session.owner_id,
        owner_type=session.owner_type, status=SessionStatus.DELETED,
        created_at=session.created_at, updated_at=session.updated_at,
    )
    with pytest.raises(SessionStateConflict):
        service.archive(session.session_id, "client-a")


def test_service_rejects_invalid_identity_and_pagination():
    service, _ = build_service()

    with pytest.raises(ValueError):
        service.create("", "client")
    with pytest.raises(ValueError):
        service.list_for_owner("client-a", limit=101)


def test_container_session_service_uses_repository_override():
    repository = MemorySessionRepository()
    container = Container()
    container.register_override(ConversationSessionRepository, repository)

    service = container.conversation_session_service()

    assert service.create("client-a", "client").owner_id == "client-a"


def test_service_rejects_excessive_session_pagination_offset(monkeypatch):
    service, _ = build_service()
    monkeypatch.setenv("MAX_SESSION_PAGE_OFFSET", "100")

    with pytest.raises(ValueError, match="pagination limit"):
        service.list_for_owner("client-a", limit=10, offset=101)
