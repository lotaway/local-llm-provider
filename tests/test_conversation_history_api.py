from datetime import datetime, timezone
from unittest.mock import Mock

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from application.conversation.service import ConversationMessageService
from application.conversation.session_service import ConversationSessionService
from domain.conversation.message import (
    ConversationMessage,
    ConversationMessageContentType,
    ConversationMessageRole,
    ConversationMessageStatus,
    ConversationMessageVisibility,
)
from domain.conversation.ports import ConversationMessagePage, ConversationMessageRepository
from domain.conversation.session import ConversationSession
from domain.conversation.session_ports import ConversationSessionRepository
from interfaces.http.routes import agent_routes, session_routes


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
        return tuple(
            item for item in self.sessions.values()
            if item.owner_id == owner_id and (status is None or item.status is status)
        )[offset:offset + limit]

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


class StubRunManager:
    def __init__(self, session_id):
        self.session_id = session_id

    def get_run(self, run_id, client_id):
        if run_id == "foreign-run":
            raise HTTPException(status_code=403, detail="Run does not belong to client")
        session_id = "another-session" if run_id == "cross-session-run" else self.session_id
        return {"run_id": run_id, "session_id": session_id}


def build_message(session_id, owner_id, visibility=ConversationMessageVisibility.USER):
    return ConversationMessage(
        message_id="message-1", session_id=session_id, owner_id=owner_id,
        sequence=1, role=ConversationMessageRole.ASSISTANT, content="hello",
        content_type=ConversationMessageContentType.TEXT,
        visibility=visibility,
        status=ConversationMessageStatus.COMMITTED, idempotency_key="key-1",
        created_at=datetime(2026, 12, 15, tzinfo=timezone.utc),
        run_id="run-1", metadata={"internal_note": "hidden"},
    )


def build_session_service(identity):
    service = ConversationSessionService(MemorySessionRepository())
    session = service.create(identity["client_id"], identity["role"])
    return service, session


def build_message_repository(session, owner_id, visibility):
    repository = Mock(spec=ConversationMessageRepository)
    repository.list_messages.return_value = ConversationMessagePage(
        (build_message(session.session_id, owner_id, visibility),), True, 1
    )
    return repository


def build_test_client(identity):
    app = FastAPI()
    app.include_router(agent_routes.router)

    @app.middleware("http")
    async def inject_identity(request, call_next):
        request.state.client_identity = identity
        return await call_next(request)

    return TestClient(app)


def build_client(monkeypatch, identity=None, visibility=ConversationMessageVisibility.USER):
    identity = identity or {"client_id": "client-a", "token_id": "token-a", "role": "client"}
    owner_id = identity["client_id"]
    session_service, session = build_session_service(identity)
    repository = build_message_repository(session, owner_id, visibility)
    message_service = ConversationMessageService(repository)
    monkeypatch.setattr(session_routes, "_session_service", lambda: session_service)
    monkeypatch.setattr(session_routes, "_message_service", lambda: message_service)
    monkeypatch.setattr(agent_routes, "manager", StubRunManager(session.session_id))
    return build_test_client(identity), session, repository


def test_history_defaults_to_ascending_user_visible_messages(monkeypatch):
    client, session, repository = build_client(monkeypatch)

    response = client.get(f"/v1/agents/sessions/{session.session_id}/messages")

    assert response.status_code == 200
    body = response.json()
    assert body["direction"] == "asc"
    assert body["next_cursor"] == 1
    assert body["has_more"] is True
    assert body["items"][0]["content"] == "hello"
    assert "owner_id" not in body["items"][0]
    assert "metadata" not in body["items"][0]
    assert "idempotency_key" not in body["items"][0]
    repository.list_messages.assert_called_once_with(
        session.session_id, "client-a", None, None, 50, "user", "asc", None
    )


def test_history_supports_descending_cursor_and_run_scope(monkeypatch):
    client, session, repository = build_client(monkeypatch)

    response = client.get(
        f"/v1/agents/sessions/{session.session_id}/messages",
        params={"cursor": 8, "direction": "desc", "limit": 2, "run_id": "run-1"},
    )

    assert response.status_code == 200
    repository.list_messages.assert_called_once_with(
        session.session_id, "client-a", None, 8, 2, "user", "desc", "run-1"
    )


def test_history_rejects_foreign_session_and_run(monkeypatch):
    client, session, repository = build_client(monkeypatch)

    foreign_session = client.get("/v1/agents/sessions/unknown/messages")
    foreign_run = client.get(
        f"/v1/agents/sessions/{session.session_id}/messages",
        params={"run_id": "foreign-run"},
    )
    cross_session_run = client.get(
        f"/v1/agents/sessions/{session.session_id}/messages",
        params={"run_id": "cross-session-run"},
    )

    assert foreign_session.status_code == 404
    assert foreign_run.status_code == 404
    assert cross_session_run.status_code == 404
    repository.list_messages.assert_not_called()



def test_debug_history_rejects_non_admin_users(monkeypatch):
    client, session, repository = build_client(monkeypatch)

    response = client.get(f"/v1/agents/sessions/{session.session_id}/messages/debug")

    assert response.status_code == 403
    repository.list_messages.assert_not_called()


def test_debug_history_allows_admin_internal_visibility(monkeypatch):
    identity = {"client_id": "admin", "token_id": "admin", "role": "admin"}
    client, session, repository = build_client(
        monkeypatch, identity, ConversationMessageVisibility.INTERNAL
    )

    response = client.get(
        f"/v1/agents/sessions/{session.session_id}/messages/debug",
        params={"visibility": "internal"},
    )

    assert response.status_code == 200
    repository.list_messages.assert_called_once_with(
        session.session_id, "admin", None, None, 50, "internal", "asc", None
    )


def test_history_validates_cursor_and_limit(monkeypatch):
    client, session, repository = build_client(monkeypatch)

    bad_cursor = client.get(
        f"/v1/agents/sessions/{session.session_id}/messages",
        params={"cursor": -1},
    )
    bad_limit = client.get(
        f"/v1/agents/sessions/{session.session_id}/messages",
        params={"limit": 101},
    )
    bad_direction = client.get(
        f"/v1/agents/sessions/{session.session_id}/messages",
        params={"direction": "sideways"},
    )

    assert bad_cursor.status_code == 400
    assert bad_limit.status_code == 400
    assert bad_direction.status_code == 422
    repository.list_messages.assert_not_called()
