from fastapi import FastAPI
from fastapi.testclient import TestClient

from application.conversation.session_service import ConversationSessionService
from domain.conversation.session import ConversationSession
from domain.conversation.session_ports import ConversationSessionRepository
from interfaces.http.routes import agent_routes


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


def build_client(monkeypatch, service, identity=None):
    monkeypatch.setattr(agent_routes, "_session_service", lambda: service)
    app = FastAPI()
    app.include_router(agent_routes.router)

    @app.middleware("http")
    async def inject_identity(request, call_next):
        if identity is not None:
            request.state.client_identity = identity
        return await call_next(request)

    return TestClient(app)


def test_session_lifecycle_create_list_get_and_archive(monkeypatch):
    service = ConversationSessionService(MemorySessionRepository())
    client = build_client(
        monkeypatch, service,
        {"client_id": "client-a", "token_id": "token-a", "role": "client"},
    )

    created = client.post("/v1/agents/sessions")
    assert created.status_code == 201
    session = created.json()
    session_id = session["session_id"]
    assert session["owner_id"] == "client-a"
    assert session["status"] == "active"
    assert client.get("/v1/agents/sessions").json()["items"][0]["session_id"] == session_id
    assert client.get(f"/v1/agents/sessions/{session_id}").status_code == 200
    archived = client.post(f"/v1/agents/sessions/{session_id}/archive")
    assert archived.json()["status"] == "archived"
    assert client.post(f"/v1/agents/sessions/{session_id}/archive").json()["status"] == "archived"


def test_session_access_does_not_disclose_other_owner(monkeypatch):
    service = ConversationSessionService(MemorySessionRepository())
    owner_client = build_client(
        monkeypatch, service,
        {"client_id": "client-a", "token_id": "token-a", "role": "client"},
    )
    session = owner_client.post("/v1/agents/sessions").json()
    other_client = build_client(
        monkeypatch, service,
        {"client_id": "client-b", "token_id": "token-b", "role": "client"},
    )

    response = other_client.get(f"/v1/agents/sessions/{session['session_id']}")

    assert response.status_code == 404
    assert response.json()["detail"] == "Session not found"


def test_session_api_requires_authenticated_owner(monkeypatch):
    service = ConversationSessionService(MemorySessionRepository())
    client = build_client(monkeypatch, service)

    assert client.post("/v1/agents/sessions").status_code == 401
    assert client.get("/v1/agents/sessions").status_code == 401


def test_session_list_validates_status_and_pagination(monkeypatch):
    service = ConversationSessionService(MemorySessionRepository())
    client = build_client(
        monkeypatch, service,
        {"client_id": "client-a", "token_id": "token-a", "role": "client"},
    )

    assert client.get("/v1/agents/sessions?limit=101").status_code == 400
    assert client.get("/v1/agents/sessions?status=unknown").status_code == 400
