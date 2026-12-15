from fastapi import FastAPI
from fastapi.testclient import TestClient

from application.conversation.session_service import ConversationSessionService
from domain.conversation.session import ConversationSession, SessionStatus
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
    monkeypatch.setattr(session_routes, "_session_service", lambda: service)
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



class StubRunManager:
    async def start_run(self, req, client_id, client_identity):
        return {"session_id": req.session_id}


def build_run_client(monkeypatch, service):
    client = build_client(
        monkeypatch, service,
        {"client_id": "admin", "token_id": "admin", "role": "admin"},
    )
    monkeypatch.setattr(agent_routes, "manager", StubRunManager())
    return client


def test_run_creation_creates_session_when_session_id_is_omitted(monkeypatch):
    service = ConversationSessionService(MemorySessionRepository())
    client = build_run_client(monkeypatch, service)

    response = client.post("/v1/agents/runs", json={"query": "hello"})

    assert response.status_code == 200
    session = service.get(response.json()["session_id"], "admin")
    assert session.status.value == "active"


def test_run_creation_rejects_foreign_archived_and_deleted_sessions(monkeypatch):
    repository = MemorySessionRepository()
    service = ConversationSessionService(repository)
    owned = service.create("admin", "admin")
    archived = service.create("admin", "admin")
    service.archive(archived.session_id, "admin")
    deleted = service.create("admin", "admin")
    repository.sessions[deleted.session_id] = ConversationSession(
        session_id=deleted.session_id, owner_id=deleted.owner_id,
        owner_type=deleted.owner_type, status=SessionStatus.DELETED,
        created_at=deleted.created_at, updated_at=deleted.updated_at,
    )
    client = build_run_client(monkeypatch, service)

    assert client.post("/v1/agents/runs", json={"query": "x", "session_id": "foreign"}).status_code == 404
    assert client.post("/v1/agents/runs", json={"query": "x", "session_id": archived.session_id}).status_code == 409
    assert client.post("/v1/agents/runs", json={"query": "x", "session_id": deleted.session_id}).status_code == 410
    assert client.post("/v1/agents/runs", json={"query": "x", "session_id": owned.session_id}).status_code == 200

def test_session_list_validates_status_and_pagination(monkeypatch):
    service = ConversationSessionService(MemorySessionRepository())
    client = build_client(
        monkeypatch, service,
        {"client_id": "client-a", "token_id": "token-a", "role": "client"},
    )

    assert client.get("/v1/agents/sessions?limit=101").status_code == 400
    assert client.get("/v1/agents/sessions?status=unknown").status_code == 400
