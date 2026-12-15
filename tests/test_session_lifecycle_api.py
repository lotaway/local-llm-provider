from fastapi import FastAPI
from fastapi.testclient import TestClient

from application.conversation.session_service import ConversationSessionService
from domain.conversation.session import SessionStatus
from domain.conversation.session_ports import ConversationSessionRepository
from interfaces.http.routes import agent_routes
from tests_session_support import MemorySessionRepository


def build_client(monkeypatch, identity=None):
    service = ConversationSessionService(MemorySessionRepository())
    monkeypatch.setattr(agent_routes, "_session_service", lambda: service)
    app = FastAPI()
    app.include_router(agent_routes.router)

    @app.middleware("http")
    async def inject_identity(request, call_next):
        if identity is not None:
            request.state.client_identity = identity
        return await call_next(request)

    return TestClient(app), service


def test_session_lifecycle_create_list_get_and_archive(monkeypatch):
    client, _ = build_client(
        monkeypatch,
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
    client, _ = build_client(
        monkeypatch,
        {"client_id": "client-a", "token_id": "token-a", "role": "client"},
    )
    session = client.post("/v1/agents/sessions").json()

    other_app, _ = build_client(
        monkeypatch,
        {"client_id": "client-b", "token_id": "token-b", "role": "client"},
    )
    response = other_app.get(f"/v1/agents/sessions/{session['session_id']}")

    assert response.status_code == 404
    assert response.json()["detail"] == "Session not found"


def test_session_api_requires_authenticated_owner(monkeypatch):
    client, _ = build_client(monkeypatch)

    assert client.post("/v1/agents/sessions").status_code == 401
    assert client.get("/v1/agents/sessions").status_code == 401


def test_session_list_validates_status_and_pagination(monkeypatch):
    client, _ = build_client(
        monkeypatch,
        {"client_id": "client-a", "token_id": "token-a", "role": "client"},
    )

    assert client.get("/v1/agents/sessions?limit=101").status_code == 400
    assert client.get("/v1/agents/sessions?status=unknown").status_code == 400
