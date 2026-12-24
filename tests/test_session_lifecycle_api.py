from datetime import datetime, timezone
import asyncio
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from application.conversation.session_service import ConversationSessionService
from domain.conversation.errors import IdempotencyConflict
from domain.conversation.session import ConversationSession, SessionStatus
from domain.conversation.session_ports import ConversationSessionRepository
from domain.conversation.message import ConversationMessageContentType
from interfaces.http.routes import agent_routes, session_routes
from interfaces.http.routes.run_conversation import _input_fingerprint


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
            legal_hold=session.legal_hold,
        )
        self.sessions[session_id] = updated
        return updated

    def set_legal_hold(self, session_id, enabled):
        session = self.sessions.get(session_id)
        if session is None:
            return None
        updated = ConversationSession(
            session_id=session.session_id,
            owner_id=session.owner_id,
            owner_type=session.owner_type,
            status=session.status,
            created_at=session.created_at,
            updated_at=datetime.now(timezone.utc),
            legal_hold=enabled,
        )
        self.sessions[session_id] = updated
        return updated


class MemoryMessageService:
    def __init__(self):
        self.messages = {}
        self.append_count = 0

    def get_by_idempotency_key(self, session_id, owner_id, key):
        return self.messages.get((session_id, owner_id, key))

    def append(self, draft):
        self.append_count += 1
        key = (draft.session_id, draft.owner_id, draft.idempotency_key)
        existing = self.messages.get(key)
        if existing is not None:
            if existing.content != draft.content:
                raise IdempotencyConflict("idempotency payload mismatch")
            return existing
        message = draft.to_message(1, str(uuid4()), datetime.now(timezone.utc))
        self.messages[key] = message
        return message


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
    def __init__(self):
        self.runs = {}
        self.recovered = {}
        self.failure_status = None
        self.start_calls = 0

    async def start_run(self, req, client_id, client_identity, before_start=None):
        self.start_calls += 1
        if self.failure_status is not None:
            raise HTTPException(status_code=self.failure_status, detail="Run rejected")
        run_id = f"run-{len(self.runs) + 1}"
        if before_start is not None:
            before_start(run_id, req.session_id)
        run = {"run_id": run_id, "session_id": req.session_id}
        self.runs[run_id] = run
        return run

    def get_run(self, run_id, client_id):
        return self.runs[run_id]

    def get_run_by_idempotency_key(self, session_id, client_id, key, fingerprint):
        recovered = self.recovered.get((session_id, client_id, key))
        if recovered is None:
            return None
        expected, run = recovered
        if expected != fingerprint:
            raise HTTPException(status_code=409, detail="Idempotency payload mismatch")
        return run


def build_run_client(monkeypatch, service):
    identity = {"client_id": "admin", "token_id": "admin", "role": "admin"}
    client = build_client(monkeypatch, service, identity)
    message_service = MemoryMessageService()
    manager = StubRunManager()
    monkeypatch.setattr(session_routes, "_message_service", lambda: message_service)
    monkeypatch.setattr(agent_routes, "manager", manager)
    return client, manager, message_service


def test_run_creation_creates_session_when_session_id_is_omitted(monkeypatch):
    service = ConversationSessionService(MemorySessionRepository())
    client, manager, messages = build_run_client(monkeypatch, service)
    body = {"query": "hello", "idempotency_key": "request-1"}

    first = client.post("/v1/agents/runs", json=body)
    retry = client.post("/v1/agents/runs", json=body)

    assert first.status_code == 200
    assert retry.status_code == 200
    assert retry.json()["run_id"] == first.json()["run_id"]
    assert retry.json()["session_id"] == first.json()["session_id"]
    session = service.get(first.json()["session_id"], "admin")
    assert session.status.value == "active"
    assert messages.append_count == 2
    assert len(messages.messages) == 1
    assert next(iter(messages.messages.values())).run_id == first.json()["run_id"]
    assert len(manager.runs) == 1



def test_run_rejection_does_not_append_a_user_message(monkeypatch):
    service = ConversationSessionService(MemorySessionRepository())
    client, manager, messages = build_run_client(monkeypatch, service)
    manager.failure_status = 409

    response = client.post(
        "/v1/agents/runs",
        json={"query": "hello", "idempotency_key": "rejected-run"},
    )

    assert response.status_code == 409
    assert messages.messages == {}


def post_structured_run(client):
    return client.post(
        "/v1/agents/runs",
        json={
            "messages": [
                {"role": "user", "content": "old"},
                {"role": "assistant", "content": "answer"},
                {"role": "user", "content": {"text": "new"}},
            ],
            "idempotency_key": "structured-input",
        },
    )


def test_run_input_uses_last_user_message_and_preserves_structured_content(monkeypatch):
    service = ConversationSessionService(MemorySessionRepository())
    client, _, messages = build_run_client(monkeypatch, service)

    response = post_structured_run(client)

    assert response.status_code == 200
    message = next(iter(messages.messages.values()))
    assert message.content == '{"text":"new"}'
    assert message.content_type.value == "json"


def test_run_input_validation_does_not_create_session_or_message(monkeypatch):
    repository = MemorySessionRepository()
    service = ConversationSessionService(repository)
    client, _, messages = build_run_client(monkeypatch, service)

    response = client.post(
        "/v1/agents/runs",
        json={"query": " ", "idempotency_key": "empty-input"},
    )

    assert response.status_code == 400
    assert repository.sessions == {}
    assert messages.messages == {}


def test_run_rejects_conflicting_header_and_body_idempotency_keys(monkeypatch):
    service = ConversationSessionService(MemorySessionRepository())
    client, _, messages = build_run_client(monkeypatch, service)

    response = client.post(
        "/v1/agents/runs",
        json={"query": "hello", "idempotency_key": "body-key"},
        headers={"Idempotency-Key": "header-key"},
    )

    assert response.status_code == 400
    assert messages.messages == {}



def test_run_retry_recovers_persisted_run_when_message_append_was_interrupted(monkeypatch):
    service = ConversationSessionService(MemorySessionRepository())
    client, manager, messages = build_run_client(monkeypatch, service)
    identity = {"client_id": "admin", "token_id": "admin", "role": "admin"}
    key = "interrupted-acceptance"
    session_id = session_routes.bind_run_session(None, identity, key)
    fingerprint = _input_fingerprint(agent_routes.RunRequest(query="hello"), "hello", ConversationMessageContentType.TEXT)
    manager.recovered[(session_id, "admin", key)] = (
        fingerprint, {"run_id": "run-recovered", "session_id": session_id, "status": "failed"}
    )

    response = client.post(
        "/v1/agents/runs", json={"query": "hello", "idempotency_key": key}
    )

    assert response.status_code == 200
    assert response.json()["run_id"] == "run-recovered"
    assert next(iter(messages.messages.values())).run_id == "run-recovered"
    assert manager.start_calls == 0


def test_run_recovery_rejects_different_input_for_same_key(monkeypatch):
    service = ConversationSessionService(MemorySessionRepository())
    client, manager, messages = build_run_client(monkeypatch, service)
    identity = {"client_id": "admin", "token_id": "admin", "role": "admin"}
    key = "interrupted-conflict"
    session_id = session_routes.bind_run_session(None, identity, key)
    fingerprint = _input_fingerprint(agent_routes.RunRequest(query="original"), "original", ConversationMessageContentType.TEXT)
    manager.recovered[(session_id, "admin", key)] = (
        fingerprint, {"run_id": "run-recovered", "session_id": session_id, "status": "failed"}
    )

    response = client.post(
        "/v1/agents/runs", json={"query": "different", "idempotency_key": key}
    )

    assert response.status_code == 409
    assert messages.messages == {}
    assert manager.start_calls == 0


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
    client, _, messages = build_run_client(monkeypatch, service)

    assert client.post("/v1/agents/runs", json={"query": "x", "session_id": "foreign", "idempotency_key": "foreign"}).status_code == 404
    assert client.post("/v1/agents/runs", json={"query": "x", "session_id": archived.session_id, "idempotency_key": "archived"}).status_code == 409
    assert client.post("/v1/agents/runs", json={"query": "x", "session_id": deleted.session_id, "idempotency_key": "deleted"}).status_code == 410
    assert client.post("/v1/agents/runs", json={"query": "x", "session_id": owned.session_id, "idempotency_key": "owned"}).status_code == 200
    assert len(messages.messages) == 1


def test_run_creation_requires_idempotency_key_and_rejects_payload_reuse(monkeypatch):
    service = ConversationSessionService(MemorySessionRepository())
    client, manager, messages = build_run_client(monkeypatch, service)

    missing = client.post("/v1/agents/runs", json={"query": "hello"})
    first = client.post(
        "/v1/agents/runs",
        json={"query": "hello", "idempotency_key": "request-2"},
    )
    conflict = client.post(
        "/v1/agents/runs",
        json={"query": "different", "idempotency_key": "request-2"},
    )

    assert missing.status_code == 400
    assert first.status_code == 200
    assert conflict.status_code == 409
    assert len(messages.messages) == 1
    assert len(manager.runs) == 1


def test_conversation_history_is_owner_scoped_at_the_api_boundary(monkeypatch):
    service = ConversationSessionService(MemorySessionRepository())
    owner_client = build_client(
        monkeypatch,
        service,
        {"client_id": "client-a", "token_id": "token-a", "role": "client"},
    )
    session = owner_client.post("/v1/agents/sessions").json()
    message_service = MockMessagePageService()
    monkeypatch.setattr(session_routes, "_message_service", lambda: message_service)
    other_client = build_client(
        monkeypatch,
        service,
        {"client_id": "client-b", "token_id": "token-b", "role": "client"},
    )

    response = other_client.get(f"/v1/agents/sessions/{session['session_id']}/messages")

    assert response.status_code == 404
    assert message_service.calls == []


class MockMessagePageService:
    def __init__(self):
        self.calls = []

    def list_messages(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return type("Page", (), {"messages": (), "has_more": False, "next_sequence": None})()


def test_admin_conversation_debug_access_is_audited_and_owner_scoped(monkeypatch):
    service = ConversationSessionService(MemorySessionRepository())
    owner_client = build_client(
        monkeypatch,
        service,
        {"client_id": "admin", "token_id": "admin-token", "role": "admin"},
    )
    session = owner_client.post("/v1/agents/sessions").json()
    message_service = MockMessagePageService()
    monkeypatch.setattr(session_routes, "_message_service", lambda: message_service)
    events = []
    from infrastructure.external_auth import audit
    monkeypatch.setattr(audit, "emit", lambda event, **fields: events.append((event, fields)))

    response = owner_client.get(
        f"/v1/agents/sessions/{session['session_id']}/messages/debug?visibility=audit"
    )

    assert response.status_code == 200
    assert events == [(
        "conversation_debug_access",
        {
            "admin_client_id": "admin",
            "admin_token_id": "admin-token",
            "session_id": session["session_id"],
            "run_id": None,
            "visibility": "audit",
        },
    )]


def test_admin_conversation_debug_fails_closed_when_audit_storage_is_unavailable(monkeypatch):
    service = ConversationSessionService(MemorySessionRepository())
    client = build_client(
        monkeypatch,
        service,
        {"client_id": "admin", "token_id": "admin-token", "role": "admin"},
    )
    session = client.post("/v1/agents/sessions").json()
    from infrastructure.external_auth import audit
    monkeypatch.setattr(
        audit,
        "emit",
        lambda *args, **kwargs: (_ for _ in ()).throw(OSError("audit unavailable")),
    )

    response = client.get(f"/v1/agents/sessions/{session['session_id']}/messages/debug")

    assert response.status_code == 503


def test_session_delete_is_owner_scoped_idempotent_and_respects_legal_hold():
    from datetime import datetime, timezone
    import pytest

    from domain.conversation.session import ConversationSession, SessionStatus
    from domain.conversation.session_errors import SessionNotFound, SessionStateConflict

    repository = MemorySessionRepository()
    service = ConversationSessionService(repository)
    session = service.create("owner-a", "client")

    deleted = service.delete(session.session_id, "owner-a")

    assert deleted.status is SessionStatus.DELETED
    assert service.delete(session.session_id, "owner-a").status is SessionStatus.DELETED
    with pytest.raises(SessionNotFound):
        service.get(session.session_id, "owner-b")

    held = ConversationSession(
        session_id="held-session",
        owner_id="owner-a",
        owner_type="client",
        status=SessionStatus.ACTIVE,
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
        legal_hold=True,
    )
    repository.create(held)

    with pytest.raises(SessionStateConflict, match="legal hold"):
        service.delete("held-session", "owner-a")


def test_session_delete_endpoint_is_owner_scoped_and_audited(monkeypatch):
    from interfaces.http.routes import agent_routes
    from infrastructure.external_auth import audit

    service = ConversationSessionService(MemorySessionRepository())
    owner_client = build_client(
        monkeypatch,
        service,
        {"client_id": "owner-a", "token_id": "token-a", "role": "client"},
    )
    session = owner_client.post("/v1/agents/sessions").json()
    events = []
    monkeypatch.setattr(audit, "emit", lambda event, **fields: events.append((event, fields)))

    class Manager:
        async def delete_session(self, session_id, owner_id):
            return {"session_id": session_id, "status": "completed", "job_id": "job-1"}

        def get_session_deletion_status(self, session_id, owner_id):
            return {"session_id": session_id, "status": "completed", "job_id": "job-1"}

    monkeypatch.setattr(agent_routes, "get_manager", lambda: Manager())

    response = owner_client.delete(f"/v1/agents/sessions/{session['session_id']}")
    status = owner_client.get(f"/v1/agents/sessions/{session['session_id']}/deletion")

    assert response.status_code == 200
    assert status.status_code == 200
    assert events == [(
        "conversation_session_deletion_requested",
        {"owner_id": "owner-a", "session_id": session["session_id"]},
    )]


def test_session_delete_endpoint_hides_foreign_session(monkeypatch):
    from interfaces.http.routes import agent_routes

    service = ConversationSessionService(MemorySessionRepository())
    owner_client = build_client(
        monkeypatch,
        service,
        {"client_id": "owner-a", "token_id": "token-a", "role": "client"},
    )
    session = owner_client.post("/v1/agents/sessions").json()
    other_client = build_client(
        monkeypatch,
        service,
        {"client_id": "owner-b", "token_id": "token-b", "role": "client"},
    )

    class Manager:
        async def delete_session(self, session_id, owner_id):
            return service.delete(session_id, owner_id)

    monkeypatch.setattr(agent_routes, "get_manager", lambda: Manager())

    response = other_client.delete(f"/v1/agents/sessions/{session['session_id']}")

    assert response.status_code == 404


def test_admin_legal_hold_is_audited_and_blocks_session_deletion(monkeypatch):
    from interfaces.http.routes import agent_routes
    from infrastructure.external_auth import audit

    service = ConversationSessionService(MemorySessionRepository())
    admin_client = build_client(
        monkeypatch,
        service,
        {"client_id": "root-operator", "token_id": "admin-token", "role": "admin"},
    )
    session = admin_client.post("/v1/agents/sessions").json()
    events = []
    monkeypatch.setattr(audit, "emit", lambda event, **fields: events.append((event, fields)))

    held = admin_client.put(
        f"/v1/agents/sessions/{session['session_id']}/legal-hold",
        json={"enabled": True},
    )

    class Manager:
        async def delete_session(self, session_id, owner_id):
            return await asyncio.to_thread(service.delete, session_id, owner_id)

    monkeypatch.setattr(agent_routes, "get_manager", lambda: Manager())
    deletion = admin_client.delete(f"/v1/agents/sessions/{session['session_id']}")

    assert held.status_code == 200
    assert held.json()["legal_hold"] is True
    assert deletion.status_code == 409
    assert events[0][0] == "conversation_session_legal_hold_changed"


def test_session_delete_endpoint_allows_takeover_when_runtime_owner_is_offline(monkeypatch):
    from interfaces.http.routes import agent_routes
    from infrastructure.external_auth import audit

    service = ConversationSessionService(MemorySessionRepository())
    client = build_client(
        monkeypatch,
        service,
        {"client_id": "owner-a", "token_id": "token-a", "role": "client"},
    )
    session = client.post("/v1/agents/sessions").json()
    events = []
    monkeypatch.setattr(audit, "emit", lambda event, **fields: events.append((event, fields)))

    class Manager:
        def get_session_runtime_owner_worker(
            self,
            session_id,
            client_id,
            client_identity,
            allow_offline=False,
        ):
            assert session_id == session["session_id"]
            assert client_id == "owner-a"
            assert allow_offline is True
            return None

        async def delete_session(self, session_id, owner_id):
            return {"session_id": session_id, "status": "completed", "job_id": "takeover-job"}

    monkeypatch.setattr(agent_routes, "get_manager", lambda: Manager())

    response = client.delete(f"/v1/agents/sessions/{session['session_id']}")

    assert response.status_code == 200
    assert response.json()["job_id"] == "takeover-job"
    assert events == [(
        "conversation_session_deletion_requested",
        {"owner_id": "owner-a", "session_id": session["session_id"]},
    )]
