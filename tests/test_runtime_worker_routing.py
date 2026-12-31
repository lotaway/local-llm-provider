import asyncio
import time
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from starlette.requests import Request

from interfaces.http.routes import agent_routes


class FakeRunStore:
    def __init__(self, snapshot):
        self.snapshot = snapshot

    def get(self, run_id):
        return 1, self.snapshot


class FakeWorkerRegistry:
    def __init__(self, worker):
        self.worker = worker
        self.lookups = []

    def get(self, worker_id):
        self.lookups.append(worker_id)
        return self.worker


def manager_for_snapshot(snapshot, worker=None, current_worker_id="worker-b"):
    manager = object.__new__(agent_routes.AgentRunManager)
    manager.run_store_backend = "redis"
    manager.shared_run_store = FakeRunStore(snapshot)
    manager.runtime_worker_id = current_worker_id
    manager.runtime_worker_registry = FakeWorkerRegistry(worker) if worker is not None else None
    return manager


def active_snapshot(owner_id="worker-a", client_id="client-a"):
    return {
        "runtime_owner_worker_id": owner_id,
        "client_id": client_id,
        "stored_response": {"status": "waiting_human"},
        "runtime_state": {"status": "waiting_human"},
    }


def make_request(path="/v1/agents/runs/run-1", headers=None, body=b"{}"):
    request_headers = [
        (b"authorization", b"Bearer client-token"),
        (b"content-type", b"application/json"),
        (b"host", b"public-host"),
        (b"connection", b"keep-alive"),
        (b"content-length", str(len(body)).encode()),
    ]
    request_headers.extend((key.lower().encode(), value.encode()) for key, value in (headers or {}).items())

    async def receive():
        return {"type": "http.request", "body": body, "more_body": False}

    return Request(
        {
            "type": "http",
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": path,
            "raw_path": path.encode(),
            "query_string": b"after_event_id=cursor",
            "headers": request_headers,
            "client": ("127.0.0.1", 12345),
            "server": ("public-host", 80),
            "app": SimpleNamespace(state=SimpleNamespace()),
        },
        receive,
    )


def test_runtime_owner_lookup_resolves_remote_live_worker():
    worker = {
        "worker_id": "worker-a",
        "base_url": "http://worker-a:8000",
        "status": "online",
        "expires_at": time.time() + 30,
    }
    manager = manager_for_snapshot(active_snapshot(), worker)

    resolved = manager.get_runtime_owner_worker("run-1", "client-a", {"role": "client"})

    assert resolved == worker
    assert manager.runtime_worker_registry.lookups == ["worker-a"]


def test_runtime_owner_lookup_stays_local_for_terminal_or_local_runs():
    terminal = active_snapshot(owner_id="worker-a")
    terminal["stored_response"]["status"] = "completed"
    manager = manager_for_snapshot(terminal, current_worker_id="worker-b")

    assert manager.get_runtime_owner_worker("run-1", "client-a", {"role": "client"}) is None

    local = manager_for_snapshot(active_snapshot(owner_id="worker-b"), current_worker_id="worker-b")
    assert local.get_runtime_owner_worker("run-1", "client-a", {"role": "client"}) is None


def test_runtime_owner_lookup_fails_closed_for_missing_or_expired_worker():
    manager = manager_for_snapshot(active_snapshot(), None)

    with pytest.raises(HTTPException) as missing:
        manager.get_runtime_owner_worker("run-1", "client-a", {"role": "client"})

    assert missing.value.status_code == 503

    expired = {
        "worker_id": "worker-a",
        "base_url": "http://worker-a:8000",
        "status": "online",
        "expires_at": time.time() - 1,
    }
    manager = manager_for_snapshot(active_snapshot(), expired)

    with pytest.raises(HTTPException) as unavailable:
        manager.get_runtime_owner_worker("run-1", "client-a", {"role": "client"})

    assert unavailable.value.status_code == 503


def test_runtime_owner_lookup_checks_client_ownership_before_forwarding():
    manager = manager_for_snapshot(active_snapshot(), {
        "worker_id": "worker-a",
        "base_url": "http://worker-a:8000",
        "status": "online",
        "expires_at": time.time() + 30,
    })

    with pytest.raises(HTTPException) as denied:
        manager.get_runtime_owner_worker("run-1", "other-client", {"role": "client"})

    assert denied.value.status_code == 403
    assert manager.runtime_worker_registry.lookups == []


def test_forward_request_preserves_auth_and_query_and_strips_hop_by_hop_headers(monkeypatch):
    captured = {}

    class FakeResponse:
        content = b'{"ok":true}'
        status_code = 201
        headers = {
            "content-type": "application/json",
            "connection": "keep-alive",
            "content-length": "11",
            "content-encoding": "gzip",
        }

    class FakeClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, traceback):
            return False

        async def request(self, method, url, params, headers, content):
            captured.update({
                "method": method,
                "url": url,
                "params": params,
                "headers": headers,
                "content": content,
            })
            return FakeResponse()

    monkeypatch.setattr(agent_routes.httpx, "AsyncClient", lambda **kwargs: FakeClient())
    monkeypatch.setattr(agent_routes, "get_manager", lambda request=None: SimpleNamespace(runtime_worker_id="worker-b", runtime_worker_internal_token="s" * 32))

    request = make_request(headers={
        "x-forwarded-for": "203.0.113.5",
        "x-forwarded-port": "443",
        "x-real-ip": "203.0.113.5",
        "x-agent-host-forwarded": "1",
    })
    response = asyncio.run(agent_routes._forward_request_to_runtime_worker(
        request,
        {"base_url": "http://worker-a:8000"},
    ))

    assert response.status_code == 201
    assert response.body == b'{"ok":true}'
    assert captured["method"] == "POST"
    assert captured["url"] == "http://worker-a:8000/v1/agents/runs/run-1"
    assert captured["params"]["after_event_id"] == "cursor"
    assert captured["headers"]["authorization"] == "Bearer client-token"
    assert captured["headers"]["X-Agent-Host-Forward-Token"] == "s" * 32
    assert captured["headers"]["X-Agent-Host-Forwarded-By"] == "worker-b"
    assert "host" not in captured["headers"]
    assert "connection" not in captured["headers"]
    assert "x-forwarded-for" not in captured["headers"]
    assert "x-forwarded-port" not in captured["headers"]
    assert "x-real-ip" not in captured["headers"]
    assert "x-agent-host-forwarded" not in captured["headers"]
    assert captured["content"] == b"{}"
    assert "content-encoding" not in response.headers


def test_forward_request_rejects_forwarding_loops(monkeypatch):
    request = make_request(headers={"x-agent-host-forward-token": "s" * 32})
    monkeypatch.setattr(
        agent_routes,
        "get_manager",
        lambda request=None: SimpleNamespace(runtime_worker_id="worker-b", runtime_worker_internal_token="s" * 32),
    )

    with pytest.raises(HTTPException) as error:
        asyncio.run(agent_routes._forward_request_to_runtime_worker(
            request,
            {"base_url": "http://worker-a:8000"},
        ))

    assert error.value.status_code == 503


def test_run_route_forwards_before_local_runtime_refresh(monkeypatch):
    request = make_request()
    worker = {"worker_id": "worker-a", "base_url": "http://worker-a:8000"}
    manager = SimpleNamespace(
        runtime_worker_id="worker-b",
        get_runtime_owner_worker=lambda *args, **kwargs: worker,
    )
    forwarded = object()

    async def forward(actual_request, actual_worker):
        assert actual_request is request
        assert actual_worker is worker
        return forwarded

    monkeypatch.setattr(agent_routes, "get_manager", lambda request=None: manager)
    monkeypatch.setattr(agent_routes, "_forward_request_to_runtime_worker", forward)

    result = asyncio.run(agent_routes.get_run("run-1", request))

    assert result is forwarded

def test_session_status_owner_lookup_uses_shared_latest_run():
    worker = {
        "worker_id": "worker-a",
        "base_url": "http://worker-a:8000",
        "status": "online",
        "expires_at": time.time() + 30,
    }
    manager = manager_for_snapshot(active_snapshot(), worker)
    manager.session_latest = {"session-a": "run-1"}
    manager._refresh_shared_session_latest = lambda: None

    assert manager.get_session_runtime_owner_worker(
        "session-a",
        "client-a",
        {"role": "client"},
    ) == worker

class FakeListRunStore:
    def __init__(self, run_id, snapshot):
        self.run_id = run_id
        self.snapshot = snapshot

    def list(self):
        return [(self.run_id, 1, self.snapshot)]


def test_idempotency_replay_returns_remote_active_run_snapshot_without_local_runtime():
    snapshot = active_snapshot()
    snapshot.update({
        "run_id": "run-1",
        "session_id": "session-a",
        "idempotency_key": "request-1",
        "idempotency_fingerprint": "fingerprint-1",
        "stored_response": {
            "run_id": "run-1",
            "session_id": "session-a",
            "status": "waiting_human",
        },
    })
    manager = object.__new__(agent_routes.AgentRunManager)
    manager.run_store_backend = "redis"
    manager.shared_run_store = FakeListRunStore("run-1", snapshot)
    manager.runtime_worker_id = "worker-b"
    manager.runs = {}

    response = manager.get_run_by_idempotency_key(
        "session-a",
        "client-a",
        "request-1",
        "fingerprint-1",
    )

    assert response == snapshot["stored_response"]


def test_idempotency_replay_rejects_remote_run_with_missing_owner():
    snapshot = active_snapshot(owner_id="")
    snapshot.update({
        "run_id": "run-1",
        "session_id": "session-a",
        "idempotency_key": "request-1",
        "idempotency_fingerprint": "fingerprint-1",
    })
    manager = object.__new__(agent_routes.AgentRunManager)
    manager.run_store_backend = "redis"
    manager.shared_run_store = FakeListRunStore("run-1", snapshot)
    manager.runtime_worker_id = "worker-b"
    manager.runs = {}

    with pytest.raises(HTTPException) as error:
        manager.get_run_by_idempotency_key(
            "session-a",
            "client-a",
            "request-1",
            "fingerprint-1",
        )

    assert error.value.status_code == 503

def test_session_status_route_forwards_to_latest_run_owner(monkeypatch):
    request = make_request(path="/v1/agents/sessions/session-a/status")
    worker = {"worker_id": "worker-a", "base_url": "http://worker-a:8000"}
    manager = SimpleNamespace(
        runtime_worker_id="worker-b",
        get_session_runtime_owner_worker=lambda *args, **kwargs: worker,
    )
    forwarded = object()

    async def forward(actual_request, actual_worker):
        assert actual_request is request
        assert actual_worker is worker
        return forwarded

    monkeypatch.setattr(agent_routes, "get_manager", lambda request=None: manager)
    monkeypatch.setattr(agent_routes, "_forward_request_to_runtime_worker", forward)

    result = asyncio.run(agent_routes.session_status("session-a", request))

    assert result is forwarded

def test_two_host_apps_forward_active_run_request_to_owner(monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from httpx import ASGITransport

    real_async_client = agent_routes.httpx.AsyncClient
    owner_calls = []
    proxy_calls = []

    class OwnerManager:
        runtime_worker_id = "worker-a"
        runtime_worker_internal_token = "s" * 32

        def get_runtime_owner_worker(self, run_id, client_id="", client_identity=None, allow_offline=False):
            return None

        async def takeover_offline_runtime(self, run_id, client_id="", client_identity=None):
            return False

        def get_run(self, run_id, client_id="", client_identity=None):
            owner_calls.append(run_id)
            return {
                "run_id": run_id,
                "status": "waiting_human",
                "owner_worker_id": self.runtime_worker_id,
            }

    class ProxyManager:
        runtime_worker_id = "worker-b"
        runtime_worker_internal_token = "s" * 32

        def get_runtime_owner_worker(self, run_id, client_id="", client_identity=None, allow_offline=False):
            return {
                "worker_id": "worker-a",
                "base_url": "http://worker-a:8000",
                "status": "online",
                "expires_at": time.time() + 30,
            }

        def get_run(self, run_id, client_id="", client_identity=None):
            proxy_calls.append(run_id)
            return {"run_id": run_id, "status": "local"}

    owner_app = FastAPI()
    owner_app.include_router(agent_routes.router)
    owner_app.state.agent_run_manager = OwnerManager()

    proxy_app = FastAPI()
    proxy_app.include_router(agent_routes.router)
    proxy_app.state.agent_run_manager = ProxyManager()

    class OwnerTransportClient:
        def __init__(self, **kwargs):
            self.client = real_async_client(
                transport=ASGITransport(app=owner_app),
                base_url="http://worker-a:8000",
                **kwargs,
            )

        async def __aenter__(self):
            await self.client.__aenter__()
            return self

        async def __aexit__(self, exc_type, exc, traceback):
            return await self.client.__aexit__(exc_type, exc, traceback)

        async def request(self, *args, **kwargs):
            return await self.client.request(*args, **kwargs)

    monkeypatch.setattr(agent_routes.httpx, "AsyncClient", OwnerTransportClient)

    with TestClient(proxy_app) as client:
        response = client.get(
            "/v1/agents/runs/run-1",
            headers={"Authorization": "Bearer client-token"},
        )

    assert response.status_code == 200
    assert response.json()["owner_worker_id"] == "worker-a"
    assert owner_calls == ["run-1"]
    assert proxy_calls == []

def test_session_delete_route_forwards_to_active_runtime_owner(monkeypatch):
    from fastapi import Response
    from infrastructure.external_auth import audit
    from interfaces.http.routes import session_routes

    request = make_request(path="/v1/agents/sessions/session-a")
    request.state.client_identity = {"client_id": "client-a", "role": "client"}
    worker = {"worker_id": "worker-a", "base_url": "http://worker-a:8000"}
    manager = SimpleNamespace(
        get_session_runtime_owner_worker=lambda *args, **kwargs: worker,
    )
    forwarded = object()

    async def forward(actual_request, actual_worker):
        assert actual_request is request
        assert actual_worker is worker
        return forwarded

    monkeypatch.setattr(agent_routes, "_manager_for_request", lambda actual_request: manager)
    monkeypatch.setattr(agent_routes, "_forward_request_to_runtime_worker", forward)
    audit_calls = []
    monkeypatch.setattr(audit, "emit", lambda *args, **kwargs: audit_calls.append((args, kwargs)))

    result = asyncio.run(
        session_routes.delete_session("session-a", request, Response())
    )

    assert result is forwarded
    assert audit_calls == []


def test_session_delete_route_audits_on_owner_instance(monkeypatch):
    from fastapi import Response
    from infrastructure.external_auth import audit
    from interfaces.http.routes import session_routes

    request = make_request(path="/v1/agents/sessions/session-a")
    request.state.client_identity = {"client_id": "client-a", "role": "client"}
    manager = SimpleNamespace(
        get_session_runtime_owner_worker=lambda *args, **kwargs: None,
        delete_session=lambda *args: asyncio.sleep(0, result={"status": "completed"}),
    )
    audit_calls = []
    monkeypatch.setattr(agent_routes, "_manager_for_request", lambda actual_request: manager)
    monkeypatch.setattr(audit, "emit", lambda *args, **kwargs: audit_calls.append((args, kwargs)))

    result = asyncio.run(
        session_routes.delete_session("session-a", request, Response())
    )

    assert result == {"status": "completed"}
    assert len(audit_calls) == 1




def test_forward_request_rejects_invalid_internal_token(monkeypatch):
    request = make_request(headers={"x-agent-host-forward-token": "forged"})
    monkeypatch.setattr(
        agent_routes,
        "get_manager",
        lambda request=None: SimpleNamespace(runtime_worker_id="worker-b", runtime_worker_internal_token="s" * 32),
    )

    with pytest.raises(HTTPException) as error:
        asyncio.run(agent_routes._forward_request_to_runtime_worker(
            request,
            {"base_url": "http://worker-a:8000"},
        ))

    assert error.value.status_code == 403

def test_run_route_fails_closed_when_owner_lease_is_unavailable(monkeypatch):
    request = make_request()

    def unavailable_owner(*args, **kwargs):
        raise HTTPException(status_code=503, detail="Runtime owner worker is unavailable")

    manager = SimpleNamespace(
        runtime_worker_id="worker-b",
        runtime_worker_internal_token="s" * 32,
        get_runtime_owner_worker=unavailable_owner,
        get_run=lambda *args, **kwargs: pytest.fail("proxy must not execute a remote Run locally"),
    )
    monkeypatch.setattr(agent_routes, "_manager_for_request", lambda actual_request: manager)

    with pytest.raises(HTTPException) as error:
        asyncio.run(agent_routes.get_run("run-1", request))

    assert error.value.status_code == 503


def test_terminal_shared_run_uses_canonical_response_field_without_owner_forwarding():
    manager = object.__new__(agent_routes.AgentRunManager)
    manager.run_store_backend = "redis"
    manager.shared_run_store = SimpleNamespace(
        get=lambda run_id: (
            1,
            {
                "client_id": "client-a",
                "runtime_owner_worker_id": "worker-a",
                "response": {"status": "completed"},
            },
        )
    )
    manager.runtime_worker_id = "worker-b"
    manager.runtime_worker_registry = None

    assert manager.get_runtime_owner_worker(
        "run-1",
        client_id="client-a",
        client_identity={"role": "client"},
    ) is None
