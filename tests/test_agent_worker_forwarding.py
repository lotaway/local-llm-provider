import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest
from fastapi import HTTPException

from interfaces.http.routes.agent_worker_forwarding import forward_run_request


class FakeRequest:
    def __init__(self, headers=None):
        self.headers = headers or {"authorization": "Bearer user-token", "content-type": "application/json"}
        self.method = "POST"
        self.url = SimpleNamespace(path="/v1/agents/runs/run-1/decisions")
        self.query_params = {"trace": "true"}

    async def body(self):
        return b'{"decision":"approve"}'


class FakeStore:
    def __init__(self, owner_id):
        self.owner_id = owner_id

    def get(self, run_id):
        return 4, {"run_id": run_id, "runtime_owner_worker_id": self.owner_id}


class FakeRegistry:
    def __init__(self, worker):
        self.worker = worker
        self.lookups = []

    def get(self, worker_id):
        self.lookups.append(worker_id)
        return self.worker


def manager(owner_id="worker-remote", worker=None):
    return SimpleNamespace(
        runtime_worker_id="worker-local",
        runtime_worker_registry=FakeRegistry(worker or {
            "worker_id": "worker-remote",
            "base_url": "http://worker-remote.internal:8000",
            "status": "online",
        }),
        run_store_backend="redis",
        shared_run_store=FakeStore(owner_id),
        runs={},
    )


def test_forward_run_request_preserves_user_auth_and_payload(monkeypatch):
    monkeypatch.setenv("AGENT_HOST_INTERNAL_TOKEN", "shared-internal-token-0123456789abcdef")
    captured = {}

    class FakeAsyncClient:
        def __init__(self, **kwargs):
            captured["client_options"] = kwargs

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def request(self, method, url, params, content, headers):
            captured.update({
                "method": method,
                "url": url,
                "params": params,
                "content": content,
                "headers": headers,
            })
            return httpx.Response(
                202,
                content=b'{"status":"completed"}',
                headers={"content-type": "application/json", "x-request-id": "request-1"},
                request=httpx.Request(method, url),
            )

    monkeypatch.setattr(httpx, "AsyncClient", FakeAsyncClient)

    response = asyncio.run(
        forward_run_request(FakeRequest(), "run-1", manager())
    )

    assert response.status_code == 202
    assert json.loads(response.body) == {"status": "completed"}
    assert captured["url"] == "http://worker-remote.internal:8000/v1/agents/runs/run-1/decisions"
    assert captured["headers"]["authorization"] == "Bearer user-token"
    assert captured["headers"]["X-Agent-Host-Forward-Token"] == "shared-internal-token-0123456789abcdef"
    assert captured["headers"]["X-Agent-Host-Forwarded-By"] == "worker-local"
    assert captured["content"] == b'{"decision":"approve"}'
    assert captured["client_options"]["trust_env"] is False


def test_forward_run_request_skips_local_runtime_owner(monkeypatch):
    monkeypatch.delenv("AGENT_HOST_INTERNAL_TOKEN", raising=False)
    local = manager(owner_id="worker-local")

    response = asyncio.run(
        forward_run_request(FakeRequest(), "run-1", local)
    )

    assert response is None
    assert local.runtime_worker_registry.lookups == []


def test_forward_run_request_fails_closed_when_owner_is_offline(monkeypatch):
    monkeypatch.setenv("AGENT_HOST_INTERNAL_TOKEN", "shared-internal-token-0123456789abcdef")
    remote = manager(worker={"worker_id": "worker-remote", "status": "offline"})

    with pytest.raises(HTTPException) as error:
        asyncio.run(
            forward_run_request(FakeRequest(), "run-1", remote)
        )

    assert error.value.status_code == 503


def test_forward_run_request_rejects_forwarding_loop(monkeypatch):
    monkeypatch.setenv("AGENT_HOST_INTERNAL_TOKEN", "shared-internal-token-0123456789abcdef")
    request = FakeRequest({"x-agent-host-forward-token": "shared-internal-token-0123456789abcdef"})

    with pytest.raises(HTTPException) as error:
        asyncio.run(
            forward_run_request(request, "run-1", manager())
        )

    assert error.value.status_code == 503
    assert "non-owner" in error.value.detail


def test_forward_run_request_requires_shared_internal_token(monkeypatch):
    monkeypatch.delenv("AGENT_HOST_INTERNAL_TOKEN", raising=False)

    with pytest.raises(HTTPException) as error:
        asyncio.run(
            forward_run_request(FakeRequest(), "run-1", manager())
        )

    assert error.value.status_code == 503
    assert "not configured" in error.value.detail

def test_forward_run_request_rejects_short_internal_token(monkeypatch):
    monkeypatch.setenv("AGENT_HOST_INTERNAL_TOKEN", "too-short")

    with pytest.raises(HTTPException) as error:
        asyncio.run(
            forward_run_request(FakeRequest(), "run-1", manager())
        )

    assert error.value.status_code == 503
    assert "32-character" in error.value.detail
