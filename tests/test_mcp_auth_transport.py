import pytest
from cryptography.fernet import Fernet

import json

from infrastructure.external_auth.credentials import CredentialStore
from infrastructure.mcp_transport.headers import AuthHeaders
from infrastructure.mcp_transport.http_transport import HttpMCPTransport


@pytest.fixture(autouse=True)
def credential_encryption_key(monkeypatch, tmp_path):
    monkeypatch.setenv("LLP_AUTH_ENCRYPTION_KEY", Fernet.generate_key().decode("ascii"))
    monkeypatch.setenv("LLP_AUTH_CREDENTIALS_FILE", str(tmp_path / "credentials.json"))


class FakeResponse:
    def __init__(self, status_code, payload=None, headers=None, text=""):
        self.status_code = status_code
        self.payload = payload or {}
        self.headers = headers or {}
        self.text = text or json.dumps(self.payload)

    def json(self):
        return self.payload


class FakeClient:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []
        self.closed = False

    def post(self, url, json=None, headers=None, **options):
        self.calls.append({"url": url, "json": json, "headers": headers, "options": options})
        return self.responses.pop(0)

    def close(self):
        self.closed = True


class RefreshingHeaders:
    def __init__(self, store):
        self.store = store
        self.refresh_count = 0

    def __call__(self):
        return {"Authorization": f"Bearer {self.store.access_token('github')}"}

    def refresh(self):
        self.refresh_count += 1
        self.store.save("github", {"access_token": "fresh"})


class FakeFlows:
    def __init__(self, store):
        self.store = store

    def refresh(self, provider):
        self.store.save(provider, {"access_token": "proactive"})


def _transport(tmp_path, responses, store=None, max_response_chars=None):
    store = store or CredentialStore(str(tmp_path / "credentials.json"))
    transport = HttpMCPTransport(
        "https://mcp.example.com/message",
        lambda: {"Authorization": f"Bearer {store.access_token('github')}"},
        max_response_chars=max_response_chars,
    )
    transport._client = FakeClient(responses)
    return transport, store


def test_http_transport_injects_auth_header(tmp_path):
    store = CredentialStore(str(tmp_path / "credentials.json"))
    store.save("github", {"access_token": "token-1"})
    transport, store = _transport(
        tmp_path, [FakeResponse(200, {"jsonrpc": "2.0", "result": {"ok": True}})], store
    )

    result = transport.request("tools/list", {"cursor": "c1"}, timeout=1.5)

    assert result == {"ok": True}
    assert transport._client.calls[0]["headers"]["Authorization"] == "Bearer token-1"
    assert transport._client.calls[0]["options"] == {"timeout": 1.5}


def test_http_transport_refreshes_on_401(tmp_path):
    store = CredentialStore(str(tmp_path / "credentials.json"))
    store.save("github", {"access_token": "old"})
    headers = RefreshingHeaders(store)
    transport = HttpMCPTransport("https://mcp.example.com/message", headers)
    transport._client = FakeClient(
        [
            FakeResponse(
                401,
                headers={
                    "www-authenticate": 'Bearer resource_metadata="https://example.com/.well-known/oauth-protected-resource"'
                },
            ),
            FakeResponse(200, {"jsonrpc": "2.0", "result": {"ok": True}}),
        ]
    )

    assert transport.request("initialize", {}) == {"ok": True}
    assert headers.refresh_count == 1
    assert transport._client.calls[1]["headers"]["Authorization"] == "Bearer fresh"


def test_http_transport_parses_sse_and_truncates(tmp_path):
    body = (
        'event: message\ndata: {"jsonrpc":"2.0","result":{"progress":1}}\n\n'
        'event: message\ndata: {"jsonrpc":"2.0","result":{"content":"abcdefghij"}}\n\n'
    )
    response = FakeResponse(200, headers={"content-type": "text/event-stream"}, text=body)
    transport, _ = _transport(tmp_path, [response], max_response_chars=15)

    result = transport.request("tools/call", {})

    assert result["truncated"] is True
    assert result["content"].startswith('{"content"')


def test_auth_headers_refresh_expired_token(tmp_path):
    store = CredentialStore(str(tmp_path / "credentials.json"))
    store.save(
        "github", {"access_token": "expired", "refresh_token": "r", "expires_at": 1}
    )
    headers = AuthHeaders("github", store=store, flows=FakeFlows(store))

    assert headers() == {"Authorization": "Bearer proactive"}


def test_http_transport_raises_auth_required_after_401(tmp_path):
    from utils.mcp_protocol import MCPAuthRequiredError

    store = CredentialStore(str(tmp_path / "credentials.json"))
    store.save("github", {"access_token": "old"})
    headers = AuthHeaders("github", store=store)
    transport = HttpMCPTransport("https://mcp.example.com/message", headers)
    transport._client = FakeClient(
        [
            FakeResponse(401, headers={"www-authenticate": "Bearer"}),
            FakeResponse(401, headers={"www-authenticate": "Bearer"}),
        ]
    )

    try:
        transport.request("tools/list", {})
    except MCPAuthRequiredError as error:
        assert error.context["provider"] == "github"
    else:
        raise AssertionError("MCPAuthRequiredError expected")
