import pytest
from cryptography.fernet import Fernet

from fastapi import FastAPI
from fastapi.testclient import TestClient

from interfaces.http.routes import auth_routes


@pytest.fixture(autouse=True)
def credential_encryption_key(monkeypatch, tmp_path):
    monkeypatch.setenv("LLP_AUTH_ENCRYPTION_KEY", Fernet.generate_key().decode("ascii"))
    monkeypatch.setenv("LLP_AUTH_CREDENTIALS_FILE", str(tmp_path / "credentials.json"))


class FakeFlows:
    def __init__(self):
        self.calls = []
        self.pending = True

    def start_web(self, provider, redirect_uri, scopes):
        self.calls.append(("web", provider, redirect_uri, scopes))
        return {"state": "s1", "authorize_url": "https://github.com/login/oauth/authorize?state=s1"}

    def complete_web(self, state, code):
        self.calls.append(("callback", state, code))
        return {"access_token": "secret", "token_type": "Bearer", "scope": "repo", "expires_at": 99}

    def start_device(self, provider, scopes):
        self.calls.append(("device", provider, scopes))
        return {"device_code": "d1", "user_code": "ABCD", "verification_uri": "https://github.com/login/device", "interval": 5}

    def poll_device(self, device_code):
        if self.pending:
            return None
        return {"access_token": "secret", "token_type": "Bearer", "scope": "repo", "expires_at": 99}

    def refresh(self, provider):
        self.calls.append(("refresh", provider))
        return {"access_token": "fresh", "token_type": "Bearer", "scope": "repo", "expires_at": 100}

    def revoke(self, provider):
        self.calls.append(("revoke", provider))
        return True

    def installation(self, provider, app_id, installation_id, private_key):
        self.calls.append(("installation", app_id, installation_id))
        return {"access_token": "installation", "token_type": "Bearer", "scope": "installation", "expires_at": 1}


def _client(monkeypatch, flows):
    monkeypatch.setattr(auth_routes, "_flows", lambda: flows)
    app = FastAPI()
    app.include_router(auth_routes.router)
    return TestClient(app)


def test_public_auth_paths_are_only_callback_and_device():
    assert auth_routes.is_public_path("/auth/github/callback")
    assert auth_routes.is_public_path("/auth/github/device")
    assert auth_routes.is_public_path("/auth/github/device/poll")
    assert not auth_routes.is_public_path("/auth/github/authorize")
    assert not auth_routes.is_public_path("/auth/github/revoke")


def test_web_and_device_routes(monkeypatch):
    flows = FakeFlows()
    client = _client(monkeypatch, flows)

    started = client.get("/auth/github/authorize", params={"redirect_uri": "http://localhost/cb", "scopes": "repo,read:user"}).json()
    callback = client.get("/auth/github/callback", params={"state": "s1", "code": "code-1"}).json()
    device = client.post("/auth/github/device", params={"scopes": "repo"}).json()
    pending = client.get("/auth/github/device/poll", params={"device_code": "d1"}).json()
    flows.pending = False
    complete = client.get("/auth/github/device/poll", params={"device_code": "d1"}).json()

    assert started["state"] == "s1"
    assert callback["provider"] == "github" and "access_token" not in callback
    assert device["user_code"] == "ABCD"
    assert pending["status"] == "pending"
    assert complete["status"] == "complete" and "access_token" not in complete
    assert flows.calls[0][3] == ["repo", "read:user"]


def test_admin_auth_routes(monkeypatch):
    flows = FakeFlows()
    client = _client(monkeypatch, flows)

    refreshed = client.post("/auth/github/refresh").json()
    revoked = client.post("/auth/github/revoke").json()
    installed = client.post(
        "/auth/github/installation",
        json={"app_id": "1", "installation_id": "2", "private_key": "key"},
    ).json()
    status = client.get("/auth/github/status").json()

    assert refreshed["token_type"] == "Bearer"
    assert revoked["revoked"] is True
    assert installed["scope"] == "installation"
    assert status["provider"] == "github"
    assert ("installation", "1", "2") in flows.calls


def test_callback_returns_html_for_browser(monkeypatch):
    flows = FakeFlows()
    client = _client(monkeypatch, flows)

    response = client.get(
        "/auth/github/callback",
        params={"state": "s1", "code": "code-1"},
        headers={"accept": "text/html"},
    )

    assert response.status_code == 200
    assert "Authorization Complete" in response.text
    assert "github" in response.text


def test_status_reports_connected_expired_missing(monkeypatch, tmp_path):
    from infrastructure.external_auth.credentials import CredentialStore

    store_path = str(tmp_path / "credentials.json")
    monkeypatch.setenv("LLP_AUTH_CREDENTIALS_FILE", store_path)
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.delenv("GITHUB_PAT", raising=False)
    client = _client(monkeypatch, FakeFlows())

    missing = client.get("/auth/github/status").json()
    assert missing["status"] == "missing"

    store = CredentialStore(store_path)
    store.save("github", {"access_token": "tok", "expires_at": 1})
    expired = client.get("/auth/github/status").json()
    assert expired["status"] == "expired"

    store.save("github", {"access_token": "tok", "expires_at": 9999999999})
    connected = client.get("/auth/github/status").json()
    assert connected["status"] == "connected"



def test_figma_authorize_uses_default_redirect_uri(monkeypatch, tmp_path):
    from infrastructure.external_auth.providers.figma import DEFAULT_REDIRECT_URI, DEFAULT_SCOPES

    monkeypatch.setenv("FIGMA_CLIENT_ID", "client-id")
    monkeypatch.setenv("FIGMA_CLIENT_SECRET", "client-secret")
    monkeypatch.setenv("FIGMA_ALLOWED_SCOPES", " ".join(DEFAULT_SCOPES))
    monkeypatch.delenv("FIGMA_REDIRECT_URI", raising=False)
    monkeypatch.setenv("LLP_AUTH_FLOWS_FILE", str(tmp_path / "flows.json"))
    monkeypatch.setenv("LLP_AUTH_CREDENTIALS_FILE", str(tmp_path / "credentials.json"))
    monkeypatch.setattr(auth_routes, "_flows", lambda: __import__("infrastructure.external_auth.oauth", fromlist=["OAuthFlows"]).OAuthFlows())

    app = FastAPI()
    app.include_router(auth_routes.router)
    response = TestClient(app).get("/auth/figma/authorize")

    assert response.status_code == 200
    assert "redirect_uri=http" in response.json()["authorize_url"]
    from urllib.parse import unquote

    assert DEFAULT_REDIRECT_URI in unquote(response.json()["authorize_url"])


def test_figma_unsupported_auth_flows_return_stable_errors(monkeypatch, tmp_path):
    from infrastructure.external_auth.providers.figma import DEFAULT_SCOPES

    monkeypatch.setenv("FIGMA_CLIENT_ID", "client-id")
    monkeypatch.setenv("FIGMA_CLIENT_SECRET", "client-secret")
    monkeypatch.setenv("FIGMA_ALLOWED_SCOPES", " ".join(DEFAULT_SCOPES))
    monkeypatch.setenv("LLP_AUTH_CREDENTIALS_FILE", str(tmp_path / "credentials.json"))
    monkeypatch.setattr(auth_routes, "_flows", lambda: __import__("infrastructure.external_auth.oauth", fromlist=["OAuthFlows"]).OAuthFlows())

    app = FastAPI()
    app.include_router(auth_routes.router)
    client = TestClient(app)

    device = client.post("/auth/figma/device")
    installation = client.post(
        "/auth/figma/installation",
        json={"app_id": "1", "installation_id": "2", "private_key": "key"},
    )

    assert device.status_code == 400
    assert device.json() == {"error": {"code": "unsupported_auth_flow", "provider": "figma", "flow": "device"}}
    assert installation.status_code == 400
    assert installation.json() == {"error": {"code": "unsupported_auth_flow", "provider": "figma", "flow": "installation"}}


def test_auth_status_exposes_only_non_sensitive_fields(monkeypatch, tmp_path):
    from infrastructure.external_auth.credentials import CredentialStore

    path = str(tmp_path / "credentials.json")
    monkeypatch.setenv("LLP_AUTH_CREDENTIALS_FILE", path)
    CredentialStore(path).save(
        "figma",
        {
            "access_token": "secret-access",
            "refresh_token": "secret-refresh",
            "client_secret": "secret-client",
            "oauth_metadata": {"token_endpoint": "private"},
            "scope": "current_user:read",
            "expires_at": 4102444800,
            "user_id_string": "user-123",
        },
    )
    client = _client(monkeypatch, FakeFlows())
    response = client.get("/auth/figma/status").json()

    assert response["status"] == "connected"
    assert response["scope"] == "current_user:read"
    assert response["user_id_string"] == "user-123"
    assert not {"access_token", "refresh_token", "client_secret", "oauth_metadata", "scopes"} & set(response)
