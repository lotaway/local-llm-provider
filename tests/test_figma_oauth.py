import base64
import time

import pytest
from cryptography.fernet import Fernet

from infrastructure.external_auth.credentials import CredentialStore
from infrastructure.external_auth.oauth import OAuthFlows
from infrastructure.external_auth.providers.base import AuthProvider, Token
from infrastructure.external_auth.providers.figma import DEFAULT_REDIRECT_URI, DEFAULT_SCOPES, FigmaProvider


@pytest.fixture(autouse=True)
def credential_encryption_key(monkeypatch, tmp_path):
    monkeypatch.setenv("LLP_AUTH_ENCRYPTION_KEY", Fernet.generate_key().decode("ascii"))
    monkeypatch.setenv("LLP_AUTH_CREDENTIALS_FILE", str(tmp_path / "credentials.json"))


def _configure_figma(monkeypatch, tmp_path):
    monkeypatch.setenv("FIGMA_CLIENT_ID", "client-id")
    monkeypatch.setenv("FIGMA_CLIENT_SECRET", "client-secret")
    monkeypatch.setenv("FIGMA_ALLOWED_SCOPES", " ".join(DEFAULT_SCOPES))
    monkeypatch.setenv("FIGMA_REDIRECT_URI", DEFAULT_REDIRECT_URI)
    monkeypatch.setenv("LLP_AUTH_CREDENTIALS_FILE", str(tmp_path / "credentials.json"))
    monkeypatch.setenv("LLP_AUTH_FLOWS_FILE", str(tmp_path / "flows.json"))
    return CredentialStore(str(tmp_path / "credentials.json"))


def test_figma_provider_uses_basic_auth_for_code_exchange(monkeypatch, tmp_path):
    _configure_figma(monkeypatch, tmp_path)
    captured = {}

    def fake_post(self, url, data, headers=None):
        captured.update(url=url, data=data, headers=headers)
        return {
            "access_token": "access",
            "refresh_token": "refresh",
            "expires_in": 3600,
            "scope": "current_user:read",
            "user_id_string": "user-123",
        }

    monkeypatch.setattr(AuthProvider, "_post", fake_post)
    token = FigmaProvider().exchange_code("code", "verifier", DEFAULT_REDIRECT_URI)

    expected = base64.b64encode(b"client-id:client-secret").decode("ascii")
    assert captured["url"] == "https://api.figma.com/v1/oauth/token"
    assert captured["headers"]["Authorization"] == f"Basic {expected}"
    assert "client_id" not in captured["data"]
    assert "client_secret" not in captured["data"]
    assert token.user_id_string == "user-123"


def test_figma_refresh_uses_its_own_endpoint_and_basic_auth(monkeypatch, tmp_path):
    _configure_figma(monkeypatch, tmp_path)
    captured = {}

    def fake_post(self, url, data, headers=None):
        captured.update(url=url, data=data, headers=headers)
        return {"access_token": "new-access", "expires_in": 3600}

    monkeypatch.setattr(AuthProvider, "_post", fake_post)
    token = FigmaProvider().refresh(Token("old-access", refresh_token="old-refresh"))

    assert captured["url"] == "https://api.figma.com/v1/oauth/refresh"
    assert captured["data"]["refresh_token"] == "old-refresh"
    assert captured["headers"]["Authorization"].startswith("Basic ")
    assert token.access_token == "new-access"


def test_figma_provider_declares_unsupported_flows_and_no_remote_revoke(monkeypatch, tmp_path):
    _configure_figma(monkeypatch, tmp_path)
    provider = FigmaProvider()

    assert provider.supports_device_flow is False
    assert provider.supports_installation is False
    assert provider.supports_remote_revoke is False

    with pytest.raises(ValueError, match="unsupported_auth_flow:device"):
        provider.exchange_device_code([])

    with pytest.raises(ValueError, match="unsupported_auth_flow:installation"):
        provider.installation_token("1", "2", "key")

    assert provider.revoke(Token("access")) is None


def test_oauth_provider_metadata_preserves_figma_subclass(monkeypatch, tmp_path):
    _configure_figma(monkeypatch, tmp_path)

    provider = OAuthFlows._provider("figma", {"resource": "https://resource.example"})

    assert isinstance(provider, FigmaProvider)
    assert provider.config["token_url"] == "https://api.figma.com/v1/oauth/token"
    assert "resource" not in provider.config


def test_figma_metadata_cannot_override_fixed_oauth_endpoints(monkeypatch, tmp_path):
    _configure_figma(monkeypatch, tmp_path)

    provider = OAuthFlows._provider(
        "figma",
        {
            "authorization_endpoint": "https://attacker.example/authorize",
            "token_endpoint": "https://attacker.example/token",
            "resource": "https://attacker.example",
        },
    )

    assert provider.config["authorize_url"] == "https://www.figma.com/oauth"
    assert provider.config["token_url"] == "https://api.figma.com/v1/oauth/token"
    assert "resource" not in provider.config


def test_figma_authorization_validates_allowed_scopes_and_redirect(monkeypatch, tmp_path):
    _configure_figma(monkeypatch, tmp_path)
    flows = OAuthFlows()

    result = flows.start_web("figma", DEFAULT_REDIRECT_URI, ["current_user:read"])

    assert result["authorize_url"].startswith("https://www.figma.com/oauth?")
    with pytest.raises(ValueError, match="oauth_scope_not_allowed"):
        flows.start_web("figma", DEFAULT_REDIRECT_URI, ["teams:write"])
    with pytest.raises(ValueError, match="figma_redirect_uri_mismatch"):
        flows.start_web("figma", "http://localhost:9999/callback", ["current_user:read"])


def test_figma_configuration_requires_client_and_allowed_scopes(monkeypatch):
    monkeypatch.delenv("FIGMA_CLIENT_ID", raising=False)
    monkeypatch.delenv("FIGMA_CLIENT_SECRET", raising=False)
    monkeypatch.delenv("FIGMA_ALLOWED_SCOPES", raising=False)

    with pytest.raises(ValueError, match="figma_oauth_client_not_configured"):
        FigmaProvider().validate_configuration()


def test_refresh_merge_preserves_missing_token_fields(monkeypatch, tmp_path):
    store = _configure_figma(monkeypatch, tmp_path)
    store.save(
        "figma",
        {
            "access_token": "old-access",
            "refresh_token": "old-refresh",
            "expires_at": time.time() + 5000,
            "scope": "current_user:read file_content:read",
            "user_id_string": "user-123",
            "oauth_metadata": {"resource": "resource"},
        },
    )
    flows = OAuthFlows(store)
    record = flows._store_token(
        "figma",
        Token("new-access", expires_at=0, refresh_token="", scope="", user_id_string=""),
        ["current_user:read"],
    )

    assert record["access_token"] == "new-access"
    assert record["refresh_token"] == "old-refresh"
    assert record["expires_at"] > time.time()
    assert record["scope"] == "current_user:read file_content:read"
    assert record["user_id_string"] == "user-123"
    assert record["oauth_metadata"] == {"resource": "resource"}


def test_figma_revoke_deletes_local_credentials_without_remote_request(monkeypatch, tmp_path):
    store = _configure_figma(monkeypatch, tmp_path)
    store.save("figma", {"access_token": "access", "refresh_token": "refresh"})
    flows = OAuthFlows(store)

    assert flows.revoke("figma") is True
    assert store.get("figma") == {}



def test_figma_revoke_removes_refresh_only_local_credential(monkeypatch, tmp_path):
    store = _configure_figma(monkeypatch, tmp_path)
    store.save("figma", {"refresh_token": "refresh"})
    flows = OAuthFlows(store)

    assert flows.revoke("figma") is True
    assert store.get("figma") == {}



def test_figma_static_token_environment_variable_is_not_used(monkeypatch, tmp_path):
    path = str(tmp_path / "credentials.json")
    monkeypatch.setenv("LLP_AUTH_CREDENTIALS_FILE", path)
    monkeypatch.setenv("FIGMA_TOKEN", "must-not-be-used")

    assert CredentialStore(path).get("figma") == {}



def test_oauth_invalid_grant_is_normalized(monkeypatch):
    import httpx

    class Response:
        status_code = 400

        def raise_for_status(self):
            request = httpx.Request("POST", "https://api.figma.com/v1/oauth/token")
            response = httpx.Response(400, request=request, json={"error": "invalid_grant"})
            raise httpx.HTTPStatusError("invalid grant", request=request, response=response)

        def json(self):
            return {"error": "invalid_grant"}

    monkeypatch.setattr(httpx, "post", lambda *args, **kwargs: Response())

    with pytest.raises(ValueError, match="oauth_invalid_grant"):
        AuthProvider({})._post("https://api.figma.com/v1/oauth/token", {})
