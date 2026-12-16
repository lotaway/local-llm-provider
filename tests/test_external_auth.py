import json

import pytest

from infrastructure.external_auth import audit
from infrastructure.external_auth.credentials import CredentialStore
from infrastructure.external_auth.discovery import parse_www_authenticate
from infrastructure.external_auth.oauth import OAuthFlows, challenge
from infrastructure.external_auth.providers import AuthProvider, GitHubProvider, Token


class FakeProvider:
    supports_device_flow = True
    supports_installation = False
    supports_remote_revoke = True

    def __init__(self):
        self.codes = []
        self.revoked = []
        self.pending = True

    def authorize_url(self, state, challenge_value, redirect_uri, scopes):
        return f"https://example.com/auth?state={state}&challenge={challenge_value}"

    def exchange_code(self, code, verifier, redirect_uri):
        self.codes.append((code, verifier, redirect_uri))
        return Token(access_token="web-token", refresh_token="refresh", scope="repo")

    def exchange_device_code(self, scopes):
        from infrastructure.external_auth.providers import DeviceGrant

        return DeviceGrant("device", "ABCD", "https://example.com/device")

    def poll_device_code(self, device_code):
        if self.pending:
            return None
        return Token(access_token="device-token")

    def refresh(self, token):
        return Token(access_token="refreshed", refresh_token="refresh-2")

    def revoke(self, token):
        self.revoked.append(token.access_token)


@pytest.fixture
def auth_files(monkeypatch, tmp_path):
    for name, path in (
        ("LLP_AUTH_CREDENTIALS_FILE", tmp_path / "credentials.json"),
        ("LLP_AUTH_FLOWS_FILE", tmp_path / "flows.json"),
        ("LLP_AUTH_AUDIT_FILE", tmp_path / "audit.jsonl"),
    ):
        monkeypatch.setenv(name, str(path))
    from cryptography.fernet import Fernet
    monkeypatch.setenv("LLP_AUTH_ENCRYPTION_KEY", Fernet.generate_key().decode("ascii"))
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.delenv("GITHUB_PAT", raising=False)
    return tmp_path


def test_pkce_challenge_matches_rfc_vector():
    verifier = "dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk"
    assert challenge(verifier) == "E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM"


def test_credential_store_env_fallback_and_persistence(monkeypatch, auth_files):
    monkeypatch.setenv("GITHUB_TOKEN", "env-token")
    store = CredentialStore()
    assert store.access_token("github") == "env-token"

    store.save("github", {"access_token": "saved-token"})
    assert store.access_token("github") == "saved-token"
    stored = (auth_files / "credentials.json").read_text()
    assert "saved-token" not in stored
    assert json.loads(stored)["format"] == "llp-credential-store"
    assert store.list() == ["github"]

    store.delete("github")
    assert store.access_token("github") == "env-token"


def test_web_flow_persists_token_and_consumes_state(auth_files, monkeypatch):
    provider = FakeProvider()
    monkeypatch.setattr(OAuthFlows, "_provider", staticmethod(lambda name, metadata=None: provider))
    flows = OAuthFlows()

    started = flows.start_web("github", "http://localhost/callback", ["repo"])
    token = flows.complete_web(started["state"], "code-1")

    assert "challenge=" in started["authorize_url"]
    assert token["access_token"] == "web-token"
    assert CredentialStore().access_token("github") == "web-token"
    assert provider.codes[0][0] == "code-1"
    with pytest.raises(ValueError):
        flows.complete_web(started["state"], "code-1")


def test_device_flow_polls_until_complete(auth_files, monkeypatch):
    provider = FakeProvider()
    monkeypatch.setattr(OAuthFlows, "_provider", staticmethod(lambda name, metadata=None: provider))
    flows = OAuthFlows()

    grant = flows.start_device("github", ["repo"])
    first = flows.poll_device(grant["device_code"])
    provider.pending = False
    token = flows.poll_device(grant["device_code"])

    assert grant["user_code"] == "ABCD"
    assert first is None
    assert token["access_token"] == "device-token"
    with pytest.raises(ValueError):
        flows.poll_device(grant["device_code"])


def test_refresh_and_revoke_update_store(auth_files, monkeypatch):
    provider = FakeProvider()
    monkeypatch.setattr(OAuthFlows, "_provider", staticmethod(lambda name, metadata=None: provider))
    store = CredentialStore()
    store.save("github", {"access_token": "old", "refresh_token": "refresh"})
    flows = OAuthFlows(store=store)

    assert flows.refresh("github")["access_token"] == "refreshed"
    assert store.access_token("github") == "refreshed"
    assert flows.revoke("github") is True
    assert provider.revoked == ["refreshed"]
    assert store.access_token("github") == ""


def test_poll_device_code_uses_keyword_data(monkeypatch):
    captured = {}

    class Response:
        status_code = 200

        def json(self):
            return {"access_token": "device-token"}

        def raise_for_status(self):
            return None

    def fake_post(url, **kwargs):
        captured["url"] = url
        captured.update(kwargs)
        return Response()

    monkeypatch.setattr("infrastructure.external_auth.providers.base.httpx.post", fake_post)
    provider = AuthProvider(
        {"token_url": "https://example.com/token", "client_id": "cid"}
    )

    token = provider.poll_device_code("device-1")

    assert token.access_token == "device-token"
    assert captured["data"]["device_code"] == "device-1"
    assert captured["headers"] == {"Accept": "application/json"}


def test_github_installation_token_uses_app_jwt(monkeypatch):
    captured = {}

    def fake_post(self, url, data, headers=None):
        captured.update(url=url, headers=headers)
        return {"token": "installation-token", "expires_in": 3600}

    monkeypatch.setattr(GitHubProvider, "_post", fake_post)
    monkeypatch.setattr(GitHubProvider, "_app_jwt", staticmethod(lambda app_id, key: "jwt"))
    provider = GitHubProvider(base_url="https://ghe.example.com")
    token = provider.installation_token("1", "2", "private-key")

    assert token.access_token == "installation-token"
    assert captured["url"].endswith("/app/installations/2/access_tokens")
    assert captured["headers"]["Authorization"] == "Bearer jwt"


def test_discovery_and_audit_helpers(auth_files):
    parsed = parse_www_authenticate(
        'Bearer realm="mcp", resource_metadata="https://example.com/.well-known/oauth-protected-resource"'
    )
    assert parsed["scheme"] == "bearer"
    assert parsed["resource_metadata"].endswith("oauth-protected-resource")

    audit.emit("oauth_web_started", provider="github")
    records = audit.tail()
    assert records[-1]["event"] == "oauth_web_started"
    assert (auth_files / "audit.jsonl").is_file()
    flows_file = auth_files / "flows.json"
    assert not flows_file.is_file() or json.loads(flows_file.read_text()) == {}


def test_auth_audit_redacts_credentials_and_oauth_secrets(auth_files):
    audit.emit(
        "oauth_web_started",
        provider="github",
        access_token="access-secret",
        refresh_token="refresh-secret",
        state="state-secret",
        code="authorization-code-secret",
        metadata={
            "api_key": "nested-api-secret",
            "local_path": "/Users/developer/private/config.json",
            "safe": "visible",
        },
    )

    record = audit.tail()[-1]

    assert record["access_token"] == "[REDACTED]"
    assert record["refresh_token"] == "[REDACTED]"
    assert record["state"] == "[REDACTED]"
    assert record["code"] == "[REDACTED]"
    assert record["metadata"]["api_key"] == "[REDACTED]"
    assert record["metadata"]["local_path"] == "[LOCAL_PATH]"
    assert record["metadata"]["safe"] == "visible"
    assert "access-secret" not in (auth_files / "audit.jsonl").read_text()


def test_auth_audit_file_permissions_are_private(auth_files):
    import os
    import stat

    audit.emit("permission_check", provider="github")

    if os.name != "nt":
        mode = stat.S_IMODE((auth_files / "audit.jsonl").stat().st_mode)
        assert mode & 0o077 == 0


def test_credential_store_requires_encryption_key_for_persistence(monkeypatch, auth_files):
    from infrastructure.external_auth.credentials import CredentialEncryptionRequired

    monkeypatch.delenv("LLP_AUTH_ENCRYPTION_KEY", raising=False)

    with pytest.raises(CredentialEncryptionRequired):
        CredentialStore().save("github", {"access_token": "must-not-be-written"})

    assert not (auth_files / "credentials.json").exists()


def test_credential_store_migrates_legacy_plaintext_file_when_key_is_configured(auth_files):
    path = auth_files / "credentials.json"
    path.write_text(json.dumps({
        "providers": {"github": {"access_token": "legacy-token"}},
    }))
    store = CredentialStore()

    assert store.access_token("github") == "legacy-token"
    stored = path.read_text()

    assert "legacy-token" not in stored
    assert json.loads(stored)["format"] == "llp-credential-store"


def test_oauth_flow_state_file_uses_private_permissions(auth_files, monkeypatch):
    import os
    import stat

    provider = FakeProvider()
    monkeypatch.setattr(OAuthFlows, "_provider", staticmethod(lambda name, metadata=None: provider))
    flows = OAuthFlows()
    started = flows.start_web("github", "http://localhost/callback", ["repo"])
    path = auth_files / "flows.json"

    assert path.is_file()
    assert json.loads(path.read_text())[started["state"]]["verifier"]
    if os.name != "nt":
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
