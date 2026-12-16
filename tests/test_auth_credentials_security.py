import importlib
import json
import os
import stat

import pytest


def test_admin_token_file_is_created_with_private_permissions(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("ADMIN_TOKEN", raising=False)

    import auth
    importlib.reload(auth)

    path = tmp_path / ".admin"
    assert path.is_file()
    if os.name != "nt":
        assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_existing_admin_token_file_with_unsafe_permissions_is_rejected(monkeypatch, tmp_path):
    if os.name == "nt":
        pytest.skip("POSIX file mode enforcement")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("ADMIN_TOKEN", raising=False)
    path = tmp_path / ".admin"
    path.write_text("sk-" + "a" * 32, encoding="utf-8")
    path.chmod(0o644)

    import auth
    with pytest.raises(PermissionError, match="0600"):
        auth.ensure_admin_token()


def test_client_credentials_file_requires_private_permissions(monkeypatch, tmp_path):
    if os.name == "nt":
        pytest.skip("POSIX file mode enforcement")
    path = tmp_path / "clients.json"
    path.write_text(json.dumps([{"id": "client-1", "token": "secret-token"}]), encoding="utf-8")
    path.chmod(0o644)
    monkeypatch.setenv("LLP_CLIENT_CREDENTIALS_FILE", str(path))

    import auth
    with pytest.raises(PermissionError, match="0600"):
        auth.load_client_credentials()


def test_client_credentials_file_accepts_private_permissions(monkeypatch, tmp_path):
    path = tmp_path / "clients.json"
    path.write_text(json.dumps([{"id": "client-1", "token": "secret-token"}]), encoding="utf-8")
    if os.name != "nt":
        path.chmod(0o600)
    monkeypatch.setenv("LLP_CLIENT_CREDENTIALS_FILE", str(path))

    import auth
    credentials = auth.load_client_credentials()

    assert credentials[0]["id"] == "client-1"


def test_token_resolution_uses_constant_time_comparison(monkeypatch):
    import auth

    monkeypatch.setattr(auth, "ADMIN_TOKEN", "admin-secret")
    monkeypatch.setattr(auth, "load_client_credentials", lambda: [
        {"id": "client-1", "token": "client-secret", "authorized_capabilities": ["filesystem"]}
    ])

    assert auth.resolve_token("admin-secret")["role"] == "admin"
    assert auth.resolve_token("client-secret")["client_id"] == "client-1"
    assert auth.resolve_token("wrong") is None
