import base64
import hashlib
import os
import secrets
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from infrastructure.external_auth.audit import emit
from infrastructure.external_auth.credentials import CredentialStore
from infrastructure.external_auth.json_store import read_json, write_json
from infrastructure.external_auth.providers import AuthProvider, Token, build_provider

DEFAULT_TTL_SECONDS = 600


def generate_state() -> str:
    return secrets.token_urlsafe(24)


def generate_verifier() -> str:
    return secrets.token_urlsafe(48)


def challenge(verifier: str) -> str:
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    return base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")


class OAuthFlows:
    def __init__(self, store: Optional[CredentialStore] = None) -> None:
        self._store = store or CredentialStore()
        self._path = Path(os.getenv("LLP_AUTH_FLOWS_FILE", ".auth/oauth_flows.json"))

    @staticmethod
    def _provider(name: str, metadata: Optional[Dict[str, Any]] = None):
        provider = build_provider(name)
        if not metadata:
            return provider
        config = dict(provider.config)
        mapping = {
            "authorization_endpoint": "authorize_url",
            "token_endpoint": "token_url",
            "revocation_endpoint": "revoke_url",
            "device_authorization_endpoint": "device_url",
        }
        for src, dst in mapping.items():
            if metadata.get(src):
                config[dst] = metadata[src]
        if metadata.get("resource"):
            config["resource"] = metadata["resource"]
        return AuthProvider(config)

    def start_web(
        self, name: str, redirect_uri: str, scopes: List[str], metadata: Optional[Dict[str, Any]] = None
    ) -> Dict[str, str]:
        state = generate_state()
        verifier = generate_verifier()
        flow = {
            "provider": name,
            "verifier": verifier,
            "redirect_uri": redirect_uri,
            "scopes": list(scopes),
            "created_at": time.time(),
        }
        if metadata:
            flow["metadata"] = metadata
        self._save_state(state, flow)
        url = self._provider(name, metadata).authorize_url(state, challenge(verifier), redirect_uri, scopes)
        emit("oauth_web_started", provider=name, state=state)
        emit("authorization_started", provider=name, kind="web", state=state)
        return {"state": state, "authorize_url": url}

    def complete_web(self, state: str, code: str) -> Dict[str, Any]:
        flow = self._consume_state(state)
        if flow is None:
            raise ValueError("invalid or expired oauth state")
        metadata = flow.get("metadata")
        token = self._provider(flow["provider"], metadata).exchange_code(
            code, flow["verifier"], flow["redirect_uri"]
        )
        self._store_token(flow["provider"], token, flow["scopes"], metadata)
        emit("authorization_completed", provider=flow["provider"], kind="web")
        return token.as_dict()

    def start_device(self, name: str, scopes: List[str]) -> Dict[str, Any]:
        grant = self._provider(name).exchange_device_code(scopes)
        flow = {
            "provider": name,
            "scopes": list(scopes),
            "created_at": time.time(),
            "kind": "device",
        }
        self._save_state(grant.device_code, flow)
        emit("oauth_device_started", provider=name, user_code=grant.user_code)
        emit("authorization_started", provider=name, kind="device", user_code=grant.user_code)
        return {
            "device_code": grant.device_code,
            "user_code": grant.user_code,
            "verification_uri": grant.verification_uri,
            "interval": grant.interval,
        }

    def poll_device(self, device_code: str) -> Optional[Dict[str, Any]]:
        flow = self._read_state(device_code)
        if flow is None:
            raise ValueError("invalid or expired device code")
        token = self._provider(flow["provider"]).poll_device_code(device_code)
        if token is None:
            return None
        self._store_token(flow["provider"], token, flow["scopes"])
        self._delete_state(device_code)
        emit("authorization_completed", provider=flow["provider"], kind="device")
        return token.as_dict()

    def refresh(self, name: str) -> Dict[str, Any]:
        record = self._store.get(name)
        if not record.get("refresh_token"):
            raise ValueError(f"no refresh token for {name}")
        metadata = record.get("oauth_metadata")
        token = self._provider(name, metadata).refresh(Token.from_dict(record))
        self._store_token(name, token, record.get("scopes", []), metadata)
        return token.as_dict()

    def revoke(self, name: str) -> bool:
        record = self._store.get(name)
        if not record.get("access_token"):
            return False
        self._provider(name, record.get("oauth_metadata")).revoke(Token.from_dict(record))
        self._store.delete(name)
        emit("oauth_revoked", provider=name)
        return True

    def installation(
        self, name: str, app_id: str, installation_id: str, private_key: str
    ) -> Dict[str, Any]:
        token = self._provider(name).installation_token(app_id, installation_id, private_key)
        self._store_token(name, token, ["installation"])
        emit("authorization_completed", provider=name, kind="installation")
        return token.as_dict()

    def _store_token(
        self, name: str, token: Token, scopes: List[str], metadata: Optional[Dict[str, Any]] = None
    ) -> None:
        record = token.as_dict()
        record["scopes"] = list(scopes)
        if metadata:
            record["oauth_metadata"] = metadata
        self._store.save(name, record)
        emit("oauth_token_saved", provider=name, scopes=list(scopes))

    def _save_state(self, key: str, flow: Dict[str, Any]) -> None:
        data = read_json(self._path)
        data[key] = flow
        write_json(self._path, data)

    def _read_state(self, key: str) -> Optional[Dict[str, Any]]:
        data = read_json(self._path)
        entry = data.get(key)
        if not entry:
            return None
        if time.time() - float(entry.get("created_at", 0)) > DEFAULT_TTL_SECONDS:
            data.pop(key, None)
            write_json(self._path, data)
            return None
        return entry

    def _consume_state(self, key: str) -> Optional[Dict[str, Any]]:
        entry = self._read_state(key)
        self._delete_state(key)
        return entry

    def _delete_state(self, key: str) -> None:
        data = read_json(self._path)
        data.pop(key, None)
        write_json(self._path, data)
