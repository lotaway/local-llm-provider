import json
import os
from pathlib import Path
from typing import Any, Dict, Optional

from cryptography.fernet import Fernet, InvalidToken

from infrastructure.external_auth.json_store import read_json, write_json

DEFAULT_FILE = ".auth/credentials.json"
ENCRYPTED_FORMAT = "llp-credential-store"
PROVIDER_ENV_TOKENS = {
    "github": ("GITHUB_TOKEN", "GITHUB_PAT"),
    "tencent_docs": ("TENCENT_DOCS_TOKEN",),
    "google_docs": ("GOOGLE_DOCS_TOKEN",),
}


class CredentialEncryptionRequired(RuntimeError):
    pass


class CredentialStore:
    def __init__(self, path: Optional[str] = None) -> None:
        self._path = Path(path or os.getenv("LLP_AUTH_CREDENTIALS_FILE", DEFAULT_FILE))

    def get(self, provider: str) -> Dict[str, Any]:
        try:
            providers = self._read_data().get("providers", {})
        except CredentialEncryptionRequired:
            environment = self._from_env(provider)
            if environment:
                return environment
            raise
        record = dict(providers.get(provider, {}))
        if record.get("access_token") or record.get("refresh_token"):
            return record
        return self._from_env(provider)

    def _from_env(self, provider: str) -> Dict[str, Any]:
        for name in PROVIDER_ENV_TOKENS.get(provider, ()):
            token = os.getenv(name, "").strip()
            if token:
                return {"access_token": token, "token_type": "Bearer", "source": "env"}
        return {}

    def access_token(self, provider: str) -> str:
        return str(self.get(provider).get("access_token") or "")

    def save(self, provider: str, record: Dict[str, Any]) -> None:
        data = self._read_data()
        providers = data.setdefault("providers", {})
        providers[provider] = record
        self._write_data(data)

    def delete(self, provider: str) -> None:
        if not self._path.is_file():
            return
        data = self._read_data()
        providers = data.get("providers", {})
        if provider in providers:
            providers.pop(provider, None)
            self._write_data(data)

    def list(self) -> list:
        return sorted(self._read_data().get("providers", {}))

    def _read_data(self) -> Dict[str, Any]:
        stored = read_json(self._path)
        if not stored:
            return {}
        if stored.get("format") == ENCRYPTED_FORMAT:
            fernet = self._fernet()
            try:
                decrypted = fernet.decrypt(str(stored.get("ciphertext") or "").encode())
                data = json.loads(decrypted.decode("utf-8"))
            except (InvalidToken, UnicodeDecodeError, ValueError) as error:
                raise RuntimeError("Credential store cannot be decrypted with LLP_AUTH_ENCRYPTION_KEY") from error
            if not isinstance(data, dict):
                raise RuntimeError("Encrypted credential store payload is invalid")
            return data
        if "providers" in stored:
            self._write_data(stored)
            return stored
        return {}

    def _write_data(self, data: Dict[str, Any]) -> None:
        ciphertext = self._fernet().encrypt(
            json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).decode("ascii")
        write_json(
            self._path,
            {"format": ENCRYPTED_FORMAT, "version": 1, "ciphertext": ciphertext},
        )

    @staticmethod
    def _fernet() -> Fernet:
        key = os.getenv("LLP_AUTH_ENCRYPTION_KEY", "").strip()
        if not key:
            raise CredentialEncryptionRequired(
                "LLP_AUTH_ENCRYPTION_KEY is required to persist OAuth credentials"
            )
        try:
            return Fernet(key.encode("ascii"))
        except (ValueError, UnicodeEncodeError) as error:
            raise CredentialEncryptionRequired("LLP_AUTH_ENCRYPTION_KEY is invalid") from error
