import os
from pathlib import Path
from typing import Any, Dict, Optional

from infrastructure.external_auth.json_store import read_json, write_json

DEFAULT_FILE = ".auth/credentials.json"
PROVIDER_ENV_TOKENS = {
    "github": ("GITHUB_TOKEN", "GITHUB_PAT"),
    "tencent_docs": ("TENCENT_DOCS_TOKEN",),
    "figma": ("FIGMA_TOKEN",),
    "google_docs": ("GOOGLE_DOCS_TOKEN",),
}


class CredentialStore:
    def __init__(self, path: Optional[str] = None) -> None:
        self._path = Path(path or os.getenv("LLP_AUTH_CREDENTIALS_FILE", DEFAULT_FILE))

    def get(self, provider: str) -> Dict[str, Any]:
        providers = read_json(self._path).get("providers", {})
        record = dict(providers.get(provider, {}))
        if record.get("access_token"):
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
        data = read_json(self._path)
        providers = data.setdefault("providers", {})
        providers[provider] = record
        write_json(self._path, data)

    def delete(self, provider: str) -> None:
        data = read_json(self._path)
        providers = data.get("providers", {})
        providers.pop(provider, None)
        write_json(self._path, data)

    def list(self) -> list:
        return sorted(read_json(self._path).get("providers", {}))
