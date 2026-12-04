from typing import Any, Dict, Optional

from infrastructure.external_auth.credentials import CredentialStore
from infrastructure.external_auth.oauth import OAuthFlows
from infrastructure.external_auth.providers import Token


class AuthHeaders:
    def __init__(
        self,
        provider: str,
        store: Optional[CredentialStore] = None,
        flows: Optional[OAuthFlows] = None,
        scopes: Optional[list] = None,
        redirect_uri: str = "",
    ) -> None:
        self._provider = provider
        self._store = store or CredentialStore()
        self._flows = flows or OAuthFlows(store=self._store)
        self.scopes = list(scopes or [])
        self.redirect_uri = redirect_uri

    def __call__(self) -> Dict[str, str]:
        record = self._store.get(self._provider)
        if record.get("refresh_token") and Token.from_dict(record).expired():
            self.refresh()
            record = self._store.get(self._provider)
        token = str(record.get("access_token") or "")
        return {"Authorization": f"Bearer {token}"} if token else {}

    def refresh(self) -> None:
        self._flows.refresh(self._provider)

    def token_info(self) -> Dict[str, Any]:
        record = dict(self._store.get(self._provider))
        status = self._status(record)
        record.pop("access_token", None)
        record.pop("refresh_token", None)
        record["status"] = status
        return record

    @staticmethod
    def _status(record: Dict[str, Any]) -> str:
        if not record.get("access_token"):
            return "missing"
        if Token.from_dict(record).expired():
            return "expired"
        return "connected"
