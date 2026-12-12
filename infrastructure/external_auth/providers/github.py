import os
import time
from typing import Optional

import httpx

from infrastructure.external_auth.providers.base import (
    TIMEOUT_SECONDS,
    AuthProvider,
    Token,
)


class GitHubProvider(AuthProvider):
    supports_installation = True
    def __init__(self, base_url: Optional[str] = None) -> None:
        base = (base_url or os.getenv("GITHUB_BASE_URL", "https://github.com")).rstrip("/")
        api = "https://api.github.com" if base == "https://github.com" else f"{base}/api/v3"
        client_id = os.getenv("GITHUB_CLIENT_ID", "")
        super().__init__(
            {
                "authorize_url": f"{base}/login/oauth/authorize",
                "token_url": f"{base}/login/oauth/access_token",
                "device_url": f"{base}/login/device/code",
                "revoke_url": f"{api}/applications/{client_id}/token",
                "api_url": api,
                "client_id": client_id,
                "client_secret": os.getenv("GITHUB_CLIENT_SECRET", ""),
            }
        )

    def installation_token(self, app_id: str, installation_id: str, private_key: str) -> Token:
        assertion = self._app_jwt(app_id, private_key)
        url = f"{self.config['api_url']}/app/installations/{installation_id}/access_tokens"
        payload = self._post(
            url,
            {},
            headers={
                "Authorization": f"Bearer {assertion}",
                "Accept": "application/vnd.github+json",
            },
        )
        return Token.from_dict(payload)

    @staticmethod
    def _app_jwt(app_id: str, private_key: str) -> str:
        import jwt

        now = int(time.time())
        claims = {"iat": now - 60, "exp": now + 600, "iss": str(app_id)}
        return jwt.encode(claims, private_key, algorithm="RS256")

    def revoke(self, token: Token) -> None:
        client_id = self.config["client_id"]
        response = httpx.request(
            "DELETE",
            self.config["revoke_url"],
            json={"access_token": token.access_token},
            auth=(client_id, self.config["client_secret"]),
            timeout=TIMEOUT_SECONDS,
        )
        response.raise_for_status()
