import os
import time
from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional
from urllib.parse import urlencode

import httpx

TIMEOUT_SECONDS = 10.0


@dataclass
class Token:
    access_token: str
    token_type: str = "Bearer"
    refresh_token: str = ""
    expires_at: float = 0.0
    scope: str = ""

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Token":
        expires_in = float(data.get("expires_in") or 0.0)
        return cls(
            access_token=str(data.get("access_token") or data.get("token") or ""),
            token_type=str(data.get("token_type") or "Bearer"),
            refresh_token=str(data.get("refresh_token") or ""),
            expires_at=float(data.get("expires_at") or 0.0) or time.time() + expires_in,
            scope=str(data.get("scope") or ""),
        )

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def expired(self) -> bool:
        return bool(self.expires_at and time.time() >= self.expires_at)


@dataclass
class DeviceGrant:
    device_code: str
    user_code: str
    verification_uri: str
    interval: int = 5
    expires_in: int = 900

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DeviceGrant":
        return cls(
            device_code=str(data.get("device_code") or ""),
            user_code=str(data.get("user_code") or ""),
            verification_uri=str(data.get("verification_uri") or ""),
            interval=int(data.get("interval") or 5),
            expires_in=int(data.get("expires_in") or 900),
        )


class AuthProvider:
    def __init__(self, config: Dict[str, Any]) -> None:
        self.config = config

    def authorize_url(
        self, state: str, challenge: str, redirect_uri: str, scopes: list
    ) -> str:
        params = {
            "response_type": "code",
            "client_id": self.config.get("client_id", ""),
            "redirect_uri": redirect_uri,
            "scope": " ".join(scopes),
            "state": state,
            "code_challenge": challenge,
            "code_challenge_method": "S256",
        }
        if self.config.get("resource"):
            params["resource"] = self.config["resource"]
        return f"{self.config['authorize_url']}?{urlencode(params)}"

    def _post(
        self, url: str, data: Dict[str, Any], headers: Optional[Dict[str, str]] = None
    ) -> Dict[str, Any]:
        request_headers = {"Accept": "application/json"}
        request_headers.update(headers or {})
        response = httpx.post(url, data=data, headers=request_headers, timeout=TIMEOUT_SECONDS)
        response.raise_for_status()
        return response.json()

    def exchange_code(self, code: str, verifier: str, redirect_uri: str) -> Token:
        data = {
            "grant_type": "authorization_code",
            "code": code,
            "client_id": self.config.get("client_id", ""),
            "client_secret": self.config.get("client_secret", ""),
            "redirect_uri": redirect_uri,
            "code_verifier": verifier,
        }
        if self.config.get("resource"):
            data["resource"] = self.config["resource"]
        payload = self._post(self.config["token_url"], data)
        return Token.from_dict(payload)

    def exchange_device_code(self, scopes: list) -> DeviceGrant:
        payload = self._post(
            self.config["device_url"],
            {
                "client_id": self.config.get("client_id", ""),
                "scope": " ".join(scopes),
            },
        )
        return DeviceGrant.from_dict(payload)

    def poll_device_code(self, device_code: str) -> Optional[Token]:
        response = httpx.post(
            self.config["token_url"],
            data={
                "grant_type": "urn:ietf:params:oauth:grant-type:device_code",
                "device_code": device_code,
                "client_id": self.config.get("client_id", ""),
            },
            headers={"Accept": "application/json"},
            timeout=TIMEOUT_SECONDS,
        )
        if response.status_code == 400 and response.json().get("error") == "authorization_pending":
            return None
        response.raise_for_status()
        return Token.from_dict(response.json())

    def refresh(self, token: Token) -> Token:
        data = {
            "grant_type": "refresh_token",
            "refresh_token": token.refresh_token,
            "client_id": self.config.get("client_id", ""),
            "client_secret": self.config.get("client_secret", ""),
        }
        if self.config.get("resource"):
            data["resource"] = self.config["resource"]
        payload = self._post(self.config["token_url"], data)
        return Token.from_dict(payload)

    def revoke(self, token: Token) -> None:
        self._post(
            self.config["revoke_url"],
            {"token": token.access_token, "token_type_hint": "access_token"},
        )
