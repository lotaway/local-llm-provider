import time
import uuid
from typing import Any, Dict, Optional
from urllib.parse import urlsplit

import httpx

from infrastructure.external_auth.credentials import CredentialStore
from infrastructure.external_auth.oauth import OAuthFlows
from infrastructure.external_auth.providers import Token
from infrastructure.external_auth.providers.figma import DEFAULT_REDIRECT_URI, DEFAULT_SCOPES


class FigmaAPIError(Exception):
    def __init__(self, status_code: int, code: str, message: str, headers: Optional[Dict[str, str]] = None):
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.headers = dict(headers or {})


class FigmaAuthRequiredError(Exception):
    def __init__(self):
        super().__init__("Figma authorization required")
        self.context = {
            "provider": "figma",
            "redirect_uri": DEFAULT_REDIRECT_URI,
            "scopes": list(DEFAULT_SCOPES),
        }


class FigmaWriteOutcomeUnknown(Exception):
    def __init__(self, correlation_id: str):
        super().__init__("Figma write outcome is unknown")
        self.correlation_id = correlation_id


class FigmaRestClient:
    base_url = "https://api.figma.com"
    retryable_get_statuses = {429, 500, 502, 503, 504}

    def __init__(
        self,
        store: Optional[CredentialStore] = None,
        flows: Optional[OAuthFlows] = None,
        requester=None,
        sleeper=None,
        max_get_retries: int = 2,
    ):
        self.store = store or CredentialStore()
        self.flows = flows or OAuthFlows(store=self.store)
        self.requester = requester or httpx.request
        self.sleeper = sleeper or time.sleep
        self.max_get_retries = max_get_retries

    def _token(self):
        record = self.store.get("figma")
        return record, Token.from_dict(record)

    @staticmethod
    def _validate_path(path: str) -> None:
        parsed = urlsplit(path)
        if parsed.scheme or parsed.netloc or parsed.query or parsed.fragment or parsed.path != path or not path.startswith(("/v1/", "/v2/")) or ".." in path.split("/"):
            raise ValueError("Figma requests require a fixed relative API path")

    def request(
        self,
        method: str,
        path: str,
        params: Optional[Dict[str, Any]] = None,
        body: Optional[Dict[str, Any]] = None,
        effect: str = "read",
    ) -> Any:
        method = method.upper()
        if method not in {"GET", "POST", "PUT", "PATCH", "DELETE"}:
            raise ValueError("unsupported Figma HTTP method")
        self._validate_path(path)
        if effect not in {"read", "idempotent_write", "non_idempotent_write"}:
            raise ValueError("unsupported Figma operation effect")
        correlation_id = str(uuid.uuid4())
        attempts = 0
        refreshed = False
        while True:
            record, token_data = self._token()
            if token_data.expired() or not record.get("access_token"):
                if refreshed or not token_data.refresh_token:
                    raise FigmaAuthRequiredError()
                refreshed = True
                try:
                    self.flows.refresh("figma")
                except Exception as error:
                    raise FigmaAuthRequiredError() from error
                record, token_data = self._token()
                if token_data.expired():
                    raise FigmaAuthRequiredError()
            token = str(record.get("access_token") or "")
            if not token:
                raise FigmaAuthRequiredError()
            try:
                response = self.requester(
                    method,
                    f"{self.base_url}{path}",
                    params=params or None,
                    json=body if body is not None else None,
                    headers={
                        "Authorization": f"Bearer {token}",
                        "Accept": "application/json",
                        "Content-Type": "application/json",
                    },
                    timeout=30.0,
                )
            except (httpx.TimeoutException, httpx.TransportError) as error:
                if effect == "non_idempotent_write":
                    raise FigmaWriteOutcomeUnknown(correlation_id) from error
                raise FigmaAPIError(0, "transport_error", "Figma request failed before a response was received") from error

            if response.status_code == 401:
                if refreshed:
                    raise FigmaAuthRequiredError()
                refreshed = True
                try:
                    self.flows.refresh("figma")
                except Exception as error:
                    raise FigmaAuthRequiredError() from error
                continue

            if response.status_code in self.retryable_get_statuses and method == "GET" and attempts < self.max_get_retries:
                attempts += 1
                retry_after = response.headers.get("Retry-After")
                delay = min(2 ** attempts, 8)
                if retry_after:
                    try:
                        delay = max(0.0, min(float(retry_after), 30.0))
                    except ValueError:
                        from email.utils import parsedate_to_datetime
                        from datetime import datetime, timezone

                        try:
                            retry_at = parsedate_to_datetime(retry_after)
                            delay = max(0.0, min((retry_at - datetime.now(timezone.utc)).total_seconds(), 30.0))
                        except (TypeError, ValueError, OverflowError):
                            delay = min(2 ** attempts, 8)
                self.sleeper(delay)
                continue

            headers = {
                key: str(response.headers[key])
                for key in ("Retry-After", "X-Figma-Upgrade-Link", "X-Figma-Plan-Tier", "X-Figma-Rate-Limit-Type")
                if key in response.headers
            }
            if response.status_code == 403:
                message = ""
                try:
                    payload = response.json()
                    message = str(payload.get("message") or payload.get("error") or "")
                except Exception:
                    message = ""
                plan_signal = "plan" in message.lower() and any(word in message.lower() for word in ("upgrade", "tier", "subscription"))
                plan_restricted = bool(headers.get("X-Figma-Plan-Tier") and headers.get("X-Figma-Upgrade-Link")) or plan_signal
                code = "plan_restricted" if plan_restricted else "forbidden"
                raise FigmaAPIError(403, code, "Figma access forbidden", headers)
            if response.status_code >= 500 and effect == "non_idempotent_write":
                raise FigmaWriteOutcomeUnknown(correlation_id)
            if response.status_code >= 400:
                raise FigmaAPIError(response.status_code, "figma_api_error", "Figma API request failed", headers)
            if response.status_code == 204 or not response.content:
                return {}
            return response.json()
