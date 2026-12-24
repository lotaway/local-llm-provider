import json
from typing import Any, Callable, Dict, Optional

import httpx

from infrastructure.external_auth.audit import emit
from infrastructure.external_auth.discovery import parse_www_authenticate
from utils.mcp_protocol import (
    MCPAuthRequiredError,
    MCPProtocolError,
    MCPRemoteError,
    MCPToolExecutionError,
    MCPTransportError,
    validate_arguments,
)


class HttpMCPTransport:
    def __init__(
        self,
        url: str,
        headers_provider: Optional[Callable[[], Dict[str, str]]] = None,
        timeout: float = 30.0,
        max_response_chars: Optional[int] = None,
        session_header: str = "Mcp-Session-Id",
    ) -> None:
        self._url = url
        self._headers_provider = headers_provider or (lambda: {})
        self._client = httpx.Client(timeout=timeout)
        self._max_response_chars = max_response_chars
        self._session_header = session_header
        self._session_id = ""
        self._request_id = 0

    def _headers(self) -> Dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        headers.update(self._headers_provider())
        if self._session_id:
            headers[self._session_header] = self._session_id
        return headers

    def request(
        self,
        method: str,
        params: Optional[Dict[str, Any]] = None,
        timeout=None,
        meta: Optional[Dict[str, Any]] = None,
    ) -> Any:
        options = {"timeout": timeout} if timeout is not None else {}
        if meta is not None:
            params = dict(params or {})
            params["_meta"] = meta
        last_401 = None
        for attempt in range(2):
            response = self._post(method, params, options)
            if response.status_code == 401:
                last_401 = response
                if attempt == 0:
                    self._on_unauthorized(response)
                    continue
                raise self._auth_required(response)
            if response.status_code >= 400:
                raise MCPRemoteError(f"mcp http status {response.status_code}", code=response.status_code)
            self._remember_session(response)
            return self._parse_response(response)
        raise self._auth_required(last_401)

    def _post(self, method: str, params: Optional[Dict[str, Any]], options: Dict[str, Any]) -> httpx.Response:
        payload = {"jsonrpc": "2.0", "id": self._next_id(), "method": method, "params": params or {}}
        return self._client.post(self._url, json=payload, headers=self._headers(), **options)

    def notify(self, method: str, params: Optional[Dict[str, Any]] = None) -> None:
        payload = {"jsonrpc": "2.0", "method": method, "params": params or {}}
        response = self._client.post(self._url, json=payload, headers=self._headers())
        if response.status_code >= 400:
            raise MCPRemoteError(f"mcp notify status {response.status_code}", code=response.status_code)

    def call_tool(
        self,
        tool_spec: Dict[str, Any],
        arguments: Dict[str, Any],
        meta: Optional[Dict[str, Any]] = None,
    ) -> Any:
        schema = tool_spec.get("inputSchema") or tool_spec.get("input_schema") or {}
        validate_arguments(schema, arguments)
        result = self.request("tools/call", {"name": tool_spec["name"], "arguments": arguments}, meta=meta)
        if isinstance(result, dict) and result.get("isError"):
            raise MCPToolExecutionError(str(result.get("content") or result))
        return result

    def close(self) -> None:
        self._client.close()

    def _next_id(self) -> int:
        self._request_id += 1
        return self._request_id

    def _remember_session(self, response: httpx.Response) -> None:
        session = response.headers.get(self._session_header)
        if session:
            self._session_id = session

    def _parse_response(self, response: httpx.Response) -> Any:
        content_type = response.headers.get("content-type", "")
        payload = self._last_event(response.text) if "text/event-stream" in content_type else response.json()
        if not isinstance(payload, dict):
            raise MCPProtocolError("mcp response is not an object")
        if payload.get("error"):
            error = payload["error"]
            raise MCPRemoteError(str(error.get("message") or error), code=error.get("code"))
        return self._truncate(payload.get("result", {}))

    @staticmethod
    def _last_event(text: str) -> Dict[str, Any]:
        frames = [line[5:].strip() for line in text.splitlines() if line.startswith("data:")]
        if not frames:
            raise MCPProtocolError("empty sse response")
        return json.loads(frames[-1])

    def _truncate(self, value: Any) -> Any:
        if self._max_response_chars is None:
            return value
        text = json.dumps(value, ensure_ascii=False)
        if len(text) <= self._max_response_chars:
            return value
        return {"truncated": True, "content": text[: self._max_response_chars]}

    def _on_unauthorized(self, response: httpx.Response) -> None:
        info = parse_www_authenticate(response.headers.get("www-authenticate", ""))
        emit(
            "mcp_unauthorized",
            scheme=info.get("scheme", ""),
            realm=info.get("realm", ""),
            resource_metadata=info.get("resource_metadata", ""),
        )
        refresher = getattr(self._headers_provider, "refresh", None)
        if not callable(refresher):
            return
        try:
            refresher()
        except Exception as error:
            emit("oauth_refresh_failed", error=str(error))

    def _auth_required(self, response: Optional[httpx.Response]) -> MCPAuthRequiredError:
        headers = response.headers if response is not None else {}
        info = parse_www_authenticate(headers.get("www-authenticate", ""))
        provider = getattr(self._headers_provider, "provider", "") or getattr(
            self._headers_provider, "_provider", ""
        )
        scopes = list(getattr(self._headers_provider, "scopes", []) or [])
        redirect_uri = str(getattr(self._headers_provider, "redirect_uri", "") or "")
        emit("mcp_auth_required", provider=str(provider), resource_metadata=info.get("resource_metadata", ""))
        return MCPAuthRequiredError(
            "mcp authorization required",
            provider=str(provider),
            resource_metadata=info.get("resource_metadata", ""),
            scheme=info.get("scheme", ""),
            scopes=scopes,
            redirect_uri=redirect_uri,
        )
