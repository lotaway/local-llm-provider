from dataclasses import dataclass
from typing import Optional, Callable
import json
import logging
import os
import sys
import httpx
import openai
from fastapi import Request
from providers.provider_base import ModelProvider


class OpenAIProviderConfigError(ValueError):
    pass


class OpenAIProviderRequestError(RuntimeError):
    pass


@dataclass(frozen=True)
class OpenAISettings:
    api_key: str
    base_url: str
    organization: Optional[str] = None
    project: Optional[str] = None
    proxy_url: Optional[str] = None
    timeout: Optional[float] = None


class OpenAIModelProvider(ModelProvider):
    def __init__(
        self,
        settings: OpenAISettings,
        http_client_factory: Optional[Callable[[OpenAISettings], httpx.Client]] = None,
    ):
        self._settings = self._validate_settings(settings)
        self._client_factory = http_client_factory or self._build_http_client
        self._client = None
        self._async_client = None
        self._cached_oauth_token = None

        self._logger = logging.getLogger(__name__)

    def ping(self, model: str):
        return self.chat("Hello, introduce yourself.", model=model)

    def chat(self, message: str, model: str):
        chat = self._get_client().chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": message}],
        )
        return chat.choices[0].message.content

    def list_models(self):
        if not self.is_available():
            return []
        data = self._get_client().models.list()
        return self._extract_model_ids(data)

    def is_available(self) -> bool:
        return self._resolve_api_key().strip() != ""

    async def handle_request(
        self, path: str, request: Request, body_data: dict | None = None
    ):
        if body_data is None:
            body_data = await request.json()
        request_body = self._normalize_body_data(body_data)
        try:
            resp = await self._get_async_client().post(
                path=path,
                body=request_body,
                cast_to=httpx.Response,
                stream=request_body.get("stream", False),
            )
            resp.raise_for_status()
            return resp
        except Exception as exc:
            raise OpenAIProviderRequestError(str(exc)) from exc

    def _build_openai_client(
        self, http_client_factory: Callable[[OpenAISettings], httpx.Client]
    ):
        http_client = http_client_factory(self._settings)
        return openai.OpenAI(
            api_key=self._resolve_api_key(),
            base_url=self._settings.base_url,
            organization=self._settings.organization,
            project=self._settings.project,
            http_client=http_client,
        )

    def _get_client(self):
        if self._client is not None:
            return self._client
        if not self.is_available():
            raise OpenAIProviderConfigError("api_key is required")
        self._client = self._build_openai_client(self._client_factory)
        return self._client

    def _build_http_client(self, settings: OpenAISettings) -> httpx.Client:
        transport = httpx.HTTPTransport(proxy=settings.proxy_url)
        return httpx.Client(transport=transport, timeout=settings.timeout)

    def _build_async_http_client(self, settings: OpenAISettings) -> httpx.AsyncClient:
        transport = httpx.AsyncHTTPTransport(proxy=settings.proxy_url)
        return httpx.AsyncClient(transport=transport, timeout=settings.timeout)

    def _get_async_client(self):
        if self._async_client is not None:
            return self._async_client
        if not self.is_available():
            raise OpenAIProviderConfigError("api_key is required")
        self._async_client = openai.AsyncOpenAI(
            api_key=self._resolve_api_key(),
            base_url=self._settings.base_url,
            organization=self._settings.organization,
            project=self._settings.project,
            http_client=self._build_async_http_client(self._settings),
        )
        return self._async_client

    async def aclose(self):
        sync_client = self._client
        async_client = self._async_client
        self._client = None
        self._async_client = None
        if sync_client is not None:
            sync_client.close()
        if async_client is not None:
            await async_client.close()

    def _validate_settings(self, settings: OpenAISettings) -> OpenAISettings:
        if settings.base_url is None or settings.base_url.strip() == "":
            raise OpenAIProviderConfigError("base_url is required")
        if settings.timeout is not None and settings.timeout <= 0:
            raise OpenAIProviderConfigError("timeout must be positive")
        return settings

    def _resolve_api_key(self) -> str:
        api_key = self._settings.api_key.strip()
        if api_key:
            return api_key
        if self._cached_oauth_token is None:
            self._cached_oauth_token = self._load_opencode_access_token() or ""
        return self._cached_oauth_token

    def _load_opencode_access_token(self) -> Optional[str]:
        auth_path = os.getenv("OPENCODE_AUTH_PATH")
        candidates = []

        if auth_path:
            candidates.append(auth_path)
        else:
            home = os.path.expanduser("~")
            if sys.platform == "darwin":
                candidates.append(
                    os.path.join(
                        home,
                        "Library",
                        "Application Support",
                        "opencode",
                        "auth.json",
                    )
                )
            elif os.name == "nt":
                appdata = os.getenv("APPDATA") or os.getenv("LOCALAPPDATA")
                if appdata:
                    candidates.append(os.path.join(appdata, "opencode", "auth.json"))
                else:
                    candidates.append(
                        os.path.join(
                            home, "AppData", "Roaming", "opencode", "auth.json"
                        )
                    )
            else:
                xdg_data_home = os.getenv("XDG_DATA_HOME")
                if xdg_data_home:
                    candidates.append(
                        os.path.join(xdg_data_home, "opencode", "auth.json")
                    )
                candidates.append(
                    os.path.join(home, ".local", "share", "opencode", "auth.json")
                )

        for path in candidates:
            try:
                if not path or not os.path.exists(path):
                    continue
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                openai_auth = data.get("openai", {}) if isinstance(data, dict) else {}
                access = openai_auth.get("access") or openai_auth.get("access_token")
                if access and isinstance(access, str):
                    self._logger.info("Loaded OpenCode OpenAI auth token")
                    return access.strip()
            except Exception as exc:
                self._logger.warning(f"Failed to read OpenCode auth token: {exc}")
                continue

        return None

    def _extract_model_ids(self, data) -> list[str]:
        models = getattr(data, "data", [])
        return [m.id for m in models if getattr(m, "id", "").strip() != ""]

    def _normalize_body_data(self, body_data: dict | None) -> dict:
        if body_data is None:
            return {}
        if isinstance(body_data, dict):
            return body_data
        raise OpenAIProviderRequestError("request body must be a JSON object")
