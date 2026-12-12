from typing import Any, Dict, List

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

from infrastructure.external_auth.oauth import OAuthFlows
from infrastructure.mcp_transport.headers import AuthHeaders

router = APIRouter(prefix="/auth", tags=["auth"])

PUBLIC_SUFFIXES = ("/callback", "/device", "/device/poll")


class InstallationRequest(BaseModel):
    app_id: str
    installation_id: str
    private_key: str


def is_public_path(path: str) -> bool:
    return path.startswith("/auth/") and path.endswith(PUBLIC_SUFFIXES)


def _flows() -> OAuthFlows:
    return OAuthFlows()


def _scopes(value: str) -> List[str]:
    return [item for item in value.replace(",", " ").split() if item]


def _token_meta(token: Any) -> Dict[str, Any]:
    return {
        "token_type": token.get("token_type", "Bearer"),
        "scope": token.get("scope", ""),
        "expires_at": token.get("expires_at", 0),
        "user_id_string": token.get("user_id_string", ""),
    }


def _callback_html(provider: str, ok: bool, message: str) -> str:
    import html

    title = "Authorization Complete" if ok else "Authorization Failed"
    color = "#1a7f37" if ok else "#b42318"
    safe_provider = html.escape(provider)
    safe_message = html.escape(message)
    return (
        "<!doctype html><html><head><meta charset='utf-8'>"
        f"<title>{title}</title></head><body style='font-family:sans-serif;padding:40px'>"
        f"<h2 style='color:{color}'>{title}</h2>"
        f"<p>Provider: {safe_provider}</p><p>{safe_message}</p>"
        "</body></html>"
    )


@router.get("/{provider}/authorize")
def authorize(provider: str, redirect_uri: str = "", scopes: str = "") -> Any:
    if provider == "figma" and not redirect_uri:
        import os
        from infrastructure.external_auth.providers.figma import DEFAULT_REDIRECT_URI

        redirect_uri = os.getenv("FIGMA_REDIRECT_URI", "").strip() or DEFAULT_REDIRECT_URI
    try:
        return _flows().start_web(provider, redirect_uri, _scopes(scopes))
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))


@router.get("/{provider}/callback")
def callback(provider: str, state: str, code: str, request: Request) -> Any:
    try:
        token = _flows().complete_web(state, code)
    except ValueError as error:
        if "text/html" in request.headers.get("accept", ""):
            return HTMLResponse(_callback_html(provider, False, str(error)), status_code=400)
        raise HTTPException(status_code=400, detail=str(error))
    payload = {"provider": provider, **_token_meta(token)}
    if "text/html" in request.headers.get("accept", ""):
        return HTMLResponse(_callback_html(provider, True, "Authorization completed. You can close this window."))
    return payload


@router.post("/{provider}/device")
def device(provider: str, scopes: str = "") -> Any:
    try:
        return _flows().start_device(provider, _scopes(scopes))
    except ValueError as error:
        if str(error).startswith("unsupported_auth_flow:"):
            return JSONResponse(
                status_code=400,
                content={"error": {"code": "unsupported_auth_flow", "provider": provider, "flow": "device"}},
            )
        raise HTTPException(status_code=400, detail=str(error))


@router.get("/{provider}/device/poll")
def device_poll(provider: str, device_code: str) -> Any:
    try:
        token = _flows().poll_device(device_code)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))
    if token is None:
        return {"status": "pending", "provider": provider}
    return {"status": "complete", "provider": provider, **_token_meta(token)}


@router.post("/{provider}/refresh")
def refresh(provider: str) -> Any:
    try:
        token = _flows().refresh(provider)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))
    return {"provider": provider, **_token_meta(token)}


@router.post("/{provider}/revoke")
def revoke(provider: str) -> Any:
    try:
        revoked = _flows().revoke(provider)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))
    return {"provider": provider, "revoked": revoked}


@router.post("/{provider}/installation")
def installation(provider: str, request: InstallationRequest) -> Any:
    try:
        token = _flows().installation(
            provider, request.app_id, request.installation_id, request.private_key
        )
    except ValueError as error:
        if str(error).startswith("unsupported_auth_flow:"):
            return JSONResponse(
                status_code=400,
                content={"error": {"code": "unsupported_auth_flow", "provider": provider, "flow": "installation"}},
            )
        raise HTTPException(status_code=400, detail=str(error))
    return {"provider": provider, **_token_meta(token)}


@router.get("/{provider}/status")
def status(provider: str) -> Any:
    info = AuthHeaders(provider).token_info()
    return {"provider": provider, **info}
