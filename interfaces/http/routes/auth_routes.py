from typing import Any, Dict, List

from fastapi import APIRouter, HTTPException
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
    }


@router.get("/{provider}/authorize")
def authorize(provider: str, redirect_uri: str, scopes: str = "") -> Any:
    try:
        return _flows().start_web(provider, redirect_uri, _scopes(scopes))
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))


@router.get("/{provider}/callback")
def callback(provider: str, state: str, code: str) -> Any:
    try:
        token = _flows().complete_web(state, code)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))
    return {"provider": provider, **_token_meta(token)}


@router.post("/{provider}/device")
def device(provider: str, scopes: str = "") -> Any:
    try:
        return _flows().start_device(provider, _scopes(scopes))
    except ValueError as error:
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
        raise HTTPException(status_code=400, detail=str(error))
    return {"provider": provider, **_token_meta(token)}


@router.get("/{provider}/status")
def status(provider: str) -> Any:
    info = AuthHeaders(provider).token_info()
    return {"provider": provider, **info}
