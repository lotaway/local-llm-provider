from typing import Any, Dict, Optional

from fastapi import APIRouter, HTTPException, Request

from domain.conversation.session import SessionStatus
from domain.conversation.session_errors import SessionNotFound, SessionStateConflict

router = APIRouter(prefix="/sessions", tags=["agents"])


def _session_service():
    from bootstrap.container import get_container

    return get_container().conversation_session_service()


def _session_owner_from_identity(identity: Dict[str, Any]) -> tuple[str, str]:
    owner_id = str(identity.get("client_id") or identity.get("token_id") or "")
    owner_type = str(identity.get("role") or "")
    if not owner_id or not owner_type:
        raise HTTPException(status_code=401, detail="Authenticated owner identity required")
    return owner_id, owner_type


def _session_owner(request: Request) -> tuple[str, str]:
    identity = getattr(getattr(request, "state", None), "client_identity", None)
    if not isinstance(identity, dict):
        raise HTTPException(status_code=401, detail="Authenticated owner identity required")
    return _session_owner_from_identity(identity)


def _session_payload(session) -> Dict[str, Any]:
    return {
        "session_id": session.session_id,
        "owner_id": session.owner_id,
        "owner_type": session.owner_type,
        "status": session.status.value,
        "created_at": session.created_at.isoformat(),
        "updated_at": session.updated_at.isoformat(),
    }


def bind_run_session(session_id: Optional[str], identity: Dict[str, Any]) -> str:
    owner_id, owner_type = _session_owner_from_identity(identity)
    service = _session_service()
    if session_id is None:
        return service.create(owner_id, owner_type).session_id
    try:
        session = service.get(session_id, owner_id)
    except SessionNotFound as error:
        raise HTTPException(status_code=404, detail="Session not found") from error
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    if session.status is SessionStatus.ARCHIVED:
        raise HTTPException(status_code=409, detail="Archived Session cannot accept a new Run")
    if session.status is SessionStatus.DELETED:
        raise HTTPException(status_code=410, detail="Session is deleted")
    return session_id


@router.post("", status_code=201)
async def create_session(request: Request):
    owner_id, owner_type = _session_owner(request)
    try:
        session = _session_service().create(owner_id, owner_type)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return _session_payload(session)


@router.get("")
async def list_sessions(
    request: Request, limit: int = 50, offset: int = 0, status: Optional[str] = None
):
    owner_id, _ = _session_owner(request)
    try:
        selected_status = SessionStatus(status) if status else None
        sessions = _session_service().list_for_owner(owner_id, limit, offset, selected_status)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return {
        "items": [_session_payload(session) for session in sessions],
        "limit": limit,
        "offset": offset,
    }


@router.get("/{session_id}")
async def get_session(session_id: str, request: Request):
    owner_id, _ = _session_owner(request)
    try:
        session = _session_service().get(session_id, owner_id)
    except SessionNotFound as error:
        raise HTTPException(status_code=404, detail="Session not found") from error
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    if session.status is SessionStatus.DELETED:
        raise HTTPException(status_code=410, detail="Session is deleted")
    return _session_payload(session)


@router.post("/{session_id}/archive")
async def archive_session(session_id: str, request: Request):
    owner_id, _ = _session_owner(request)
    try:
        session = _session_service().archive(session_id, owner_id)
    except SessionNotFound as error:
        raise HTTPException(status_code=404, detail="Session not found") from error
    except SessionStateConflict as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return _session_payload(session)
