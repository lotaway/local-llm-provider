import asyncio
import logging
from typing import Any, Dict, Literal, Optional
from uuid import NAMESPACE_URL, uuid5

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, StrictBool

from domain.conversation.session import SessionStatus
from domain.sensitive_data import redact_persisted_text
from domain.conversation.session_errors import SessionNotFound, SessionStateConflict

router = APIRouter(prefix="/sessions", tags=["agents"])
logger = logging.getLogger(__name__)


class LegalHoldRequest(BaseModel):
    enabled: StrictBool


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


def bind_run_session(
    session_id: Optional[str], identity: Dict[str, Any], idempotency_key: str
) -> str:
    owner_id, owner_type = _session_owner_from_identity(identity)
    service = _session_service()
    if session_id is None:
        session_id = str(uuid5(NAMESPACE_URL, f"agent-session:{owner_id}:{idempotency_key}"))
        try:
            session = service.get(session_id, owner_id)
        except SessionNotFound:
            session = service.create(owner_id, owner_type, session_id)
    else:
        try:
            session = service.get(session_id, owner_id)
        except SessionNotFound as error:
            raise HTTPException(status_code=404, detail="Session not found") from error
        except ValueError as error:
            raise HTTPException(status_code=400, detail=redact_persisted_text(str(error))) from error
    _validate_run_session(session)
    return session_id


def _validate_run_session(session) -> None:
    if session.status is SessionStatus.ARCHIVED:
        raise HTTPException(status_code=409, detail="Archived Session cannot accept a new Run")
    if session.status is SessionStatus.DELETED:
        raise HTTPException(status_code=410, detail="Session is deleted")


@router.post("", status_code=201)
async def create_session(request: Request):
    owner_id, owner_type = _session_owner(request)
    try:
        session = _session_service().create(owner_id, owner_type)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    logger.info("agent_session_created", extra={"session_id": session.session_id})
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



def _message_service():
    from bootstrap.container import get_container

    return get_container().conversation_message_service()


def _readable_session(session_id: str, owner_id: str):
    try:
        session = _session_service().get(session_id, owner_id)
    except SessionNotFound as error:
        raise HTTPException(status_code=404, detail="Session not found") from error
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    if session.status is SessionStatus.DELETED:
        raise HTTPException(status_code=410, detail="Session is deleted")
    return session


def _validate_run_scope(run_id: str, session_id: str, owner_id: str) -> None:
    from interfaces.http.routes.agent_routes import get_manager

    try:
        run = get_manager().get_run(run_id, client_id=owner_id)
    except HTTPException as error:
        if error.status_code in {403, 404}:
            raise HTTPException(status_code=404, detail="Run not found") from error
        raise
    if run.get("session_id") != session_id:
        raise HTTPException(status_code=404, detail="Run not found")


def _validate_run_filter(run_id: str | None) -> None:
    if run_id is not None and (
        not isinstance(run_id, str) or not run_id.strip() or run_id != run_id.strip()
    ):
        raise HTTPException(status_code=400, detail="run_id must be a trimmed non-empty string")


def _message_payload(message) -> Dict[str, Any]:
    return {
        "message_id": message.message_id,
        "session_id": message.session_id,
        "sequence": message.sequence,
        "run_id": message.run_id,
        "role": message.role.value,
        "content": message.content,
        "content_type": message.content_type.value,
        "created_at": message.created_at.isoformat(),
    }

def _history_page(
    session_id: str, owner_id: str, cursor: Optional[int], direction: str,
    limit: int, visibility: str, run_id: Optional[str],
) -> Dict[str, Any]:
    _validate_run_filter(run_id)
    if run_id is not None:
        _validate_run_scope(run_id, session_id, owner_id)
    after_sequence = cursor if direction == "asc" else None
    before_sequence = cursor if direction == "desc" else None
    try:
        page = _message_service().list_messages(
            session_id, owner_id, after_sequence, before_sequence,
            limit, visibility, direction, run_id,
        )
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return _history_payload(page, direction, limit)


def _history_payload(page, direction: str, limit: int) -> Dict[str, Any]:
    return {
        "items": [_message_payload(message) for message in page.messages],
        "has_more": page.has_more,
        "next_cursor": page.next_sequence,
        "direction": direction,
        "limit": limit,
    }


def _debug_owner(request: Request) -> str:
    identity = getattr(getattr(request, "state", None), "client_identity", None)
    if not isinstance(identity, dict) or identity.get("role") != "admin":
        raise HTTPException(status_code=403, detail="Conversation debug access requires admin role")
    return _session_owner_from_identity(identity)[0]


@router.get("/{session_id}/messages")
async def list_session_messages(
    session_id: str,
    request: Request,
    cursor: Optional[int] = None,
    direction: Literal["asc", "desc"] = "asc",
    limit: int = 50,
    run_id: Optional[str] = None,
):
    owner_id, _ = _session_owner(request)
    _readable_session(session_id, owner_id)
    return _history_page(session_id, owner_id, cursor, direction, limit, "user", run_id)


@router.get("/{session_id}/messages/debug")
async def list_session_debug_messages(
    session_id: str,
    request: Request,
    visibility: Literal["internal", "audit"] = "internal",
    cursor: Optional[int] = None,
    direction: Literal["asc", "desc"] = "asc",
    limit: int = 50,
    run_id: Optional[str] = None,
):
    owner_id = _debug_owner(request)
    identity = getattr(getattr(request, "state", None), "client_identity", {})
    from infrastructure.external_auth import audit

    try:
        audit.emit(
            "conversation_debug_access",
            admin_client_id=owner_id,
            admin_token_id=str(identity.get("token_id") or ""),
            session_id=session_id,
            run_id=run_id,
            visibility=visibility,
        )
    except Exception as error:
        logger.error(
            "Failed to audit admin Conversation debug access",
            extra={"error_type": type(error).__name__},
        )
        raise HTTPException(status_code=503, detail="Conversation debug audit is unavailable") from error
    _readable_session(session_id, owner_id)
    return _history_page(session_id, owner_id, cursor, direction, limit, visibility, run_id)


@router.put("/{session_id}/legal-hold")
async def set_session_legal_hold(session_id: str, body: LegalHoldRequest, request: Request):
    identity = getattr(getattr(request, "state", None), "client_identity", {})
    if str(identity.get("role") or "") != "admin":
        raise HTTPException(status_code=403, detail="Admin role is required")
    from infrastructure.external_auth import audit

    try:
        audit.emit(
            "conversation_session_legal_hold_changed",
            admin_client_id=str(identity.get("client_id") or ""),
            admin_token_id=str(identity.get("token_id") or ""),
            session_id=session_id,
            enabled=body.enabled,
        )
    except Exception as error:
        logger.exception(
            "Failed to audit Session legal hold change",
            extra={"error_type": type(error).__name__},
        )
        raise HTTPException(status_code=503, detail="Legal hold audit is unavailable") from error
    try:
        session = _session_service().set_legal_hold(session_id, body.enabled, "admin")
        return {"session_id": session.session_id, "legal_hold": session.legal_hold}
    except SessionNotFound as error:
        raise HTTPException(status_code=404, detail="Session not found") from error
    except RuntimeError as error:
        raise HTTPException(status_code=503, detail="Legal hold update is unavailable") from error


@router.delete("/{session_id}")
async def delete_session(session_id: str, request: Request, response: Response):
    owner_id, _ = _session_owner(request)
    from interfaces.http.routes.agent_routes import (
        _forward_request_to_runtime_worker,
        _manager_for_request,
        _validate_internal_forward_token,
    )

    try:
        manager = _manager_for_request(request)
        _validate_internal_forward_token(request, manager)
        identity = getattr(getattr(request, "state", None), "client_identity", None)
        owner_lookup = getattr(manager, "get_session_runtime_owner_worker", None)
        worker = None
        if callable(owner_lookup):
            worker = await asyncio.to_thread(
                owner_lookup,
                session_id,
                owner_id,
                identity,
                allow_offline=True,
            )
        if worker is not None:
            return await _forward_request_to_runtime_worker(request, worker)
        from infrastructure.external_auth import audit

        try:
            audit.emit(
                "conversation_session_deletion_requested",
                owner_id=owner_id,
                session_id=session_id,
            )
        except Exception as error:
            logger.exception(
                "Failed to audit Session deletion request",
                extra={"error_type": type(error).__name__},
            )
            raise HTTPException(status_code=503, detail="Session deletion audit is unavailable") from error
        result = await manager.delete_session(session_id, owner_id)
        response.status_code = 200 if result.get("status") == "completed" else 202
        return result
    except SessionNotFound as error:
        raise HTTPException(status_code=404, detail="Session not found") from error
    except SessionStateConflict as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except RuntimeError as error:
        raise HTTPException(status_code=503, detail="Session deletion is pending cleanup") from error


@router.get("/{session_id}/deletion")
async def get_session_deletion_status(session_id: str, request: Request):
    owner_id, _ = _session_owner(request)
    from interfaces.http.routes.agent_routes import _manager_for_request

    try:
        return _manager_for_request(request).get_session_deletion_status(session_id, owner_id)
    except SessionNotFound as error:
        raise HTTPException(status_code=404, detail="Session not found") from error
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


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
