import hashlib
import json
from typing import Any, Dict, Optional

from fastapi import HTTPException

from domain.conversation.errors import IdempotencyConflict
from domain.conversation.message import (
    ConversationMessageContentType,
    ConversationMessageDraft,
    ConversationMessageRole,
    ConversationMessageVisibility,
)
from interfaces.http.routes import session_routes


async def create_run_with_conversation(
    request: Any, identity: Dict[str, Any], header_key: Optional[str], manager: Any
) -> Dict[str, Any]:
    key = _resolve_idempotency_key(request.idempotency_key, header_key)
    owner_id, _ = session_routes._session_owner_from_identity(identity)
    content, content_type = _user_content(request)
    fingerprint = _input_fingerprint(request, content, content_type)
    request.idempotency_key = key
    request._idempotency_fingerprint = fingerprint
    request.session_id = session_routes.bind_run_session(request.session_id, identity, key)
    try:
        existing = _existing_run_response(
            request.session_id, owner_id, key, content, content_type, fingerprint, manager
        )
    except IdempotencyConflict as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    if existing is not None:
        return existing
    return await _start_run(
        request, identity, owner_id, key, content, content_type, fingerprint, manager
    )


def _resolve_idempotency_key(body_key: Optional[str], header_key: Optional[str]) -> str:
    if body_key and header_key and body_key != header_key:
        raise HTTPException(status_code=400, detail="Idempotency keys do not match")
    key = body_key or header_key
    if not isinstance(key, str) or not key.strip() or key != key.strip() or len(key) > 128:
        raise HTTPException(status_code=400, detail="A trimmed Idempotency-Key is required")
    return key


def _user_content(request: Any) -> tuple[str, ConversationMessageContentType]:
    if request.query is not None:
        return _serialize_content(request.query)
    for message in reversed(request.messages or []):
        if isinstance(message, dict) and message.get("role") == "user":
            return _serialize_content(message.get("content"))
    raise HTTPException(status_code=400, detail="Run input must contain a user message")


def _serialize_content(content: Any) -> tuple[str, ConversationMessageContentType]:
    if isinstance(content, str):
        if not content.strip():
            raise HTTPException(status_code=400, detail="User message content cannot be empty")
        return content, ConversationMessageContentType.TEXT
    if isinstance(content, (dict, list)):
        serialized = json.dumps(content, ensure_ascii=False, separators=(",", ":"))
        return serialized, ConversationMessageContentType.JSON
    if content is None:
        raise HTTPException(status_code=400, detail="User message content is required")
    return str(content), ConversationMessageContentType.TEXT


def _input_fingerprint(
    request: Any, content: str, content_type: ConversationMessageContentType
) -> str:
    payload = {
        "content": content,
        "content_type": content_type.value,
        "query": request.query,
        "messages": request.messages,
        "start_agent": request.start_agent,
        "context": request.context,
        "client_capabilities": request.client_capabilities,
        "context_policy": {
            "mode": request.context_policy.mode,
            "history_limit": request.context_policy.history_limit,
        },
        "background": request.background,
    }
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)
    return hashlib.sha256(encoded.encode()).hexdigest()


def _draft(
    session_id: str, owner_id: str, key: str, content: str,
    content_type: ConversationMessageContentType, run_id: Optional[str],
) -> ConversationMessageDraft:
    return ConversationMessageDraft(
        session_id=session_id, owner_id=owner_id, role=ConversationMessageRole.USER,
        content=content, content_type=content_type,
        visibility=ConversationMessageVisibility.USER,
        idempotency_key=key, run_id=run_id,
    )


def _message_service():
    return session_routes._message_service()


def _recover_accepted_run(
    session_id: str, owner_id: str, key: str, content: str,
    content_type: ConversationMessageContentType, fingerprint: str,
    service: Any, manager: Any,
) -> Optional[Dict[str, Any]]:
    lookup = getattr(manager, "get_run_by_idempotency_key", None)
    if not callable(lookup):
        return None
    run = lookup(session_id, owner_id, key, fingerprint)
    if run is not None:
        service.append(_draft(session_id, owner_id, key, content, content_type, run["run_id"]))
    return run


def _existing_run_response(
    session_id: str, owner_id: str, key: str, content: str,
    content_type: ConversationMessageContentType, fingerprint: str, manager: Any,
) -> Optional[Dict[str, Any]]:
    service = _message_service()
    existing = service.get_by_idempotency_key(session_id, owner_id, key)
    if existing is None:
        return _recover_accepted_run(
            session_id, owner_id, key, content, content_type, fingerprint, service, manager
        )
    service.append(_draft(session_id, owner_id, key, content, content_type, existing.run_id))
    lookup = getattr(manager, "get_run_by_idempotency_key", None)
    if callable(lookup):
        run = lookup(session_id, owner_id, key, fingerprint)
        if run is not None:
            return run
    return _existing_message_run(existing, manager, owner_id)


def _existing_message_run(existing, manager: Any, owner_id: str) -> Dict[str, Any]:
    if existing.run_id is None:
        raise HTTPException(status_code=409, detail="Idempotent message has no accepted Run")
    try:
        return manager.get_run(existing.run_id, client_id=owner_id)
    except HTTPException as error:
        raise HTTPException(status_code=409, detail="Accepted Run is no longer available") from error


def _append_user_message(
    run_id: str, session_id: str, owner_id: str, key: str,
    content: str, content_type: ConversationMessageContentType,
) -> None:
    message = _message_service().append(
        _draft(session_id, owner_id, key, content, content_type, run_id)
    )
    if message.run_id != run_id:
        raise HTTPException(status_code=409, detail="Idempotent request was already accepted")


def _recover_after_conflict(
    request: Any, owner_id: str, key: str, content: str,
    content_type: ConversationMessageContentType, fingerprint: str, manager: Any,
) -> Optional[Dict[str, Any]]:
    try:
        return _existing_run_response(
            request.session_id, owner_id, key, content, content_type, fingerprint, manager
        )
    except IdempotencyConflict as error:
        raise HTTPException(status_code=409, detail=str(error)) from error


async def _start_run(
    request: Any, identity: Dict[str, Any], owner_id: str, key: str,
    content: str, content_type: ConversationMessageContentType,
    fingerprint: str, manager: Any,
) -> Dict[str, Any]:
    def before_start(run_id: str, session_id: str) -> None:
        _append_user_message(run_id, session_id, owner_id, key, content, content_type)

    try:
        return await manager.start_run(
            request, client_id=owner_id, client_identity=identity,
            before_start=before_start,
        )
    except HTTPException as error:
        if error.status_code != 409:
            raise
        existing = _recover_after_conflict(
            request, owner_id, key, content, content_type, fingerprint, manager
        )
        if existing is not None:
            return existing
        raise
    except IdempotencyConflict as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
