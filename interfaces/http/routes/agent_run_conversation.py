import json
import logging
from typing import Any, Dict, Optional, Tuple

from domain.conversation.message import (
    ConversationMessageContentType,
    ConversationMessageDraft,
    ConversationMessageRole,
    ConversationMessageVisibility,
)
from interfaces.http.routes import session_routes
from domain.sensitive_data import redact_persisted_data, redact_persisted_text

logger = logging.getLogger(__name__)


class AgentRunConversationMixin:
    def _enqueue_memory_extraction_if_available(self, record: Dict[str, Any]) -> None:
        enqueue = getattr(self, "_enqueue_memory_extraction", None)
        if callable(enqueue):
            try:
                enqueue(record)
            except Exception as error:
                logger.error(
                    "Failed to enqueue post-Run memory extraction",
                    extra={"error_type": type(error).__name__},
                )

    def _persist_final_message(self, record: Dict[str, Any]) -> bool:
        if record.get("final_message_id"):
            record["final_message_pending"] = False
            self._enqueue_memory_extraction_if_available(record)
            return True
        state = self._final_state(record)
        if not isinstance(state, dict):
            return True
        successful = self._is_successful_final_state(state)
        pending = bool(record.get("final_message_pending"))
        if pending:
            if self._reconcile_existing_final_message(record):
                record["final_message_pending"] = False
                return True
            if not successful:
                return True
        elif not successful:
            if state.get("status") == "failed" and self._reconcile_existing_final_message(record):
                return True
            return True
        elif self._reconcile_existing_final_message(record):
            return True
        content, content_type = self._serialize_final_result(state.get("final_result"))
        if content is None:
            return True
        record["final_message_pending"] = True
        save_store = getattr(self, "_save_store", None)
        if getattr(self, "store_enabled", False) and callable(save_store) and not save_store():
            return False
        persisted = self._append_final_message(record, content, content_type)
        if persisted:
            record["final_message_pending"] = False
        return persisted

    def _reconcile_existing_final_message(self, record: Dict[str, Any]) -> bool:
        owner_id = str(record.get("client_id") or "")
        run_id = str(record.get("run_id") or "")
        session_id = str(record.get("session_id") or "")
        if not owner_id or not run_id or not session_id:
            return False
        try:
            service = session_routes._message_service()
            lookup = getattr(service, "get_by_idempotency_key", None)
            if not callable(lookup):
                return False
            message = lookup(
                session_id,
                owner_id,
                f"run:{run_id}:assistant:final:v1",
            )
        except Exception as error:
            logger.error(
                "Failed to reconcile final Conversation message",
                extra={"error_type": type(error).__name__},
            )
            return False
        if message is None:
            return False
        record["final_message_id"] = message.message_id
        self._enqueue_memory_extraction_if_available(record)
        return True

    @staticmethod
    def _final_state(record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        runtime = record.get("runtime")
        if runtime is not None:
            return runtime.get_state().to_dict()
        state = record.get("runtime_state")
        return state if isinstance(state, dict) else None

    @staticmethod
    def _is_successful_final_state(state: Optional[Dict[str, Any]]) -> bool:
        return isinstance(state, dict) and state.get("status") == "completed"

    @staticmethod
    def _serialize_final_result(result: Any) -> Tuple[Optional[str], ConversationMessageContentType]:
        if isinstance(result, str):
            value = redact_persisted_text(result)
            return (value, ConversationMessageContentType.TEXT) if value.strip() else (None, ConversationMessageContentType.TEXT)
        if isinstance(result, (dict, list, int, float, bool)):
            value = redact_persisted_data(result)
            return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")), ConversationMessageContentType.JSON
        return None, ConversationMessageContentType.TEXT

    def _append_final_message(
        self, record: Dict[str, Any], content: str, content_type: ConversationMessageContentType
    ) -> bool:
        owner_id = str(record.get("client_id") or "")
        if not owner_id:
            logger.error("Cannot persist final message without a Run owner")
            return False
        draft = self._final_message_draft(record, owner_id, content, content_type)
        try:
            message = session_routes._message_service().append(draft)
        except Exception as error:
            logger.error(
                "Failed to persist final Conversation message",
                extra={"error_type": type(error).__name__},
            )
            return self._reconcile_existing_final_message(record)
        record["final_message_id"] = message.message_id
        self._enqueue_memory_extraction_if_available(record)
        return True

    @staticmethod
    def _final_message_draft(
        record: Dict[str, Any], owner_id: str, content: str,
        content_type: ConversationMessageContentType,
    ) -> ConversationMessageDraft:
        return ConversationMessageDraft(
            session_id=record["session_id"], owner_id=owner_id,
            role=ConversationMessageRole.ASSISTANT, content=content,
            content_type=content_type, visibility=ConversationMessageVisibility.USER,
            idempotency_key=f"run:{record['run_id']}:assistant:final:v1",
            run_id=record["run_id"],
        )
