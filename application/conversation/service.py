import json
import os
from dataclasses import replace

from domain.conversation.message import (
    ConversationMessage,
    ConversationMessageContentType,
    ConversationMessageDraft,
)
from domain.sensitive_data import redact_persisted_data, redact_persisted_text
from domain.conversation.ports import ConversationMessagePage, ConversationMessageRepository


class ConversationMessageService:
    def __init__(
        self,
        repository: ConversationMessageRepository,
        max_content_bytes: int | None = None,
        max_metadata_bytes: int | None = None,
    ):
        self._repository = repository
        self._max_content_bytes = self._configured_limit(
            max_content_bytes, "CONVERSATION_MESSAGE_MAX_BYTES", 65536
        )
        self._max_metadata_bytes = self._configured_limit(
            max_metadata_bytes, "CONVERSATION_METADATA_MAX_BYTES", 16384
        )

    def append(self, draft: ConversationMessageDraft) -> ConversationMessage:
        if not isinstance(draft, ConversationMessageDraft):
            raise ValueError("draft must be a ConversationMessageDraft")
        if len(draft.content.encode("utf-8")) > self._max_content_bytes:
            raise ValueError("conversation_message_size_exceeded")
        metadata_size = len(json.dumps(dict(draft.metadata), ensure_ascii=False, default=str).encode("utf-8"))
        if metadata_size > self._max_metadata_bytes:
            raise ValueError("conversation_metadata_size_exceeded")
        content = draft.content
        if draft.content_type is ConversationMessageContentType.TEXT:
            content = redact_persisted_text(content)
        else:
            content = json.dumps(
                redact_persisted_data(json.loads(content)),
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
        metadata = redact_persisted_data(dict(draft.metadata))
        return self._repository.append(replace(draft, content=content, metadata=metadata))

    def get_by_idempotency_key(
        self, session_id: str, owner_id: str, idempotency_key: str
    ) -> ConversationMessage | None:
        self._validate_identity(session_id, owner_id)
        if (
            not isinstance(idempotency_key, str)
            or not idempotency_key.strip()
            or idempotency_key != idempotency_key.strip()
        ):
            raise ValueError("idempotency_key must be a trimmed non-empty string")
        return self._repository.get_by_idempotency_key(session_id, owner_id, idempotency_key)

    def list_messages(
        self,
        session_id: str,
        owner_id: str,
        after_sequence: int | None = None,
        before_sequence: int | None = None,
        limit: int = 50,
        visibility: str = "user",
        direction: str = "asc",
        run_id: str | None = None,
    ) -> ConversationMessagePage:
        self._validate_query(
            session_id, owner_id, after_sequence, before_sequence,
            limit, visibility, direction, run_id,
        )
        return self._repository.list_messages(
            session_id, owner_id, after_sequence, before_sequence,
            limit, visibility, direction, run_id,
        )

    def recent_messages(
        self, session_id: str, owner_id: str, limit: int = 20
    ) -> tuple[ConversationMessage, ...]:
        self._validate_query(session_id, owner_id, None, None, limit, "user", "asc", None)
        return self._repository.recent_messages(session_id, owner_id, limit, "user")

    def latest_sequence(self, session_id: str, owner_id: str) -> int:
        self._validate_identity(session_id, owner_id)
        return self._repository.latest_sequence(session_id, owner_id)

    def messages_in_range(
        self, session_id: str, owner_id: str, start: int, end: int, limit: int = 100
    ) -> ConversationMessagePage:
        if (
            isinstance(start, bool) or not isinstance(start, int)
            or isinstance(end, bool) or not isinstance(end, int)
            or start < 1 or end < start
        ):
            raise ValueError("sequence range must be positive and ordered")
        return self.list_messages(
            session_id, owner_id, after_sequence=start - 1,
            before_sequence=end + 1, limit=limit,
        )

    @classmethod
    def _validate_query(
        cls,
        session_id: str,
        owner_id: str,
        after_sequence: int | None,
        before_sequence: int | None,
        limit: int,
        visibility: str,
        direction: str,
        run_id: str | None,
    ) -> None:
        cls._validate_identity(session_id, owner_id)
        cls._validate_cursors(after_sequence, before_sequence)
        cls._validate_visibility(visibility)
        cls._validate_direction(direction)
        cls._validate_run_id(run_id)
        cls._validate_limit(limit)

    @staticmethod
    def _configured_limit(value: int | None, name: str, default: int) -> int:
        if value is None:
            try:
                value = int(os.getenv(name, str(default)))
            except (TypeError, ValueError):
                value = default
        if isinstance(value, bool) or not isinstance(value, int) or value < 1024:
            raise ValueError(f"{name} must be at least 1024 bytes")
        return min(value, 16 * 1024 * 1024)

    @staticmethod
    def _validate_identity(session_id: str, owner_id: str) -> None:
        values = (session_id, owner_id)
        if any(not isinstance(value, str) or not value.strip() or value != value.strip() for value in values):
            raise ValueError("session_id and owner_id must be trimmed non-empty strings")

    @staticmethod
    def _validate_cursors(
        after_sequence: int | None, before_sequence: int | None
    ) -> None:
        if after_sequence is not None and (
            isinstance(after_sequence, bool) or not isinstance(after_sequence, int)
            or after_sequence < 0
        ):
            raise ValueError("after_sequence must be a non-negative integer")
        if before_sequence is not None and (
            isinstance(before_sequence, bool) or not isinstance(before_sequence, int)
            or before_sequence < 1
        ):
            raise ValueError("before_sequence must be a positive integer")

    @staticmethod
    def _validate_visibility(visibility: str) -> None:
        if not isinstance(visibility, str) or visibility not in {"user", "internal", "audit"}:
            raise ValueError("visibility is invalid")

    @staticmethod
    def _validate_direction(direction: str) -> None:
        if not isinstance(direction, str) or direction not in {"asc", "desc"}:
            raise ValueError("direction must be asc or desc")

    @staticmethod
    def _validate_run_id(run_id: str | None) -> None:
        if run_id is not None and (
            not isinstance(run_id, str) or not run_id.strip() or run_id != run_id.strip()
        ):
            raise ValueError("run_id must be omitted or a trimmed non-empty string")

    @staticmethod
    def _validate_limit(limit: int) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 100:
            raise ValueError("limit must be between 1 and 100")
