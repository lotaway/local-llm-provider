import math
from dataclasses import dataclass, field, replace
from datetime import datetime
from enum import Enum
from types import MappingProxyType
from typing import Mapping


class ConversationMessageRole(str, Enum):
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"
    SYSTEM_EVENT = "system_event"


class ConversationMessageContentType(str, Enum):
    TEXT = "text"
    JSON = "json"
    MULTIMODAL_REFERENCE = "multimodal_reference"


class ConversationMessageVisibility(str, Enum):
    USER = "user"
    INTERNAL = "internal"
    AUDIT = "audit"


class ConversationMessageStatus(str, Enum):
    PENDING = "pending"
    COMMITTED = "committed"
    REJECTED = "rejected"


@dataclass(frozen=True, slots=True)
class ConversationMessage:
    message_id: str
    session_id: str
    sequence: int
    role: ConversationMessageRole
    content: str
    content_type: ConversationMessageContentType
    visibility: ConversationMessageVisibility
    status: ConversationMessageStatus
    idempotency_key: str
    created_at: datetime
    run_id: str | None = None
    metadata: Mapping[str, str | int | float | bool | None] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self._validate_identifiers()
        self._validate_sequence()
        self._validate_content()
        self._validate_types()
        self._validate_timestamp()
        object.__setattr__(self, "metadata", self._validated_metadata())

    def _validate_identifiers(self) -> None:
        values = (self.message_id, self.session_id, self.idempotency_key)
        if any(not isinstance(value, str) or not value.strip() for value in values):
            raise ValueError("message identifiers must be non-empty strings")
        if self.run_id is not None and not self.run_id.strip():
            raise ValueError("run_id must be omitted or non-empty")

    def _validate_sequence(self) -> None:
        if isinstance(self.sequence, bool) or not isinstance(self.sequence, int) or self.sequence < 1:
            raise ValueError("sequence must be a positive integer")

    def _validate_content(self) -> None:
        if not isinstance(self.content, str) or not self.content:
            raise ValueError("content must be a non-empty string")

    def _validate_types(self) -> None:
        values = (self.role, self.content_type, self.visibility, self.status)
        if not all(isinstance(value, Enum) for value in values):
            raise ValueError("message type fields must use their declared enum")

    def _validate_timestamp(self) -> None:
        if not isinstance(self.created_at, datetime) or self.created_at.tzinfo is None:
            raise ValueError("created_at must be a timezone-aware datetime")

    def _validated_metadata(self) -> Mapping[str, str | int | float | bool | None]:
        metadata = dict(self.metadata)
        if any(not isinstance(key, str) or not key.strip() for key in metadata):
            raise ValueError("metadata keys must be non-empty strings")
        if any(not self._is_json_scalar(value) for value in metadata.values()):
            raise ValueError("metadata values must be JSON scalar values")
        return MappingProxyType(metadata)

    @staticmethod
    def _is_json_scalar(value: object) -> bool:
        if isinstance(value, float):
            return math.isfinite(value)
        return value is None or isinstance(value, (str, int, bool))

    def with_status(self, status: ConversationMessageStatus) -> "ConversationMessage":
        if not isinstance(status, ConversationMessageStatus):
            raise ValueError("status must be a ConversationMessageStatus")
        return replace(self, status=status)
