import json
import math
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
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
    owner_id: str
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
        self._validate_types()
        self._validate_content()
        self._validate_timestamp()
        object.__setattr__(self, "metadata", _validated_metadata(self.metadata))
        object.__setattr__(self, "created_at", self.created_at.astimezone(timezone.utc))

    def _validate_identifiers(self) -> None:
        values = (self.message_id, self.session_id, self.owner_id, self.idempotency_key)
        if any(not isinstance(value, str) or not value.strip() or value != value.strip() for value in values):
            raise ValueError("message identifiers must be trimmed non-empty strings")
        if self.run_id is not None and (
            not isinstance(self.run_id, str)
            or not self.run_id.strip()
            or self.run_id != self.run_id.strip()
        ):
            raise ValueError("run_id must be omitted or a trimmed non-empty string")

    def _validate_sequence(self) -> None:
        if isinstance(self.sequence, bool) or not isinstance(self.sequence, int) or self.sequence < 1:
            raise ValueError("sequence must be a positive integer")

    def _validate_types(self) -> None:
        valid = (
            isinstance(self.role, ConversationMessageRole),
            isinstance(self.content_type, ConversationMessageContentType),
            isinstance(self.visibility, ConversationMessageVisibility),
            isinstance(self.status, ConversationMessageStatus),
        )
        if not all(valid):
            raise ValueError("message type fields must use their declared enum")

    def _validate_content(self) -> None:
        if not isinstance(self.content, str) or not self.content:
            raise ValueError("content must be a non-empty string")
        if self.content_type is not ConversationMessageContentType.TEXT:
            _validate_structured_content(self.content)

    def _validate_timestamp(self) -> None:
        if not isinstance(self.created_at, datetime) or self.created_at.utcoffset() is None:
            raise ValueError("created_at must be a timezone-aware datetime")

    def with_status(self, status: ConversationMessageStatus) -> "ConversationMessage":
        if self.status is not ConversationMessageStatus.PENDING:
            raise ValueError("only pending messages can transition")
        if not isinstance(status, ConversationMessageStatus):
            raise ValueError("status must be a ConversationMessageStatus")
        if status not in {ConversationMessageStatus.COMMITTED, ConversationMessageStatus.REJECTED}:
            raise ValueError("pending messages must transition to a terminal status")
        return replace(self, status=status)


@dataclass(frozen=True, slots=True)
class ConversationMessageDraft:
    session_id: str
    owner_id: str
    role: ConversationMessageRole
    content: str
    content_type: ConversationMessageContentType
    visibility: ConversationMessageVisibility
    idempotency_key: str
    run_id: str | None = None
    metadata: Mapping[str, str | int | float | bool | None] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self._validate()
        object.__setattr__(self, "metadata", _validated_metadata(self.metadata))

    def _validate(self) -> None:
        values = (self.session_id, self.owner_id, self.idempotency_key)
        if any(not isinstance(value, str) or not value.strip() or value != value.strip() for value in values):
            raise ValueError("draft identifiers must be trimmed non-empty strings")
        if not isinstance(self.role, ConversationMessageRole):
            raise ValueError("role must use ConversationMessageRole")
        if not isinstance(self.content_type, ConversationMessageContentType):
            raise ValueError("content_type must use ConversationMessageContentType")
        if not isinstance(self.visibility, ConversationMessageVisibility):
            raise ValueError("visibility must use ConversationMessageVisibility")
        if not isinstance(self.content, str) or not self.content:
            raise ValueError("content must be a non-empty string")
        if self.run_id is not None and (
            not isinstance(self.run_id, str) or not self.run_id.strip() or self.run_id != self.run_id.strip()
        ):
            raise ValueError("run_id must be omitted or a trimmed non-empty string")
        if self.content_type is not ConversationMessageContentType.TEXT:
            _validate_structured_content(self.content)

    def to_message(self, sequence: int, message_id: str, created_at: datetime) -> ConversationMessage:
        return ConversationMessage(
            message_id=message_id,
            session_id=self.session_id,
            owner_id=self.owner_id,
            sequence=sequence,
            role=self.role,
            content=self.content,
            content_type=self.content_type,
            visibility=self.visibility,
            status=ConversationMessageStatus.COMMITTED,
            idempotency_key=self.idempotency_key,
            created_at=created_at,
            run_id=self.run_id,
            metadata=self.metadata,
        )


def _validate_structured_content(content: str) -> None:
    try:
        value = json.loads(content)
    except (TypeError, ValueError) as error:
        raise ValueError("structured content must contain valid JSON") from error
    if not isinstance(value, (dict, list)):
        raise ValueError("structured content must be a JSON object or array")


def _validated_metadata(metadata: Mapping) -> Mapping:
    if not isinstance(metadata, Mapping):
        raise ValueError("metadata must be a mapping")
    values = dict(metadata)
    if any(not isinstance(key, str) or not key.strip() for key in values):
        raise ValueError("metadata keys must be non-empty strings")
    if any(not _is_json_scalar(value) for value in values.values()):
        raise ValueError("metadata values must be JSON scalar values")
    return MappingProxyType(values)


def _is_json_scalar(value: object) -> bool:
    if isinstance(value, float):
        return math.isfinite(value)
    return value is None or isinstance(value, (str, int, bool))
