from dataclasses import dataclass
from datetime import datetime
from enum import Enum


class SessionStatus(str, Enum):
    ACTIVE = "active"
    ARCHIVED = "archived"
    DELETED = "deleted"


@dataclass(frozen=True, slots=True)
class ConversationSession:
    session_id: str
    owner_id: str
    owner_type: str
    status: SessionStatus
    created_at: datetime
    updated_at: datetime
    legal_hold: bool = False

    def __post_init__(self) -> None:
        self._validate_identity()
        self._validate_timestamps()

    def _validate_identity(self) -> None:
        values = (self.session_id, self.owner_id, self.owner_type)
        if any(not isinstance(value, str) or not value.strip() for value in values):
            raise ValueError("session identity fields must be non-empty strings")

    def _validate_timestamps(self) -> None:
        if self.created_at.tzinfo is None or self.updated_at.tzinfo is None:
            raise ValueError("session timestamps must be timezone-aware")
        if self.updated_at < self.created_at:
            raise ValueError("updated_at cannot precede created_at")
