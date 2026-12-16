from dataclasses import dataclass
from types import MappingProxyType
from datetime import datetime
from typing import Any


@dataclass(frozen=True, slots=True)
class ConversationMemoryCandidate:
    owner_id: str
    session_id: str
    run_id: str
    topic: str
    category: str
    content: str
    source_message_ids: tuple[str, ...]
    confidence: float
    importance: float
    idempotency_key: str
    visibility: str = "private"
    expires_at: datetime | None = None
    feedback_signal: dict[str, Any] | None = None
    permanent: bool = False
    created_at: datetime | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "source_message_ids", tuple(dict.fromkeys(self.source_message_ids)))
        object.__setattr__(self, "feedback_signal", MappingProxyType(dict(self.feedback_signal or {})))
        if any(not isinstance(value, str) or not value.strip() for value in (
            self.owner_id, self.run_id, self.topic, self.category,
            self.content, self.idempotency_key,
        )):
            raise ValueError("memory candidate identity and content are required")
        if not self.source_message_ids or any(
            not isinstance(item, str) or not item.strip() or item != item.strip()
            for item in self.source_message_ids
        ):
            raise ValueError("memory candidate requires valid source message IDs")
        if self.visibility != "private":
            raise ValueError("conversation memories must be private")
        if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in (self.confidence, self.importance)):
            raise ValueError("memory confidence and importance must be numeric")
        if not 0.0 <= self.confidence <= 1.0 or not 0.0 <= self.importance <= 1.0:
            raise ValueError("memory confidence and importance must be between zero and one")
        if self.expires_at is not None and self.expires_at.tzinfo is None:
            raise ValueError("memory expiration must be timezone-aware")
        if self.created_at is not None and self.created_at.tzinfo is None:
            raise ValueError("memory created_at must be timezone-aware")
