from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Sequence

from domain.conversation.message import ConversationMessage, ConversationMessageDraft


@dataclass(frozen=True, slots=True)
class ConversationMessagePage:
    messages: Sequence[ConversationMessage]
    has_more: bool
    next_sequence: int | None


class ConversationMessageRepository(ABC):
    @abstractmethod
    def latest_sequence(self, session_id: str, owner_id: str) -> int:
        ...

    @abstractmethod
    def append(self, draft: ConversationMessageDraft) -> ConversationMessage:
        ...

    @abstractmethod
    def list_messages(
        self,
        session_id: str,
        owner_id: str,
        after_sequence: int | None,
        before_sequence: int | None,
        limit: int,
        visibility: str | None = None,
        direction: str = "asc",
        run_id: str | None = None,
    ) -> ConversationMessagePage:
        ...

    @abstractmethod
    def recent_messages(
        self, session_id: str, owner_id: str, limit: int, visibility: str | None = None
    ) -> tuple[ConversationMessage, ...]:
        ...

    @abstractmethod
    def get_by_idempotency_key(
        self, session_id: str, owner_id: str, idempotency_key: str
    ) -> ConversationMessage | None:
        ...
