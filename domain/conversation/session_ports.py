from abc import ABC, abstractmethod
from datetime import datetime
from typing import Sequence

from domain.conversation.session import ConversationSession, SessionStatus


class ConversationSessionRepository(ABC):
    @abstractmethod
    def create(self, session: ConversationSession) -> ConversationSession:
        ...

    @abstractmethod
    def get(self, session_id: str, owner_id: str) -> ConversationSession | None:
        ...

    @abstractmethod
    def list_for_owner(
        self, owner_id: str, limit: int, offset: int, status: SessionStatus | None
    ) -> Sequence[ConversationSession]:
        ...

    @abstractmethod
    def update_status(
        self, session_id: str, owner_id: str, expected: SessionStatus,
        status: SessionStatus, updated_at: datetime
    ) -> ConversationSession | None:
        ...
