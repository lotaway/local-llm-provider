from abc import ABC, abstractmethod
from typing import Sequence

from domain.conversation.summary import SessionSummary


class SessionSummaryRepository(ABC):
    @abstractmethod
    def next_version(self, session_id: str, owner_id: str) -> int:
        ...

    @abstractmethod
    def get_by_idempotency(
        self, session_id: str, owner_id: str, idempotency_key: str
    ) -> SessionSummary | None:
        ...

    @abstractmethod
    def create_version(self, summary: SessionSummary) -> SessionSummary:
        ...

    @abstractmethod
    def get_version(self, summary_id: str, owner_id: str) -> SessionSummary | None:
        ...

    @abstractmethod
    def get_active(
        self, session_id: str, owner_id: str, at_or_before_sequence: int
    ) -> SessionSummary | None:
        ...

    @abstractmethod
    def list_versions(
        self, session_id: str, owner_id: str, limit: int
    ) -> Sequence[SessionSummary]:
        ...

    @abstractmethod
    def compare_and_set_active(
        self, session_id: str, owner_id: str,
        expected_summary_id: str | None, next_summary_id: str,
    ) -> bool:
        ...
