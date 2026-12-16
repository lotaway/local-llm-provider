from abc import ABC, abstractmethod
from typing import Any

from domain.conversation.memory_candidate import ConversationMemoryCandidate


class ConversationMemoryRepository(ABC):
    @abstractmethod
    def save_or_supersede(self, candidate: ConversationMemoryCandidate) -> dict[str, Any]:
        ...

    @abstractmethod
    def invalidate(self, memory_id: str, owner_id: str, reason: str) -> bool:
        ...

    @abstractmethod
    def active_memory_ids(self, owner_id: str, memory_ids: list[str]) -> set[str]:
        ...


class MemoryExtractionJobRepository(ABC):
    @abstractmethod
    def enqueue(self, run_id: str, session_id: str, owner_id: str, run_status: str) -> dict[str, Any]:
        ...

    @abstractmethod
    def claim_next(self) -> dict[str, Any] | None:
        ...

    @abstractmethod
    def complete(self, job_id: str) -> None:
        ...

    @abstractmethod
    def retry(self, job: dict[str, Any], error_type: str) -> None:
        ...


class ConversationMemoryIndexer(ABC):
    @abstractmethod
    def index(self, memory: dict[str, Any]) -> None:
        ...


    @abstractmethod
    def get_by_id(self, memory_id: str, owner_id: str) -> dict[str, Any] | None:
        ...


    @abstractmethod
    def list_active(self, owner_id: str, limit: int = 100) -> list[dict[str, Any]]:
        ...
