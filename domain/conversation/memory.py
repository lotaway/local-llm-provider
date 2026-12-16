from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class MemoryRetrievalScope:
    owner_id: str
    session_id: str
    visibility: str = "private"
    source_types: tuple[str, ...] = ("long_term_memory",)

    def __post_init__(self) -> None:
        if not self.owner_id.strip() or not self.session_id.strip():
            raise ValueError("owner_id and session_id are required")
        if self.visibility != "private":
            raise ValueError("Session memory retrieval only supports private visibility")
        if not self.source_types or any(not item.strip() for item in self.source_types):
            raise ValueError("source_types must contain non-empty values")


class SessionMemoryRetriever(ABC):
    @abstractmethod
    def retrieve_scoped(self, query: str, scope: MemoryRetrievalScope, limit: int, timeout_seconds: float = 1.5) -> list[dict]:
        ...
