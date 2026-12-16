from typing import Any

from domain.conversation.memory import MemoryRetrievalScope, SessionMemoryRetriever


class ScopedMemoryContextService:
    def __init__(self, retriever: SessionMemoryRetriever):
        self._retriever = retriever

    def retrieve(self, query: str, owner_id: str, session_id: str, limit: int = 10) -> tuple[dict[str, Any], ...]:
        scope = MemoryRetrievalScope(owner_id=owner_id, session_id=session_id)
        records = self._retriever.retrieve_scoped(query, scope, limit)
        return tuple(
            item for record in records
            if (item := self._authorized_record(record, scope)) is not None
        )

    @staticmethod
    def _authorized_record(record: dict[str, Any], scope: MemoryRetrievalScope) -> dict[str, Any] | None:
        if not isinstance(record, dict):
            return None
        if record.get("owner_id") != scope.owner_id or record.get("visibility") != "private":
            return None
        if record.get("source_type") not in scope.source_types:
            return None
        if record.get("session_id") not in (None, "", scope.session_id):
            return None
        memory_id = record.get("memory_id") or record.get("source_id")
        content = record.get("content")
        if not isinstance(memory_id, str) or not memory_id.strip():
            return None
        if not isinstance(content, str) or not content.strip():
            return None
        return {
            "memory_id": memory_id,
            "source_id": str(record.get("source_id") or memory_id),
            "source_type": record["source_type"],
            "content": content,
            "score": float(record.get("score") or 0.0),
        }
