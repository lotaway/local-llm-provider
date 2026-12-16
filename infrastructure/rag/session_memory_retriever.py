from typing import Any

from domain.conversation.memory import MemoryRetrievalScope, SessionMemoryRetriever


class ElasticsearchSessionMemoryRetriever(SessionMemoryRetriever):
    def __init__(self, retriever: Any):
        self._retriever = retriever

    def retrieve_scoped(self, query: str, scope: MemoryRetrievalScope, limit: int) -> list[dict]:
        results = self._retriever.get_documents_with_scores_scoped(
            query,
            {
                "owner_id": scope.owner_id,
                "session_id": scope.session_id,
                "visibility": scope.visibility,
                "source_types": list(scope.source_types),
            },
            limit,
        )
        return [self._record(document, score) for document, score in results]

    @staticmethod
    def _record(document: Any, score: float) -> dict:
        metadata = document.metadata or {}
        return {
            "memory_id": metadata.get("memory_id") or metadata.get("chunk_id"),
            "source_id": metadata.get("source_id") or metadata.get("chunk_id"),
            "source_type": metadata.get("source_type"),
            "owner_id": metadata.get("owner_id"),
            "session_id": metadata.get("session_id"),
            "visibility": metadata.get("visibility"),
            "content": document.page_content,
            "score": score,
        }
