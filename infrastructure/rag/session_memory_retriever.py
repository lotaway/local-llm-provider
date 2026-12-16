from typing import Any

from domain.conversation.memory import MemoryRetrievalScope, SessionMemoryRetriever


class LtmIndexSessionMemoryRetriever(SessionMemoryRetriever):
    def __init__(self, ltm_index: Any):
        self._ltm_index = ltm_index

    def retrieve_scoped(self, query: str, scope: MemoryRetrievalScope, limit: int, timeout_seconds: float = 1.5) -> list[dict]:
        return self._ltm_index.retrieve_scoped(
            query,
            owner_id=scope.owner_id,
            session_id=scope.session_id,
            visibility=scope.visibility,
            source_types=list(scope.source_types),
            limit=limit,
            timeout_seconds=timeout_seconds,
        )
