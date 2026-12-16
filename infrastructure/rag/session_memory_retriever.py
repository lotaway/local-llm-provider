import logging
from typing import Any

from domain.conversation.memory import MemoryRetrievalScope, SessionMemoryRetriever

logger = logging.getLogger(__name__)


class LtmIndexSessionMemoryRetriever(SessionMemoryRetriever):
    GRAPH_TERMS = frozenset({"graph", "relationship", "relationships", "dependency", "dependencies", "关联", "关系", "依赖", "图谱", "版本"})

    def __init__(self, ltm_index: Any, neo4j_repo: Any = None, memory_repository: Any = None):
        self._ltm_index = ltm_index
        self._neo4j_repo = neo4j_repo
        self._memory_repository = memory_repository

    def retrieve_scoped(self, query: str, scope: MemoryRetrievalScope, limit: int, timeout_seconds: float = 1.5) -> list[dict]:
        records = self._ltm_index.retrieve_scoped(
            query,
            owner_id=scope.owner_id,
            session_id=scope.session_id,
            visibility=scope.visibility,
            source_types=list(scope.source_types),
            limit=limit,
            timeout_seconds=timeout_seconds,
        )
        records = self._merge_graph_records(query, scope, records, limit, timeout_seconds)
        return self._filter_active(records, scope)

    def _filter_active(self, records, scope):
        if self._memory_repository is None:
            return records
        source_ids = [item.get("source_id") for item in records if item.get("source_id")]
        active_ids = self._memory_repository.active_memory_ids(scope.owner_id, source_ids)
        return [item for item in records if item.get("source_id") in active_ids]

    def _merge_graph_records(self, query, scope, records, limit, timeout_seconds):
        if self._neo4j_repo is None or not self._uses_graph(query):
            return records
        try:
            graph_records = self._neo4j_repo.search_ltm_by_conclusion(
                query,
                limit=min(limit, 3),
                owner_id=scope.owner_id,
                session_id=scope.session_id,
                visibility=scope.visibility,
                timeout_seconds=timeout_seconds,
            )
        except Exception as error:
            logger.warning("Scoped graph memory retrieval failed", extra={"error_type": type(error).__name__})
            return records
        return self._merge(records, graph_records)

    @classmethod
    def _uses_graph(cls, query: str) -> bool:
        terms = set(query.lower().split())
        return bool(terms & cls.GRAPH_TERMS) or any(term in query for term in cls.GRAPH_TERMS)

    @staticmethod
    def _merge(index_records, graph_records):
        merged = {item["memory_id"]: dict(item) for item in index_records if item.get("memory_id")}
        for record in graph_records:
            memory_id = record.get("topic_version")
            if not memory_id:
                continue
            item = merged.setdefault(memory_id, {
                "memory_id": memory_id,
                "source_id": record.get("source_id") or memory_id,
                "source_type": record.get("source_type"),
                "owner_id": record.get("owner_id"),
                "session_id": record.get("session_id"),
                "visibility": record.get("visibility"),
                "content": record.get("conclusion", ""),
                "source_chunk_ids": record.get("source_chunk_ids", []),
                "source_message_ids": record.get("source_message_ids", []),
                "score": float(record.get("confidence") or 0.0),
            })
            item["source_chunk_ids"] = list(dict.fromkeys([
                *item.get("source_chunk_ids", []),
                *record.get("source_chunk_ids", []),
            ]))
            item["source_message_ids"] = list(dict.fromkeys([
                *item.get("source_message_ids", []),
                *record.get("source_message_ids", []),
            ]))
        return list(merged.values())
