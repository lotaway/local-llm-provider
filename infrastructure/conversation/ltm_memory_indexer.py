from typing import Any

from schemas.graph import LTMNode


class LtmMemoryIndexer:
    def __init__(self, ltm_index: Any = None, neo4j_repository: Any = None):
        self._ltm_index = ltm_index
        self._neo4j = neo4j_repository

    def delete_scope(self, owner_id: str, session_id: str) -> dict[str, int]:
        if not owner_id or not session_id:
            raise ValueError("owner_id and session_id are required")
        results = {}
        if self._ltm_index is not None:
            results.update(self._ltm_index.delete_scope(owner_id, session_id))
        if self._neo4j is not None:
            results["neo4j"] = self._neo4j.delete_ltm_scope(owner_id, session_id)
        return results

    def delete_memory_ids(self, owner_id: str, memory_ids: list[str]) -> dict[str, int]:
        ids = list(dict.fromkeys(memory_id for memory_id in memory_ids if memory_id))
        if not owner_id or not ids:
            return {"milvus": 0, "elasticsearch": 0, "neo4j": 0}
        results = {}
        if self._ltm_index is not None:
            results.update(self._ltm_index.delete_memory_ids(owner_id, ids))
        if self._neo4j is not None:
            results["neo4j"] = self._neo4j.delete_ltm_memory_ids(owner_id, ids)
        return results

    def index(self, memory: dict) -> None:
        node = LTMNode(
            topic=memory["topic"],
            version=memory["version"],
            conclusion=memory["content"],
            confidence=memory["confidence"],
            sources=[],
            source_message_ids=memory["source_message_ids"],
            owner_id=memory["owner_id"],
            session_id=memory["session_id"],
            visibility=memory["visibility"],
            source_type=memory["source_type"],
            source_id=memory["memory_id"],
            status=memory["status"],
            supersedes_id=memory.get("supersedes_id"),
            importance=memory["importance"],
            expires_at=memory.get("expires_at"),
            permanent=memory.get("permanent", False),
            properties={
                "category": memory["category"],
                "run_id": memory["run_id"],
                "feedback_signal": memory.get("feedback_signal") or {},
            },
        )
        if self._neo4j is not None:
            self._neo4j.save_ltm(node)
            self._link_previous_version(memory, node)
        if self._ltm_index is not None:
            record = node.model_dump()
            self._ltm_index.save_ltm_vector(record)
            self._ltm_index.index_ltm_keywords(record)

    def _link_previous_version(self, memory, node):
        if memory.get("supersedes_id"):
            self._neo4j.create_ltm_version_relation(
                memory["supersedes_id"], node.topic_version,
                ("SUPERSEDED_BY", "SUPERSEDES", "NEXT_VERSION", "PREV_VERSION"),
            )
