import json
import logging
import os
from datetime import datetime, timezone
from typing import Any

from domain.conversation.memory import MemoryRetrievalScope, SessionMemoryRetriever

logger = logging.getLogger(__name__)


class ScopedMemoryContextService:
    SMALLTALK = frozenset({"hi", "hello", "thanks", "thank you", "ok", "okay", "你好", "谢谢", "好的", "嗯"})
    CONTINUATION_TERMS = ("继续", "之前", "上次", "刚才", "这个", "那个", "接着", "continue", "previous")

    def __init__(
        self, retriever: SessionMemoryRetriever, reranker: Any = None,
        min_relevance_score: float = 0.15, timeout_seconds: float | None = None,
        max_results: int | None = None,
    ):
        if timeout_seconds is None:
            try:
                timeout_seconds = float(os.getenv("MEMORY_RETRIEVAL_TIMEOUT_SECONDS", "1.5"))
            except (TypeError, ValueError):
                timeout_seconds = 1.5
            timeout_seconds = min(max(timeout_seconds, 0.1), 30.0)
        if max_results is None:
            try:
                max_results = int(os.getenv("MEMORY_RETRIEVAL_MAX_RESULTS", "32"))
            except (TypeError, ValueError):
                max_results = 32
            max_results = min(max(max_results, 1), 128)
        if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, (int, float)) or not 0 < timeout_seconds <= 30:
            raise ValueError("memory retrieval timeout must be between 0 and 30 seconds")
        if isinstance(max_results, bool) or not isinstance(max_results, int) or not 1 <= max_results <= 128:
            raise ValueError("memory retrieval result limit must be between 1 and 128")
        self._retriever = retriever
        self._reranker = reranker
        self._min_relevance_score = min_relevance_score
        self._timeout_seconds = timeout_seconds
        self._max_results = max_results

    def retrieve(
        self, query: str, owner_id: str, session_id: str, limit: int = 8,
        task_plan: Any = None, recent_context: Any = None, token_budget: int | None = None,
    ) -> tuple[dict[str, Any], ...]:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("memory retrieval limit must be a positive integer")
        if limit > self._max_results:
            raise ValueError("memory retrieval limit exceeds configured maximum")
        if not self._should_retrieve(query, task_plan, recent_context):
            return ()
        if token_budget is not None:
            if token_budget < 16:
                return ()
            limit = min(limit, max(1, token_budget // 32))
        scope = MemoryRetrievalScope(owner_id=owner_id, session_id=session_id)
        search_query = self._compose_query(query, task_plan, recent_context)
        records = self._retriever.retrieve_scoped(
            search_query, scope, limit * 2, timeout_seconds=self._timeout_seconds
        )
        authorized = self._authorized_records(records, scope)
        relevant = [item for item in authorized if item["score"] >= self._min_relevance_score]
        reranked = self._rerank(search_query, relevant, limit)
        return tuple(reranked[:limit])

    def _should_retrieve(self, query: str, task_plan: Any, recent_context: Any) -> bool:
        normalized = str(query or "").strip().lower()
        if not normalized or normalized in self.SMALLTALK:
            return False
        if task_plan:
            return True
        if len(normalized) >= 12 or len(normalized.split()) >= 3:
            return True
        return bool(recent_context) and any(term in normalized for term in self.CONTINUATION_TERMS)

    @staticmethod
    def _compose_query(query: str, task_plan: Any, recent_context: Any) -> str:
        parts = [str(query).strip()]
        if task_plan:
            plan = task_plan if isinstance(task_plan, str) else json.dumps(task_plan, ensure_ascii=False, default=str)
            parts.append(f"Task plan: {plan[:800]}")
        messages = recent_context if isinstance(recent_context, (list, tuple)) else ()
        history = [
            str(item.get("content", "")).strip()
            for item in messages[-2:]
            if isinstance(item, dict) and item.get("content")
        ]
        if history:
            parts.append("Recent context: " + " ".join(history)[:800])
        return "\n".join(parts)

    def _authorized_records(self, records, scope):
        authorized = []
        for record in records:
            item = self._authorized_record(record, scope)
            if item is not None:
                authorized.append(item)
        return authorized

    @staticmethod
    def _authorized_record(record: dict[str, Any], scope: MemoryRetrievalScope) -> dict[str, Any] | None:
        if not isinstance(record, dict):
            return None
        if record.get("owner_id") != scope.owner_id or record.get("visibility") != "private":
            return None
        if record.get("status", "active") != "active":
            return None
        expires_at = record.get("expires_at")
        if expires_at:
            expires_at = datetime.fromisoformat(expires_at) if isinstance(expires_at, str) else expires_at
            if expires_at.tzinfo is None:
                expires_at = expires_at.replace(tzinfo=timezone.utc)
            if expires_at <= datetime.now(timezone.utc):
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
            "source_chunk_ids": list(record.get("source_chunk_ids") or []),
            "source_message_ids": list(record.get("source_message_ids") or []),
            "content": content,
            "score": float(record.get("score") or 0.0),
        }

    def _rerank(self, query: str, records: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
        if self._reranker is None or len(records) <= limit:
            return records
        try:
            from langchain_core.documents import Document

            documents = [
                Document(page_content=item["content"], metadata={"memory_id": item["memory_id"]})
                for item in records
            ]
            ranked = self._reranker.adaptive_rerank(query, documents, top_k=limit)
            by_id = {item["memory_id"]: item for item in records}
            return [
                by_id[document.metadata["memory_id"]]
                for document in ranked
                if document.metadata.get("memory_id") in by_id
            ]
        except Exception as error:
            logger.warning("Memory reranking failed", extra={"error_type": type(error).__name__})
            return records
