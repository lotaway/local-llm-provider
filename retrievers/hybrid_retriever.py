"""Hybrid Retriever - Combines vector and keyword search"""

import json
from typing import List, Any, Optional, Dict
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.callbacks import CallbackManagerForRetrieverRun
import logging

from retrievers.chunk_filter import similarity_search_with_chunk_filter

logger = logging.getLogger(__name__)


class HybridRetriever(BaseRetriever):
    vectorstore: Any
    bm25_retriever: Any
    vector_weight: float = 0.7
    bm25_weight: float = 0.3
    k: int = 5
    feedback_service: Optional[Any] = None
    chunk_id_provider: Optional[Any] = None
    model_config = {"arbitrary_types_allowed": True}

    def __init__(self, vectorstore, bm25_retriever, vector_weight: float = 0.7, bm25_weight: float = 0.3, k: int = 5, feedback_service: Optional[Any] = None, chunk_id_provider: Optional[Any] = None, **kwargs):
        super().__init__(vectorstore=vectorstore, bm25_retriever=bm25_retriever, vector_weight=vector_weight, bm25_weight=bm25_weight, k=k, feedback_service=feedback_service, chunk_id_provider=chunk_id_provider, **kwargs)
        self.feedback_service = feedback_service
        self.chunk_id_provider = chunk_id_provider

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun = None) -> List[Document]:
        chunk_ids = self._graph_chunk_ids(query)
        try: vector_docs = similarity_search_with_chunk_filter(self.vectorstore, query, self.k * 2, chunk_ids)
        except Exception as e:
            logger.error(f"Vector search failed: {e}")
            vector_docs = []

        try:
            if hasattr(self.bm25_retriever, "get_documents_with_scores"): bm25_docs = self.bm25_retriever.get_documents_with_scores(query)
            else: bm25_docs = [(d, 1.0 / (i + 1)) for i, d in enumerate(self.bm25_retriever.get_relevant_documents(query))]
        except Exception as e:
            logger.error(f"BM25 search failed: {e}")
            bm25_docs = []

        v_norm = self._normalize_scores([s for _, s in vector_docs])
        b_norm = self._normalize_scores([s for _, s in bm25_docs])
        doc_scores = {}

        for i, (doc, score) in enumerate(vector_docs):
            doc_scores[self._get_doc_id(doc)] = {"doc": doc, "score": v_norm[i] * self.vector_weight}

        for i, (doc, score) in enumerate(bm25_docs):
            did = self._get_doc_id(doc)
            if did in doc_scores: doc_scores[did]["score"] += b_norm[i] * self.bm25_weight
            else: doc_scores[did] = {"doc": doc, "score": b_norm[i] * self.bm25_weight}

        results = [item["doc"] for item in sorted(doc_scores.values(), key=lambda x: x["score"], reverse=True)[: self.k]]
        if self.feedback_service and results: self._trigger_recall_feedback(results)
        return results


    def retrieve_scoped(self, query: str, scope: Dict[str, Any], limit: int = 5) -> List[Document]:
        owner_id = str(scope.get("owner_id") or "")
        session_id = str(scope.get("session_id") or "")
        source_types = list(scope.get("source_types") or [])
        if not owner_id or not session_id or scope.get("visibility") != "private" or not source_types:
            raise ValueError("A complete private memory scope is required")
        expression = self._scope_expression(owner_id, session_id, source_types)
        vector_docs = self._scoped_vector_search(query, expression, limit)
        keyword_docs = self._scoped_keyword_search(query, scope, limit)
        merged = self._merge_scoped_results(vector_docs, keyword_docs, limit)
        return [doc for doc in merged if self._matches_scope(doc, scope)]

    @staticmethod
    def _scope_expression(owner_id: str, session_id: str, source_types: List[str]) -> str:
        types = ", ".join(json.dumps(item) for item in source_types)
        return f"owner_id == {json.dumps(owner_id)} and visibility == \"private\" and source_type in [{types}] and (session_id == {json.dumps(session_id)} or session_id == \"\")"

    def _scoped_vector_search(self, query: str, expression: str, limit: int):
        try:
            return self.vectorstore.similarity_search_with_score(query, k=limit, expr=expression)
        except Exception as error:
            logger.warning("Scoped vector search unavailable", extra={"error_type": type(error).__name__})
            return []

    def _scoped_keyword_search(self, query: str, scope: Dict[str, Any], limit: int):
        scoped_search = getattr(self.bm25_retriever, "get_documents_with_scores_scoped", None)
        if not callable(scoped_search):
            return []
        try:
            return scoped_search(query, scope, limit)
        except Exception as error:
            logger.warning("Scoped keyword search unavailable", extra={"error_type": type(error).__name__})
            return []

    def _merge_scoped_results(self, vector_docs, keyword_docs, limit):
        merged = {}
        self._add_scoped_scores(merged, vector_docs, self._normalize_scores([score for _, score in vector_docs]), self.vector_weight)
        self._add_scoped_scores(merged, keyword_docs, self._normalize_scores([score for _, score in keyword_docs]), self.bm25_weight)
        return [item["doc"] for item in sorted(merged.values(), key=lambda item: item["score"], reverse=True)[:limit]]

    @staticmethod
    def _add_scoped_scores(merged, documents, scores, weight):
        for index, (document, _) in enumerate(documents):
            key = document.metadata.get("memory_id") or document.metadata.get("chunk_id")
            if not key:
                continue
            if key not in merged:
                merged[key] = {"doc": document, "score": 0.0}
            merged[key]["score"] += scores[index] * weight

    @staticmethod
    def _matches_scope(document, scope):
        metadata = document.metadata or {}
        return metadata.get("owner_id") == scope["owner_id"] and metadata.get("visibility") == "private" and metadata.get("source_type") in scope["source_types"] and metadata.get("session_id") in (None, "", scope["session_id"])

    def _graph_chunk_ids(self, query: str) -> List[str]:
        if self.chunk_id_provider is None:
            return []
        try:
            return self.chunk_id_provider(query) or []
        except Exception as e:
            logger.warning(f"Graph chunk coordination failed: {e}", exc_info=True)
            return []

    def _trigger_recall_feedback(self, docs: List[Document]):
        try:
            chunk_ids = [d.metadata.get("chunk_id") for d in docs if d.metadata.get("chunk_id")]
            if chunk_ids: self.feedback_service.on_recall_batch(chunk_ids)
        except Exception as e: logger.error(f"Failed to trigger recall feedback: {e}")

    def _normalize_scores(self, scores: List[float]) -> List[float]:
        if not scores: return []
        min_s, max_s = min(scores), max(scores)
        return [1.0] * len(scores) if max_s == min_s else [(s - min_s) / (max_s - min_s) for s in scores]

    def _get_doc_id(self, doc: Document) -> str:
        return str(hash(doc.page_content))
