import hashlib
import json
import logging
import re
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

from interfaces.ltm_index_types import ILtmIndexRepository

KEYWORD_PATTERN = re.compile(r"[A-Za-z][A-Za-z0-9_\-]{1,}|[\u4e00-\u9fff]{2,}")
MAX_KEYWORDS = 20


class MilvusEsLtmIndex(ILtmIndexRepository):
    def __init__(
        self,
        embedding_provider,
        milvus_client,
        es_client,
        collection_name: str,
        index_name: str,
        ttl_days: int,
    ):
        self._embedding = embedding_provider
        self._milvus = milvus_client
        self._es = es_client
        self._collection_name = collection_name
        self._index_name = index_name
        self._index_mapping_checked = False
        self._ttl_days = ttl_days

    def save_ltm_vector(self, ltm: Dict[str, Any]) -> str:
        document = self._document(ltm)
        vector = list(self._embedding.embed(self._vector_text(ltm)))
        self._ensure_collection()
        self._milvus.upsert(
            collection_name=self._collection_name,
            data=[
                {
                    "id": document["id"],
                    "vector": vector,
                    "topic": document["topic"],
                    "owner_id": document.get("owner_id") or "",
                    "session_id": document.get("session_id") or "",
                    "visibility": document.get("visibility") or "",
                    "source_type": document.get("source_type") or "",
                    "source_id": document.get("source_id") or "",
                    "status": document.get("status") or "active",
                    "expires_at": document.get("expires_at") or "",
                    "metadata": json.dumps(document),
                }
            ],
        )
        return document["id"]

    def index_ltm_keywords(self, ltm: Dict[str, Any]) -> str:
        document = self._document(ltm)
        self._ensure_index()
        self._es.index(index=self._index_name, id=document["id"], document=document)
        return document["id"]

    def delete_scope(self, owner_id: str, session_id: str) -> dict[str, int]:
        if not owner_id or not session_id:
            raise ValueError("owner_id and session_id are required")
        owner = json.dumps(owner_id)
        session = json.dumps(session_id)
        milvus_deleted = 0
        es_deleted = 0
        if self._milvus.has_collection(self._collection_name):
            result = self._milvus.delete(
                collection_name=self._collection_name,
                filter=(
                    f"owner_id == {owner} and session_id == {session} "
                    "and visibility == \"private\" and source_type == \"long_term_memory\""
                ),
            )
            milvus_deleted = int(result.get("delete_count", 0))
        if self._es.indices.exists(index=self._index_name):
            result = self._es.delete_by_query(
                index=self._index_name,
                query={
                    "bool": {
                        "filter": [
                            {"term": {"owner_id": owner_id}},
                            {"term": {"session_id": session_id}},
                            {"term": {"visibility": "private"}},
                            {"term": {"source_type": "long_term_memory"}},
                        ]
                    }
                },
                conflicts="proceed",
                refresh=True,
                wait_for_completion=True,
            )
            es_deleted = int(result.get("deleted", 0))
        return {"milvus": milvus_deleted, "elasticsearch": es_deleted}

    def delete_memory_ids(self, owner_id: str, memory_ids: List[str]) -> dict[str, int]:
        ids = list(dict.fromkeys(memory_id for memory_id in memory_ids if memory_id))
        if not owner_id or not ids:
            return {"milvus": 0, "elasticsearch": 0}
        milvus_deleted = 0
        es_deleted = 0
        if self._milvus.has_collection(self._collection_name):
            result = self._milvus.delete(
                collection_name=self._collection_name,
                filter=(
                    f"owner_id == {json.dumps(owner_id)} and "
                    f"source_id in {json.dumps(ids)} and visibility == \"private\" "
                    "and source_type == \"long_term_memory\""
                ),
            )
            milvus_deleted = int(result.get("delete_count", 0))
        if self._es.indices.exists(index=self._index_name):
            result = self._es.delete_by_query(
                index=self._index_name,
                query={
                    "bool": {
                        "filter": [
                            {"term": {"owner_id": owner_id}},
                            {"terms": {"source_id": ids}},
                            {"term": {"visibility": "private"}},
                            {"term": {"source_type": "long_term_memory"}},
                        ]
                    }
                },
                conflicts="proceed",
                refresh=True,
                wait_for_completion=True,
            )
            es_deleted = int(result.get("deleted", 0))
        return {"milvus": milvus_deleted, "elasticsearch": es_deleted}

    def nearest_similarity(self, ltm: Dict[str, Any]) -> Optional[float]:
        if not self._milvus.has_collection(self._collection_name):
            return None
        vector = list(self._embedding.embed(self._vector_text(ltm)))
        expression = f'topic == "{self._escape(ltm.get("topic", ""))}"'
        if ltm.get("owner_id") and ltm.get("visibility") == "private":
            owner = self._escape(str(ltm["owner_id"]))
            session = self._escape(str(ltm.get("session_id") or ""))
            expression += f' and owner_id == "{owner}" and visibility == "private" and source_type == "long_term_memory" and (session_id == "{session}" or session_id == "")'
        elif ltm.get("visibility") == "global":
            expression += ' and owner_id == "" and visibility == "global" and session_id == ""'
        elif not ltm.get("owner_id") and not ltm.get("visibility"):
            expression += ' and owner_id == "" and visibility == ""'
        results = self._milvus.search(
            collection_name=self._collection_name,
            data=[vector],
            limit=1,
            filter=expression,
            output_fields=["topic"],
        )
        hits = results[0] if results else []
        return max(0.0, min(1.0, float(hits[0]["distance"]))) if hits else None


    def retrieve_scoped(
        self, query: str, owner_id: str, session_id: str,
        visibility: str = "private", source_types: Optional[List[str]] = None,
        limit: int = 10, timeout_seconds: float = 1.5,
    ) -> List[Dict[str, Any]]:
        source_types = source_types or ["long_term_memory"]
        if not owner_id or not session_id or visibility != "private" or not source_types:
            raise ValueError("A complete private memory scope is required")
        vector_hits = self._vector_memory_hits(
            query, owner_id, session_id, source_types, limit, timeout_seconds
        )
        keyword_hits = self._keyword_memory_hits(
            query, owner_id, session_id, source_types, limit, timeout_seconds
        )
        return self._merge_memory_hits(vector_hits, keyword_hits, limit)

    def _vector_memory_hits(self, query, owner_id, session_id, source_types, limit, timeout_seconds):
        if not self._milvus.has_collection(self._collection_name):
            return []
        try:
            vector = list(self._embedding.embed(query))
            response = self._milvus.search(
                collection_name=self._collection_name,
                data=[vector],
                limit=max(1, min(int(limit), 100)),
                filter=self._scope_expression(owner_id, session_id, source_types),
                output_fields=["topic", "owner_id", "session_id", "visibility", "source_type", "source_id", "metadata"],
                timeout=timeout_seconds,
            )
            return [self._vector_memory_hit(hit) for hit in (response[0] if response else [])]
        except Exception as error:
            logger.warning("Scoped LTM vector retrieval failed", extra={"error_type": type(error).__name__})
            return []

    def _keyword_memory_hits(self, query, owner_id, session_id, source_types, limit, timeout_seconds):
        try:
            response = self._es.search(
                index=self._index_name,
                query=self._scoped_memory_query(query, owner_id, session_id, source_types),
                size=max(1, min(int(limit), 100)),
                request_timeout=timeout_seconds,
            )
            return [self._memory_hit(hit) for hit in response["hits"]["hits"]]
        except Exception as error:
            logger.warning("Scoped LTM keyword retrieval failed", extra={"error_type": type(error).__name__})
            return []

    @staticmethod
    def _scope_expression(owner_id, session_id, source_types):
        owner = json.dumps(owner_id)
        session = json.dumps(session_id)
        types = ", ".join(json.dumps(item) for item in source_types)
        now = json.dumps(datetime.now(timezone.utc).isoformat())
        return (
            f"owner_id == {owner} and visibility == \"private\" "
            f"and status == \"active\" and source_type in [{types}] "
            f"and (expires_at == \"\" or expires_at > {now}) "
            f"and (session_id == {session} or session_id == \"\")"
        )

    @staticmethod
    def _vector_memory_hit(hit):
        entity = hit.get("entity") or hit.get("fields") or {}
        metadata = entity.get("metadata") or {}
        if isinstance(metadata, str):
            try:
                metadata = json.loads(metadata)
            except (TypeError, ValueError):
                metadata = {}
        record = {**metadata, **entity}
        return {
            "memory_id": record.get("id") or hit.get("id"),
            "source_id": record.get("source_id") or record.get("id") or hit.get("id"),
            "source_type": record.get("source_type"),
            "owner_id": record.get("owner_id"),
            "session_id": record.get("session_id"),
            "visibility": record.get("visibility"),
            "content": record.get("conclusion", ""),
            "source_chunk_ids": record.get("source_chunk_ids", []),
            "source_message_ids": record.get("source_message_ids", []),
            "status": record.get("status", "active"),
            "expires_at": record.get("expires_at"),
            "score": float(hit.get("distance") or hit.get("score") or 0.0),
        }

    @staticmethod
    def _normalize_memory_scores(records):
        scores = [float(item.get("score") or 0.0) for item in records]
        if not scores:
            return []
        minimum, maximum = min(scores), max(scores)
        if minimum == maximum:
            return [1.0] * len(scores)
        return [(score - minimum) / (maximum - minimum) for score in scores]

    def _merge_memory_hits(self, vector_hits, keyword_hits, limit):
        merged = {}
        for records, weight in ((vector_hits, 0.65), (keyword_hits, 0.35)):
            normalized = self._normalize_memory_scores(records)
            for index, record in enumerate(records):
                memory_id = record.get("memory_id")
                if not memory_id:
                    continue
                item = merged.setdefault(memory_id, {**record, "score": 0.0})
                item["score"] += normalized[index] * weight
                if not item.get("source_chunk_ids"):
                    item["source_chunk_ids"] = record.get("source_chunk_ids", [])
        return sorted(merged.values(), key=lambda item: item["score"], reverse=True)[:limit]

    @staticmethod
    def _scoped_memory_query(query, owner_id, session_id, source_types):
        return {
            "bool": {
                "must": [{"multi_match": {"query": query, "fields": ["topic^2", "conclusion", "keywords"]}}],
                "filter": [
                    {"term": {"owner_id": owner_id}},
                    {"term": {"visibility": "private"}},
                    {"term": {"status": "active"}},
                    {"terms": {"source_type": source_types}},
                    {"bool": {"should": [
                        {"bool": {"must_not": [{"exists": {"field": "expires_at"}}]}},
                        {"range": {"expires_at": {"gte": "now"}}},
                    ], "minimum_should_match": 1}},
                    {"bool": {"should": [
                        {"term": {"session_id": session_id}},
                        {"term": {"session_id": ""}},
                        {"bool": {"must_not": [{"exists": {"field": "session_id"}}]}},
                    ], "minimum_should_match": 1}},
                ],
            }
        }

    @staticmethod
    def _memory_hit(hit):
        source = hit.get("_source", {})
        return {
            "memory_id": source.get("id") or hit.get("_id"),
            "source_id": source.get("source_id") or hit.get("_id"),
            "source_type": source.get("source_type"),
            "owner_id": source.get("owner_id"),
            "session_id": source.get("session_id"),
            "visibility": source.get("visibility"),
            "content": source.get("conclusion", ""),
            "source_chunk_ids": source.get("source_chunk_ids", []),
            "source_message_ids": source.get("source_message_ids", []),
            "status": source.get("status", "active"),
            "expires_at": source.get("expires_at"),
            "score": float(hit.get("_score") or 0.0),
        }

    def _document(self, ltm: Dict[str, Any]) -> Dict[str, Any]:
        now = self._now()
        return {
            "id": self._document_id(ltm),
            "topic_version": self._document_id(ltm),
            "topic": ltm.get("topic", ""),
            "version": int(ltm.get("version", 1)),
            "owner_id": ltm.get("owner_id"),
            "session_id": ltm.get("session_id") or "",
            "visibility": ltm.get("visibility"),
            "source_type": ltm.get("source_type") or "long_term_memory",
            "source_id": ltm.get("source_id"),
            "conclusion": ltm.get("conclusion", ""),
            "conditions": ltm.get("conditions", []),
            "confidence": float(ltm.get("confidence", 0.0)),
            "sources": ltm.get("sources", []),
            "source_chunk_ids": ltm.get("source_chunk_ids", []),
            "source_message_ids": ltm.get("source_message_ids", []),
            "status": ltm.get("status") or "active",
            "supersedes_id": ltm.get("supersedes_id"),
            "importance": float(ltm.get("importance", 0.5)),
            "permanent": bool(ltm.get("permanent", False)),
            "keywords": self._keywords(ltm),
            "created_at": self._date_value(ltm.get("created_at"), now),
            "updated_at": self._date_value(ltm.get("updated_at"), now),
            "last_reinforced_at": self._date_value(ltm.get("last_reinforced_at"), now),
            "expires_at": self._date_value(ltm.get("expires_at"), None) if ltm.get("permanent") else self._date_value(ltm.get("expires_at"), self._expiry(now)),
            "version_relations": ltm.get("version_relations", {}),
        }

    @staticmethod
    def _date_value(value, fallback):
        if value is None:
            return fallback
        return value.isoformat() if isinstance(value, datetime) else value

    def _document_id(self, ltm: Dict[str, Any]) -> str:
        topic = ltm.get("topic", "")
        version = int(ltm.get("version", 1))
        owner_id = ltm.get("owner_id")
        visibility = ltm.get("visibility")
        if not owner_id and not visibility:
            return f"ltm::{topic}::v{version}"
        scope = "|".join((str(visibility or ""), str(owner_id or ""), str(ltm.get("session_id") or "")))
        scope_id = hashlib.sha256(scope.encode()).hexdigest()[:16]
        return f"{scope_id}::{topic}_v{version}"

    def _vector_text(self, ltm: Dict[str, Any]) -> str:
        return f"{ltm.get('topic', '')} {ltm.get('conclusion', '')}".strip()

    def _keywords(self, ltm: Dict[str, Any]) -> List[str]:
        provided = ltm.get("keywords")
        if provided:
            return list(dict.fromkeys(provided))[:MAX_KEYWORDS]
        corpus = self._vector_text(ltm)
        tokens = (token.lower() for token in KEYWORD_PATTERN.findall(corpus))
        return list(dict.fromkeys(tokens))[:MAX_KEYWORDS]

    def _expiry(self, now: str) -> str:
        return (datetime.fromisoformat(now) + timedelta(days=self._ttl_days)).isoformat()

    def _ensure_collection(self) -> None:
        if self._milvus.has_collection(self._collection_name):
            return
        self._milvus.create_collection(
            collection_name=self._collection_name,
            dimension=self._embedding.dimension,
            primary_field_name="id",
            vector_field_name="vector",
            id_type="string",
            max_length=512,
            auto_id=False,
            enable_dynamic_field=True,
        )

    def _ensure_index(self) -> None:
        if self._es.indices.exists(index=self._index_name):
            if not self._index_mapping_checked:
                update_mapping = getattr(self._es.indices, "put_mapping", None)
                if callable(update_mapping):
                    update_mapping(index=self._index_name, properties=self._mappings()["properties"])
                self._index_mapping_checked = True
            return
        self._es.indices.create(index=self._index_name, mappings=self._mappings())
        self._index_mapping_checked = True

    def _mappings(self) -> Dict[str, Any]:
        return {
            "properties": {
                "topic": {"type": "keyword"},
                "version": {"type": "integer"},
                "owner_id": {"type": "keyword"},
                "session_id": {"type": "keyword"},
                "visibility": {"type": "keyword"},
                "source_type": {"type": "keyword"},
                "source_id": {"type": "keyword"},
                "status": {"type": "keyword"},
                "supersedes_id": {"type": "keyword"},
                "importance": {"type": "double"},
                "permanent": {"type": "boolean"},
                "conclusion": {"type": "text"},
                "conditions": {"type": "keyword"},
                "confidence": {"type": "double"},
                "sources": {"type": "keyword"},
                "source_chunk_ids": {"type": "keyword"},
                "source_message_ids": {"type": "keyword"},
                "keywords": {"type": "keyword"},
                "created_at": {"type": "date"},
                "updated_at": {"type": "date"},
                "last_reinforced_at": {"type": "date"},
                "expires_at": {"type": "date"},
            }
        }

    def _now(self) -> str:
        return datetime.now(timezone.utc).isoformat()

    def _escape(self, value: str) -> str:
        return value.replace("\\", "\\\\").replace('"', '\\"')
