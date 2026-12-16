import pytest
from langchain_core.documents import Document

from retrievers.es_retriever import ESBM25Retriever
from retrievers.hybrid_retriever import HybridRetriever


def test_elasticsearch_scoped_query_filters_before_search():
    query = ESBM25Retriever._scoped_query(
        {"match": {"text": "query"}},
        {
            "owner_id": "owner-1",
            "session_id": "session-1",
            "visibility": "private",
            "source_types": ["long_term_memory"],
        },
    )

    filters = query["bool"]["filter"]
    assert {"term": {"owner_id": "owner-1"}} in filters
    assert {"term": {"visibility": "private"}} in filters
    assert {"terms": {"source_type": ["long_term_memory"]}} in filters
    assert filters[3]["bool"]["minimum_should_match"] == 1


def test_elasticsearch_scoped_query_rejects_incomplete_scope():
    with pytest.raises(ValueError, match="complete private memory scope"):
        ESBM25Retriever._scoped_query({"match": {"text": "query"}}, {})


class FakeVectorStore:
    def __init__(self, documents):
        self.documents = documents
        self.expression = None

    def similarity_search_with_score(self, query, k, expr):
        self.expression = expr
        return [(document, 0.9) for document in self.documents]


class FakeKeywordRetriever:
    def get_documents_with_scores_scoped(self, query, scope, limit):
        return []


def test_hybrid_scoped_retrieval_filters_vector_search_and_rejects_bad_metadata():
    accepted = Document(
        page_content="private memory",
        metadata={
            "memory_id": "memory-1",
            "owner_id": "owner-1",
            "session_id": "session-1",
            "visibility": "private",
            "source_type": "long_term_memory",
        },
    )
    rejected = Document(
        page_content="other user's memory",
        metadata={
            "memory_id": "memory-2",
            "owner_id": "owner-2",
            "session_id": "session-1",
            "visibility": "private",
            "source_type": "long_term_memory",
        },
    )
    vector = FakeVectorStore([accepted, rejected])
    retriever = HybridRetriever(vector, FakeKeywordRetriever())

    result = retriever.retrieve_scoped(
        "query",
        {
            "owner_id": "owner-1",
            "session_id": "session-1",
            "visibility": "private",
            "source_types": ["long_term_memory"],
        },
    )

    assert [item.page_content for item in result] == ["private memory"]
    assert 'owner_id == "owner-1"' in vector.expression
    assert 'visibility == "private"' in vector.expression


def test_hybrid_scoped_retrieval_does_not_fallback_to_unfiltered_vector_search():
    class FailingVectorStore:
        def similarity_search_with_score(self, query, k, expr):
            raise RuntimeError("scoped search unsupported")

    retriever = HybridRetriever(FailingVectorStore(), FakeKeywordRetriever())

    result = retriever.retrieve_scoped(
        "query",
        {
            "owner_id": "owner-1",
            "session_id": "session-1",
            "visibility": "private",
            "source_types": ["long_term_memory"],
        },
    )

    assert result == []


def test_ltm_node_rejects_private_scope_without_owner():
    from pydantic import ValidationError
    from schemas.graph import LTMNode

    with pytest.raises(ValidationError):
        LTMNode(topic="private", conclusion="private", visibility="private")


def test_es_hit_preserves_scope_metadata_from_legacy_nested_metadata():
    from retrievers.es_retriever import ESBM25Retriever

    retriever = object.__new__(ESBM25Retriever)
    document, _ = retriever._parse_hit({
        "_score": 1.0,
        "_source": {
            "text": "private memory",
            "metadata": {
                "owner_id": "owner-1",
                "session_id": "session-1",
                "visibility": "private",
                "source_type": "long_term_memory",
            },
        },
    })

    assert document.metadata["owner_id"] == "owner-1"
    assert document.metadata["visibility"] == "private"


def test_graph_ltm_default_lookup_is_legacy_only_and_private_requires_owner():
    from repositories.neo4j_repository import Neo4jRepository

    assert Neo4jRepository._ltm_scope_filter(None, None, None) == "l.owner_id IS NULL AND l.visibility IS NULL"
    assert Neo4jRepository._ltm_scope_filter(None, "", "private") == "1 = 0"
    private_filter = Neo4jRepository._ltm_scope_filter("owner-1", "", "private")
    assert "l.owner_id = $owner_id" in private_filter
    assert "l.visibility = $visibility" in private_filter


def test_ltm_topic_version_isolated_by_owner_scope():
    from schemas.graph import LTMNode

    first = LTMNode(topic="topic", conclusion="fact", owner_id="owner-1", visibility="private")
    second = LTMNode(topic="topic", conclusion="fact", owner_id="owner-2", visibility="private")

    assert first.topic_version != second.topic_version
