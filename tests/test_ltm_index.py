import json

from infrastructure.rag.ltm_index import MilvusEsLtmIndex


class FakeEmbedding:
    dimension = 3

    def embed(self, text):
        return [0.1, 0.2, 0.3]


class FakeMilvus:
    def __init__(self):
        self.collections = {}
        self.rows = []
        self.search_args = None
        self.search_hits = []
        self.delete_args = None

    def delete(self, **kwargs):
        self.delete_args = kwargs
        return {"delete_count": 2}

    def search(self, **kwargs):
        self.search_args = kwargs
        return [self.search_hits]

    def has_collection(self, name):
        return name in self.collections

    def create_collection(self, collection_name, **kwargs):
        self.collections[collection_name] = kwargs

    def upsert(self, collection_name, data):
        self.rows.extend(data)


class FakeIndices:
    def __init__(self):
        self.created = {}

    def exists(self, index):
        return index in self.created

    def create(self, index, mappings):
        self.created[index] = mappings


class FakeElasticsearch:
    def __init__(self):
        self.indices = FakeIndices()
        self.documents = {}
        self.search_args = None
        self.search_hits = []
        self.delete_args = None

    def delete_by_query(self, **kwargs):
        self.delete_args = kwargs
        return {"deleted": 3}

    def index(self, index, id, document):
        self.documents[id] = document

    def search(self, **kwargs):
        self.search_args = kwargs
        return {"hits": {"hits": self.search_hits}}


def build_index():
    milvus = FakeMilvus()
    es = FakeElasticsearch()
    index = MilvusEsLtmIndex(
        embedding_provider=FakeEmbedding(),
        milvus_client=milvus,
        es_client=es,
        collection_name="ltm_vectors",
        index_name="ltm_keywords",
        ttl_days=30,
    )
    return index, milvus, es


def ltm_record():
    return {
        "topic": "Vector Search",
        "version": 2,
        "conclusion": "Vector Search improves retrieval quality with embeddings.",
        "conditions": ["embedding model available"],
        "confidence": 0.8,
        "sources": ["doc-1"],
        "source_chunk_ids": ["doc-1_chunk_0001"],
        "created_at": "2026-01-01T00:00:00+00:00",
        "updated_at": "2026-01-02T00:00:00+00:00",
    }


class TestMilvusEsLtmIndex:
    def test_vector_contains_explainability_metadata(self):
        index, milvus, _ = build_index()

        document_id = index.save_ltm_vector(ltm_record())

        assert document_id == "ltm::Vector Search::v2"
        assert milvus.collections["ltm_vectors"]["dimension"] == 3
        metadata = json.loads(milvus.rows[0]["metadata"])
        assert metadata["source_chunk_ids"] == ["doc-1_chunk_0001"]
        assert metadata["last_reinforced_at"]
        assert metadata["expires_at"]
        assert metadata["version_relations"] == {}
        assert milvus.rows[0]["owner_id"] == ""
        assert milvus.rows[0]["visibility"] == ""

    def test_keywords_are_indexed_with_tags(self):
        index, _, es = build_index()

        document_id = index.index_ltm_keywords(ltm_record())

        document = es.documents[document_id]
        assert "vector" in document["keywords"]
        assert document["source_chunk_ids"] == ["doc-1_chunk_0001"]
        assert document["version"] == 2


    def test_scoped_ids_are_isolated_by_owner_and_legacy_ids_remain_stable(self):
        index, _, _ = build_index()
        first = {**ltm_record(), "owner_id": "owner-1", "visibility": "private"}
        second = {**ltm_record(), "owner_id": "owner-2", "visibility": "private"}

        assert index._document_id(first) != index._document_id(second)
        assert index._document_id(ltm_record()) == "ltm::Vector Search::v2"
        from schemas.graph import LTMNode
        assert index._document_id(first) == LTMNode(**first).topic_version

    def test_scoped_retrieval_filters_owner_visibility_and_source_type(self):
        index, _, es = build_index()
        es.search_hits = [{
            "_id": "memory-1",
            "_score": 2.5,
            "_source": {
                "id": "memory-1",
                "source_id": "source-1",
                "source_type": "long_term_memory",
                "owner_id": "owner-1",
                "session_id": "session-1",
                "visibility": "private",
                "conclusion": "private conclusion",
            },
        }]

        result = index.retrieve_scoped("question", "owner-1", "session-1")

        filters = es.search_args["query"]["bool"]["filter"]
        assert {"term": {"owner_id": "owner-1"}} in filters
        assert {"term": {"visibility": "private"}} in filters
        assert result[0]["memory_id"] == "memory-1"
        assert result[0]["content"] == "private conclusion"

    def test_scoped_records_include_scope_fields_in_vector_and_keyword_indexes(self):
        index, milvus, es = build_index()
        record = {**ltm_record(), "owner_id": "owner-1", "session_id": "session-1", "visibility": "private"}

        index.save_ltm_vector(record)
        index.index_ltm_keywords(record)

        assert milvus.rows[0]["owner_id"] == "owner-1"
        assert milvus.rows[0]["session_id"] == "session-1"
        assert milvus.rows[0]["visibility"] == "private"
        document = next(iter(es.documents.values()))
        assert document["owner_id"] == "owner-1"
        assert document["source_type"] == "long_term_memory"


    def test_scoped_retrieval_combines_vector_and_keyword_candidates(self):
        index, milvus, es = build_index()
        index.save_ltm_vector({**ltm_record(), "owner_id": "owner-1", "session_id": "session-1", "visibility": "private"})
        milvus.search_hits = [{
            "id": "memory-1",
            "distance": 0.8,
            "entity": {
                "id": "memory-1",
                "owner_id": "owner-1",
                "session_id": "session-1",
                "visibility": "private",
                "source_type": "long_term_memory",
                "source_id": "source-1",
                "conclusion": "private memory",
                "source_chunk_ids": ["chunk-1"],
            },
        }]
        es.search_hits = [{
            "_id": "memory-1",
            "_score": 2.5,
            "_source": {
                "id": "memory-1",
                "source_id": "source-1",
                "source_type": "long_term_memory",
                "owner_id": "owner-1",
                "session_id": "session-1",
                "visibility": "private",
                "conclusion": "private memory",
                "source_chunk_ids": ["chunk-1"],
            },
        }]

        records = index.retrieve_scoped("private memory", "owner-1", "session-1", timeout_seconds=0.7)

        assert len(records) == 1
        assert records[0]["memory_id"] == "memory-1"
        assert records[0]["score"] == 1.0
        assert records[0]["source_chunk_ids"] == ["chunk-1"]
        assert 'owner_id == "owner-1"' in milvus.search_args["filter"]
        assert milvus.search_args["timeout"] == 0.7
        assert es.search_args["request_timeout"] == 0.7


def test_session_scope_deletion_filters_owner_session_and_private_ltm():
    index, milvus, es = build_index()
    milvus.collections["ltm_vectors"] = {}
    es.indices.create(index="ltm_keywords", mappings={})

    result = index.delete_scope("owner-1", "session-1")

    assert result == {"milvus": 2, "elasticsearch": 3}
    assert 'owner_id == "owner-1"' in milvus.delete_args["filter"]
    assert 'session_id == "session-1"' in milvus.delete_args["filter"]
    assert 'visibility == "private"' in milvus.delete_args["filter"]
    assert 'source_type == "long_term_memory"' in milvus.delete_args["filter"]
    filters = es.delete_args["query"]["bool"]["filter"]
    assert {"term": {"owner_id": "owner-1"}} in filters
    assert {"term": {"session_id": "session-1"}} in filters
    assert {"term": {"visibility": "private"}} in filters
    assert {"term": {"source_type": "long_term_memory"}} in filters


def test_memory_id_deletion_filters_owner_and_private_source_records():
    index, milvus, es = build_index()
    milvus.collections["ltm_vectors"] = {}
    es.indices.create(index="ltm_keywords", mappings={})

    result = index.delete_memory_ids("owner-1", ["memory-1", "memory-2"])

    assert result == {"milvus": 2, "elasticsearch": 3}
    assert 'owner_id == "owner-1"' in milvus.delete_args["filter"]
    assert 'source_id in ["memory-1", "memory-2"]' in milvus.delete_args["filter"]
    filters = es.delete_args["query"]["bool"]["filter"]
    assert {"term": {"owner_id": "owner-1"}} in filters
    assert {"terms": {"source_id": ["memory-1", "memory-2"]}} in filters
    assert {"term": {"visibility": "private"}} in filters
