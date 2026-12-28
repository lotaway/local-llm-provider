import os
from uuid import uuid4

import pytest


pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not os.getenv("MOLT_LTM_MILVUS_URI", "").strip()
        or not os.getenv("MOLT_LTM_ELASTICSEARCH_URL", "").strip(),
        reason="MOLT_LTM_MILVUS_URI and MOLT_LTM_ELASTICSEARCH_URL are required",
    ),
]


def test_milvus_and_elasticsearch_delete_scope_conformance():
    try:
        from elasticsearch import Elasticsearch
        from pymilvus import MilvusClient
    except ImportError as error:
        pytest.skip(f"Live LTM clients are unavailable: {type(error).__name__}")

    from infrastructure.rag.ltm_index import MilvusEsLtmIndex

    namespace = uuid4().hex
    collection_name = f"llp_ltm_test_{namespace}"
    index_name = f"llp-ltm-test-{namespace}"
    milvus = MilvusClient(uri=os.environ["MOLT_LTM_MILVUS_URI"])
    es_options = {}
    api_key = os.getenv("MOLT_LTM_ELASTICSEARCH_API_KEY", "").strip()
    username = os.getenv("MOLT_LTM_ELASTICSEARCH_USERNAME", "").strip()
    password = os.getenv("MOLT_LTM_ELASTICSEARCH_PASSWORD", "")
    if api_key:
        es_options["api_key"] = api_key
    elif username:
        es_options["basic_auth"] = (username, password)
    es = Elasticsearch(os.environ["MOLT_LTM_ELASTICSEARCH_URL"], **es_options)

    class Embedding:
        dimension = 8

        def embed(self, text):
            return [0.1] * self.dimension

    index = MilvusEsLtmIndex(
        Embedding(),
        milvus,
        es,
        collection_name,
        index_name,
        30,
    )

    owner_id = f"owner-{namespace}"
    session_id = f"session-{namespace}"
    retained_session_id = f"retained-{namespace}"
    retained_owner_id = f"retained-owner-{namespace}"

    def memory(topic, owner, session):
        return {
            "topic": topic,
            "version": 1,
            "owner_id": owner,
            "session_id": session,
            "visibility": "private",
            "source_type": "long_term_memory",
            "source_id": f"memory-{topic}",
            "conclusion": f"conclusion for {topic}",
            "conditions": [],
            "confidence": 0.9,
            "sources": [],
            "source_chunk_ids": [],
            "source_message_ids": [],
            "status": "active",
            "importance": 0.8,
            "permanent": True,
            "keywords": [topic],
        }

    def milvus_count(owner, session):
        return len(milvus.query(
            collection_name=collection_name,
            filter=f'owner_id == "{owner}" and session_id == "{session}"',
            output_fields=["id"],
            consistency_level="Strong",
        ))

    def elasticsearch_count(owner, session):
        return es.count(
            index=index_name,
            query={
                "bool": {
                    "filter": [
                        {"term": {"owner_id": owner}},
                        {"term": {"session_id": session}},
                        {"term": {"visibility": "private"}},
                        {"term": {"source_type": "long_term_memory"}},
                    ]
                }
            },
        )["count"]

    try:
        index.save_ltm_vector(memory(f"target-{namespace}", owner_id, session_id))
        index.index_ltm_keywords(memory(f"target-{namespace}", owner_id, session_id))
        index.save_ltm_vector(memory(f"other-session-{namespace}", owner_id, retained_session_id))
        index.index_ltm_keywords(memory(f"other-session-{namespace}", owner_id, retained_session_id))
        index.save_ltm_vector(memory(f"other-owner-{namespace}", retained_owner_id, session_id))
        index.index_ltm_keywords(memory(f"other-owner-{namespace}", retained_owner_id, session_id))
        milvus.flush(collection_name=collection_name)
        es.indices.refresh(index=index_name)

        deleted = index.delete_scope(owner_id, session_id)

        assert deleted == {"milvus": 1, "elasticsearch": 1}
        assert milvus_count(owner_id, session_id) == 0
        assert elasticsearch_count(owner_id, session_id) == 0
        assert milvus_count(owner_id, retained_session_id) == 1
        assert elasticsearch_count(owner_id, retained_session_id) == 1
        assert milvus_count(retained_owner_id, session_id) == 1
        assert elasticsearch_count(retained_owner_id, session_id) == 1
    finally:
        if milvus.has_collection(collection_name):
            milvus.drop_collection(collection_name)
        if es.indices.exists(index=index_name):
            es.indices.delete(index=index_name)
        milvus.close()
        es.close()
