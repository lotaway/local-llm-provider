from infrastructure.conversation.ltm_memory_indexer import LtmMemoryIndexer


class FakeNeo4j:
    def __init__(self):
        self.nodes = []
        self.relations = []

    def save_ltm(self, node):
        self.nodes.append(node)

    def create_ltm_version_relation(self, *args):
        self.relations.append(args)


class FakeLtmIndex:
    def __init__(self):
        self.vectors = []
        self.keywords = []

    def save_ltm_vector(self, record):
        self.vectors.append(record)

    def index_ltm_keywords(self, record):
        self.keywords.append(record)


def memory_record():
    return {
        "memory_id": "memory-2",
        "owner_id": "owner-1",
        "session_id": "",
        "run_id": "run-2",
        "topic": "preference:response_style",
        "category": "preference",
        "content": "以后回答请简洁一些",
        "source_message_ids": ["message-1"],
        "confidence": 0.9,
        "importance": 0.85,
        "visibility": "private",
        "source_type": "long_term_memory",
        "status": "active",
        "version": 2,
        "supersedes_id": "previous-topic-version",
        "expires_at": None,
        "permanent": True,
        "feedback_signal": {"type": "neutral"},
    }


def test_ltm_indexer_updates_graph_and_hybrid_indexes_with_lineage():
    neo4j = FakeNeo4j()
    index = FakeLtmIndex()
    indexer = LtmMemoryIndexer(index, neo4j)

    indexer.index(memory_record())

    assert len(neo4j.nodes) == 1
    assert neo4j.nodes[0].source_message_ids == ["message-1"]
    assert neo4j.nodes[0].status == "active"
    assert neo4j.nodes[0].permanent is True
    assert neo4j.relations[0][0] == "previous-topic-version"
    assert neo4j.relations[0][1] == neo4j.nodes[0].topic_version
    assert len(index.vectors) == 1
    assert len(index.keywords) == 1


def test_ltm_indexer_supports_mongo_only_mode():
    indexer = LtmMemoryIndexer()

    indexer.index(memory_record())
