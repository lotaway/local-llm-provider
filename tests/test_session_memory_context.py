from types import SimpleNamespace

from application.conversation.memory_context import ScopedMemoryContextService
from application.conversation.session_context import ConversationSessionContextService
from domain.conversation.memory import MemoryRetrievalScope


class FakeRetriever:
    def __init__(self, records):
        self.records = records
        self.scope = None

    def retrieve_scoped(self, query, scope, limit, timeout_seconds=1.5):
        self.scope = (query, scope, limit, timeout_seconds)
        return self.records


class FakeMessages:
    def latest_sequence(self, session_id, owner_id):
        return 1

    def list_messages(self, *args):
        return SimpleNamespace(messages=(), has_more=False)


class FakeTokens:
    def context_window(self):
        return 1000

    def count_messages(self, messages):
        return sum(len(item["content"]) + 1 for item in messages)


def memory(memory_id, owner_id="owner-1", session_id="session-1", visibility="private", source_type="long_term_memory"):
    return {
        "memory_id": memory_id,
        "source_id": memory_id,
        "owner_id": owner_id,
        "session_id": session_id,
        "visibility": visibility,
        "source_type": source_type,
        "content": f"memory {memory_id}",
        "score": 0.8,
    }


def test_memory_context_rejects_foreign_legacy_and_non_private_records():
    retriever = FakeRetriever([
        memory("private"),
        memory("user-wide", session_id=""),
        memory("foreign", owner_id="owner-2"),
        {"memory_id": "legacy", "content": "legacy", "source_type": "long_term_memory"},
        memory("global", visibility="global"),
        memory("document", source_type="document"),
        memory("other-session", session_id="session-2"),
    ])
    service = ScopedMemoryContextService(retriever)

    result = service.retrieve("find private memory about retrieval architecture", "owner-1", "session-1")

    assert [item["memory_id"] for item in result] == ["private", "user-wide"]
    query, scope, limit, timeout = retriever.scope
    assert query == "find private memory about retrieval architecture"
    assert scope == MemoryRetrievalScope(owner_id="owner-1", session_id="session-1")
    assert limit == 16
    assert timeout == 1.5


def test_session_context_injects_scoped_memory_and_tracks_token_usage():
    retriever = FakeRetriever([memory("memory-1")])
    memory_service = ScopedMemoryContextService(retriever)
    context_service = ConversationSessionContextService(
        FakeMessages(), FakeTokens(), memory_context_service=memory_service
    )

    result = context_service.assemble(
        "session-1", "run-1", "owner-1", "find private memory about retrieval architecture",
        {"context_window_tokens": 1000, "reserved_tokens": 10},
    )

    assert result["relevant_memories"] == [{
        "memory_id": "memory-1",
        "source_id": "memory-1",
        "source_type": "long_term_memory",
        "source_chunk_ids": [],
        "source_message_ids": [],
        "content": "memory memory-1",
        "score": 0.8,
    }]
    assert result["context_snapshot"]["memory_ids"] == ["memory-1"]
    assert result["context_snapshot"]["memory_sources"] == [{
        "memory_id": "memory-1",
        "source_id": "memory-1",
        "source_type": "long_term_memory",
        "source_chunk_ids": [],
        "source_message_ids": [],
        "score": 0.8,
    }]
    assert result["context_snapshot"]["token_breakdown"]["memory"] > 0


def test_current_only_policy_does_not_retrieve_memory():
    retriever = FakeRetriever([memory("memory-1")])
    context_service = ConversationSessionContextService(
        FakeMessages(), FakeTokens(),
        memory_context_service=ScopedMemoryContextService(retriever),
    )

    result = context_service.assemble(
        "session-1", "run-1", "owner-1", "question",
        {"context_window_tokens": 1000, "reserved_tokens": 10, "mode": "current_only"},
    )

    assert result["relevant_memories"] == []
    assert retriever.scope is None


def test_memory_scope_rejects_shared_visibility_without_acl():
    try:
        MemoryRetrievalScope(owner_id="owner-1", session_id="session-1", visibility="shared")
    except ValueError as error:
        assert "private visibility" in str(error)
    else:
        raise AssertionError("shared visibility must require an ACL implementation")


def test_smalltalk_skips_retrieval():
    retriever = FakeRetriever([memory("memory-1")])
    service = ScopedMemoryContextService(retriever)

    assert service.retrieve("thanks", "owner-1", "session-1") == ()
    assert retriever.scope is None


def test_task_plan_and_recent_context_expand_retrieval_query():
    retriever = FakeRetriever([memory("memory-1")])
    service = ScopedMemoryContextService(retriever)

    service.retrieve(
        "continue",
        "owner-1",
        "session-1",
        task_plan={"goal": "implement memory retrieval"},
        recent_context=[{"role": "user", "content": "previous retrieval requirements"}],
    )

    query, _, limit, _ = retriever.scope
    assert "Task plan" in query
    assert "implement memory retrieval" in query
    assert "Recent context" in query
    assert limit == 16


def test_relevance_threshold_excludes_low_score_records():
    retriever = FakeRetriever([memory("low") | {"score": 0.01}])
    service = ScopedMemoryContextService(retriever)

    result = service.retrieve("find relevant long term memory", "owner-1", "session-1")

    assert result == ()


def test_reranker_reorders_candidates_after_scope_and_relevance_checks():
    class ReverseReranker:
        def adaptive_rerank(self, query, documents, top_k):
            return list(reversed(documents))[:top_k]

    retriever = FakeRetriever([memory("first"), memory("second")])
    service = ScopedMemoryContextService(retriever, reranker=ReverseReranker())

    result = service.retrieve("find relevant long term memory", "owner-1", "session-1", limit=1)

    assert [item["memory_id"] for item in result] == ["second"]


def test_graph_memory_candidates_are_used_only_for_graph_intent_and_scoped():
    from infrastructure.rag.session_memory_retriever import LtmIndexSessionMemoryRetriever

    class FakeLtmIndex:
        def retrieve_scoped(self, *args, **kwargs):
            return []

    class FakeGraph:
        def __init__(self):
            self.args = None

        def search_ltm_by_conclusion(self, query, **kwargs):
            self.args = (query, kwargs)
            return [{
                "topic_version": "scope::topic_v1",
                "source_id": "source-1",
                "source_type": "long_term_memory",
                "owner_id": "owner-1",
                "session_id": "session-1",
                "visibility": "private",
                "conclusion": "graph relationship memory",
                "source_chunk_ids": ["chunk-1"],
                "confidence": 0.9,
            }]

    graph = FakeGraph()
    retriever = LtmIndexSessionMemoryRetriever(FakeLtmIndex(), graph)
    scope = MemoryRetrievalScope(owner_id="owner-1", session_id="session-1")

    result = retriever.retrieve_scoped("graph relationships", scope, 8, timeout_seconds=0.6)

    assert result[0]["memory_id"] == "scope::topic_v1"
    assert graph.args[1]["owner_id"] == "owner-1"
    assert graph.args[1]["visibility"] == "private"
    assert graph.args[1]["session_id"] == "session-1"
    assert graph.args[1]["timeout_seconds"] == 0.6


def test_graph_memory_candidates_are_skipped_for_ordinary_queries():
    from infrastructure.rag.session_memory_retriever import LtmIndexSessionMemoryRetriever

    class FakeLtmIndex:
        def retrieve_scoped(self, *args, **kwargs):
            return []

    class FakeGraph:
        def search_ltm_by_conclusion(self, *args, **kwargs):
            raise AssertionError("graph retrieval should not run")

    retriever = LtmIndexSessionMemoryRetriever(FakeLtmIndex(), FakeGraph())

    assert retriever.retrieve_scoped(
        "ordinary memory query", MemoryRetrievalScope("owner-1", "session-1"), 8
    ) == []


def test_token_budget_reduces_candidates_and_tiny_budget_skips_retrieval():
    retriever = FakeRetriever([memory("memory-1")])
    service = ScopedMemoryContextService(retriever)

    service.retrieve(
        "find relevant long term memory",
        "owner-1",
        "session-1",
        token_budget=32,
    )
    assert retriever.scope[2] == 2

    retriever.scope = None
    assert service.retrieve(
        "find relevant long term memory",
        "owner-1",
        "session-1",
        token_budget=15,
    ) == ()
    assert retriever.scope is None


def test_memory_retriever_filters_candidates_not_active_in_mongo():
    from infrastructure.rag.session_memory_retriever import LtmIndexSessionMemoryRetriever

    class FakeIndex:
        def retrieve_scoped(self, *args, **kwargs):
            return [
                {
                    "memory_id": "topic-v1",
                    "source_id": "memory-1",
                    "source_type": "long_term_memory",
                    "owner_id": "owner-1",
                    "session_id": "",
                    "visibility": "private",
                    "content": "active memory",
                    "score": 0.9,
                },
                {
                    "memory_id": "topic-v2",
                    "source_id": "memory-2",
                    "source_type": "long_term_memory",
                    "owner_id": "owner-1",
                    "session_id": "",
                    "visibility": "private",
                    "content": "invalidated memory",
                    "score": 0.8,
                },
            ]

    class FakeMemoryRepository:
        def active_memory_ids(self, owner_id, memory_ids):
            assert owner_id == "owner-1"
            return {"memory-1"}

    retriever = LtmIndexSessionMemoryRetriever(
        FakeIndex(), memory_repository=FakeMemoryRepository()
    )
    result = retriever.retrieve_scoped(
        "find memory about preferences",
        MemoryRetrievalScope("owner-1", "session-1"),
        8,
    )

    assert [item["source_id"] for item in result] == ["memory-1"]


def test_memory_context_rejects_excessive_retrieval_limit():
    service = ScopedMemoryContextService(FakeRetriever([]), max_results=4)

    try:
        service.retrieve(
            "find relevant memory records",
            "owner-1",
            "session-1",
            limit=5,
        )
    except ValueError as error:
        assert "exceeds configured maximum" in str(error)
    else:
        raise AssertionError("excessive memory retrieval limit must be rejected")


def test_memory_context_rejects_unbounded_timeout_configuration():
    import pytest

    with pytest.raises(ValueError, match="timeout"):
        ScopedMemoryContextService(FakeRetriever([]), timeout_seconds=31)


def test_memory_context_uses_bounded_environment_quotas(monkeypatch):
    monkeypatch.setenv("MEMORY_RETRIEVAL_TIMEOUT_SECONDS", "100")
    monkeypatch.setenv("MEMORY_RETRIEVAL_MAX_RESULTS", "1000")

    service = ScopedMemoryContextService(FakeRetriever([]))

    assert service._timeout_seconds == 30
    assert service._max_results == 128


def test_memory_context_uses_defaults_for_invalid_environment_quotas(monkeypatch):
    monkeypatch.setenv("MEMORY_RETRIEVAL_TIMEOUT_SECONDS", "invalid")
    monkeypatch.setenv("MEMORY_RETRIEVAL_MAX_RESULTS", "invalid")

    service = ScopedMemoryContextService(FakeRetriever([]))

    assert service._timeout_seconds == 1.5
    assert service._max_results == 32


def test_memory_context_rejects_invalid_explicit_quotas():
    import pytest

    with pytest.raises(ValueError, match="timeout"):
        ScopedMemoryContextService(FakeRetriever([]), timeout_seconds=0)

    with pytest.raises(ValueError, match="result limit"):
        ScopedMemoryContextService(FakeRetriever([]), max_results=129)
