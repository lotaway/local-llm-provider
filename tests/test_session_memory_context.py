from types import SimpleNamespace

from application.conversation.memory_context import ScopedMemoryContextService
from application.conversation.session_context import ConversationSessionContextService
from domain.conversation.memory import MemoryRetrievalScope


class FakeRetriever:
    def __init__(self, records):
        self.records = records
        self.scope = None

    def retrieve_scoped(self, query, scope, limit):
        self.scope = (query, scope, limit)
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

    result = service.retrieve("question", "owner-1", "session-1")

    assert [item["memory_id"] for item in result] == ["private", "user-wide"]
    query, scope, limit = retriever.scope
    assert query == "question"
    assert scope == MemoryRetrievalScope(owner_id="owner-1", session_id="session-1")
    assert limit == 10


def test_session_context_injects_scoped_memory_and_tracks_token_usage():
    retriever = FakeRetriever([memory("memory-1")])
    memory_service = ScopedMemoryContextService(retriever)
    context_service = ConversationSessionContextService(
        FakeMessages(), FakeTokens(), memory_context_service=memory_service
    )

    result = context_service.assemble(
        "session-1", "run-1", "owner-1", "question",
        {"context_window_tokens": 1000, "reserved_tokens": 10},
    )

    assert result["relevant_memories"] == [{
        "memory_id": "memory-1",
        "source_id": "memory-1",
        "source_type": "long_term_memory",
        "content": "memory memory-1",
    }]
    assert result["context_snapshot"]["memory_ids"] == ["memory-1"]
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
