from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from application.conversation.context_snapshot import ContextSnapshot
from application.conversation.session_context import ConversationSessionContextService
from application.conversation.token_counter import ModelTokenCounter
from clients.agents.agent_runtime import AgentRuntime
from domain.conversation.message import ConversationMessageRole
from domain.conversation.summary import SessionSummary


class FakeTokenCounter:
    def context_window(self):
        return 100

    def truncate_message(self, message, max_tokens):
        length = max_tokens - 1
        if length < 1:
            return None
        return {
            **message,
            "content": message["content"][:length],
            "content_truncated": True,
        }

    def count_messages(self, messages):
        return sum(len(message["content"]) + 1 for message in messages)


class MemoryMessages:
    def __init__(self, messages):
        self.messages = messages
        self.scope = None
        self.scopes = []

    def latest_sequence(self, session_id, owner_id):
        self.scope = (session_id, owner_id)
        return max((item.sequence for item in self.messages), default=0)

    def list_messages(self, session_id, owner_id, after_sequence, before_sequence, limit, visibility, direction, run_id):
        self.scope = (session_id, owner_id, before_sequence, limit, run_id)
        self.scopes.append(self.scope)
        selected = [
            item for item in self.messages
            if item.sequence < before_sequence and item.sequence > (after_sequence or 0)
            and (run_id is None or item.run_id == run_id)
        ]
        selected.sort(key=lambda item: item.sequence, reverse=direction == "desc")
        return SimpleNamespace(messages=tuple(selected[:limit]), has_more=len(selected) > limit)


def message(message_id, sequence, role, content, run_id=None):
    return SimpleNamespace(
        message_id=message_id,
        sequence=sequence,
        role=ConversationMessageRole(role),
        content=content,
        run_id=run_id,
    )


def build_service(messages, summary_service=None):
    repository = MemoryMessages(messages)
    service = ConversationSessionContextService(
        repository, FakeTokenCounter(), summary_service
    )
    return service, repository


def test_context_snapshot_contains_recent_history_and_source_metadata():
    service, repository = build_service([
        message("m1", 1, "user", "first"),
        message("m2", 2, "assistant", "answer"),
        message("m3", 3, "user", "current", "run-2"),
    ])

    result = service.assemble(
        "session-1", "run-2", "owner-1", "current",
        {"context_window_tokens": 100, "reserved_tokens": 10},
    )

    assert repository.scopes == [
        ("session-1", "owner-1", 4, 1, "run-2"),
        ("session-1", "owner-1", 4, 100, None),
    ]
    assert [item["message_id"] for item in result["conversation_history"]] == ["m1", "m2"]
    assert result["context_snapshot"]["source_message_ids"] == ["m1", "m2", "m3"]
    assert result["context_snapshot"]["conversation_version"] == 3
    assert result["context_snapshot"]["policy_version"] == "session-context-v1"


def test_context_assembly_truncates_older_message_after_newest_history():
    service, _ = build_service([
        message("m1", 1, "user", "a" * 30),
        message("m2", 2, "assistant", "b" * 30),
        message("m3", 3, "user", "c" * 20),
    ])

    result = service.assemble(
        "session-1", "run-4", "owner-1", "input",
        {"context_window_tokens": 60, "reserved_tokens": 10},
    )

    history = result["conversation_history"]
    assert [item["message_id"] for item in history] == ["m2", "m3"]
    assert history[0]["content_truncated"] is True
    assert result["context_snapshot"]["truncation_reason"] == "message_truncated"
    assert result["context_snapshot"]["history_tokens"] == 44


def test_context_assembly_rejects_current_input_over_budget():
    service, _ = build_service([])

    with pytest.raises(ValueError, match="Current user input"):
        service.assemble(
            "session-1", "run-1", "owner-1", "x" * 20,
            {"context_window_tokens": 10, "reserved_tokens": 1},
        )


def test_context_assembly_rejects_missing_owner_identity():
    service, _ = build_service([])

    with pytest.raises(ValueError, match="owner_id"):
        service.assemble(
            "session-1", "run-1", "", "input",
            {"context_window_tokens": 100, "reserved_tokens": 1},
        )


def test_context_snapshot_is_immutable():
    snapshot = ContextSnapshot(
        session_id="session-1", run_id="run-1", conversation_version=1,
        generated_at=datetime.now(timezone.utc), policy_version="v1",
        context_window_tokens=100, input_tokens=2, history_tokens=3,
        conversation_history=({"role": "user", "content": "hello"},),
        source_message_ids=("message-1",),
    )

    with pytest.raises(TypeError):
        snapshot.conversation_history[0]["content"] = "changed"


def test_model_token_counter_uses_active_model_tokenizer():
    class Tokenizer:
        model_max_length = 4096

        def encode(self, text, add_special_tokens=False):
            return list(text)

        def decode(self, token_ids, skip_special_tokens=True):
            return "".join(token_ids)

    class Model:
        engine = SimpleNamespace(tokenizer=Tokenizer())

        def load_model(self):
            return None

    counter = ModelTokenCounter(Model())

    assert counter.count_messages([{"role": "user", "content": "abc"}]) == 9
    assert counter.context_window() == 4096
    truncated = counter.truncate_message({"role": "user", "content": "abcdefghij"}, 8)
    assert truncated["content"] == "ab"
    assert truncated["content_truncated"] is True


def test_runtime_passes_authenticated_owner_to_context_assembly():
    class Service:
        def __init__(self):
            self.arguments = None

        def assemble(self, session_id, run_id, owner_id, current_input, runtime_policy):
            self.arguments = (session_id, run_id, owner_id, current_input, runtime_policy)
            return {}

    service = Service()
    runtime = AgentRuntime(None, max_iterations=2, session_id="session-1", session_context_service=service)
    runtime.register_agent("qa", SimpleNamespace())
    runtime.initialize()
    runtime.initialize_run("run-1", "input", "qa", {"owner_id": "owner-1"})

    assert service.arguments == ("session-1", "run-1", "owner-1", "input", {})

def test_current_input_uses_last_user_message_from_chat_payload():
    from application.conversation.session_context import ConversationSessionContextService

    result = ConversationSessionContextService._current_message([
        {"role": "user", "content": "old request"},
        {"role": "assistant", "content": "old response"},
        {"role": "user", "content": "new request"},
    ])

    assert result == {"role": "user", "content": "new request"}



def test_context_snapshot_records_fixed_read_version_and_token_breakdown():
    service, repository = build_service([
        message("m1", 1, "user", "previous"),
        message("m2", 2, "assistant", "answer"),
    ])

    result = service.assemble(
        "session-1", "run-3", "owner-1", "current",
        {"context_window_tokens": 100, "reserved_tokens": 10},
    )

    metadata = result["context_snapshot"]
    assert metadata["conversation_version"] == 2
    assert metadata["consistency_strategy"] == "fixed_read"
    assert metadata["assembly_duration_ms"] >= 0
    assert metadata["token_breakdown"] == {
        "input": 8,
        "history": 16,
        "summary": 0,
        "memory": 0,
    }
    assert repository.scopes[0] == ("session-1", "owner-1", 3, 1, "run-3")


def test_context_snapshot_token_breakdown_is_immutable():
    snapshot = ContextSnapshot(
        session_id="session-1", run_id="run-1", conversation_version=1,
        generated_at=datetime.now(timezone.utc), policy_version="v1",
        context_window_tokens=100, input_tokens=2, history_tokens=3,
        conversation_history=(), source_message_ids=(),
        token_breakdown={"input": 2, "history": 3},
    )

    with pytest.raises(TypeError):
        snapshot.token_breakdown["input"] = 4


def test_snapshot_uses_fixed_sequence_when_a_message_arrives_during_assembly():
    messages = [
        message("m1", 1, "user", "first"),
        message("m2", 2, "assistant", "answer"),
        message("m3", 3, "user", "current", "run-2"),
    ]
    service, repository = build_service(messages)
    original_list = repository.list_messages

    def append_during_read(*args):
        if not any(item.message_id == "m4" for item in repository.messages):
            repository.messages.append(message("m4", 4, "assistant", "late"))
        return original_list(*args)

    repository.list_messages = append_during_read
    result = service.assemble(
        "session-1", "run-2", "owner-1", "current",
        {"context_window_tokens": 100, "reserved_tokens": 10},
    )

    assert result["context_snapshot"]["conversation_version"] == 3
    assert [item["message_id"] for item in result["conversation_history"]] == ["m1", "m2"]
    assert "m4" not in result["context_snapshot"]["source_message_ids"]
    assert result["context_snapshot"]["assembly_duration_ms"] >= 0
    assert result["context_snapshot"]["token_breakdown"] == {
        "input": 8,
        "history": 13,
        "summary": 0,
        "memory": 0,
    }


class FakeSummaryService:
    def __init__(self, summary=None, error=None):
        self.summary = summary
        self.error = error
        self.calls = []

    def get_active(self, session_id, owner_id, sequence):
        self.calls.append((session_id, owner_id, sequence))
        if self.error:
            raise self.error
        return self.summary


def build_summary(coverage_end=1, summary_text="User prefers concise replies", owner_id="owner-1"):
    return SessionSummary(
        summary_id="summary-1",
        session_id="session-1",
        owner_id=owner_id,
        owner_type="user",
        version=1,
        schema_version=1,
        coverage_start_sequence=1,
        coverage_end_sequence=coverage_end,
        source_message_ids=("m1",),
        summary_text=summary_text,
        facts=(),
        preferences=(),
        open_tasks=(),
        uncertainties=(),
        model_id="model-1",
        prompt_version="summary-v1",
        idempotency_key="summary-1",
        generated_at=datetime.now(timezone.utc),
    )


def test_summary_and_recent_history_do_not_overlap():
    summary_service = FakeSummaryService(build_summary())
    service, _ = build_service([
        message("m1", 1, "user", "old fact"),
        message("m2", 2, "assistant", "recent answer"),
        message("m3", 3, "user", "current", "run-1"),
        message("m4", 4, "assistant", "later run"),
    ], summary_service)

    result = service.assemble(
        "session-1", "run-1", "owner-1", "current",
        {"context_window_tokens": 100, "reserved_tokens": 10},
    )

    assert result["session_summary"] == "User prefers concise replies"
    assert [item["message_id"] for item in result["conversation_history"]] == ["m2"]
    assert result["context_snapshot"]["summary_id"] == "summary-1"
    assert result["context_snapshot"]["summary_coverage_end_sequence"] == 1
    assert result["context_snapshot"]["source_message_ids"] == ["m1", "m2", "m3"]
    assert result["context_snapshot"]["token_breakdown"]["summary"] > 0
    assert summary_service.calls == [("session-1", "owner-1", 3)]


def test_summary_that_exceeds_budget_is_omitted_without_blocking_history():
    summary_service = FakeSummaryService(build_summary(summary_text="s" * 50))
    service, _ = build_service([
        message("m1", 1, "user", "old"),
        message("m2", 2, "user", "current", "run-1"),
    ], summary_service)

    result = service.assemble(
        "session-1", "run-1", "owner-1", "current",
        {"context_window_tokens": 30, "reserved_tokens": 10},
    )

    assert result["session_summary"] is None
    assert [item["message_id"] for item in result["conversation_history"]] == ["m1"]
    assert result["context_snapshot"]["summary_omitted_reason"] == "summary_exceeds_budget"
    assert result["context_snapshot"]["token_breakdown"]["summary"] == 0


def test_summary_lookup_failure_falls_back_to_conversation_history():
    summary_service = FakeSummaryService(error=RuntimeError("storage unavailable"))
    service, _ = build_service([
        message("m1", 1, "user", "old"),
        message("m2", 2, "user", "current", "run-1"),
    ], summary_service)

    result = service.assemble(
        "session-1", "run-1", "owner-1", "current",
        {"context_window_tokens": 100, "reserved_tokens": 10},
    )

    assert result["session_summary"] is None
    assert [item["message_id"] for item in result["conversation_history"]] == ["m1"]
    assert result["context_snapshot"]["summary_omitted_reason"] == "summary_unavailable"


def test_run_snapshot_stops_at_current_input_sequence():
    service, _ = build_service([
        message("m1", 1, "user", "previous"),
        message("m2", 2, "user", "current", "run-1"),
        message("m3", 3, "assistant", "later run"),
    ])

    result = service.assemble(
        "session-1", "run-1", "owner-1", "current",
        {"context_window_tokens": 100, "reserved_tokens": 10},
    )

    assert result["context_snapshot"]["conversation_version"] == 2
    assert [item["message_id"] for item in result["conversation_history"]] == ["m1"]
    assert "m3" not in result["context_snapshot"]["source_message_ids"]


def test_oversized_history_message_is_truncated_with_original_source_reference():
    service, _ = build_service([
        message("m1", 1, "user", "x" * 100),
        message("m2", 2, "user", "current", "run-1"),
    ])

    result = service.assemble(
        "session-1", "run-1", "owner-1", "current",
        {"context_window_tokens": 30, "reserved_tokens": 10},
    )

    history = result["conversation_history"]
    assert len(history) == 1
    assert history[0]["message_id"] == "m1"
    assert history[0]["content_truncated"] is True
    assert len(history[0]["content"]) == 11
    assert result["context_snapshot"]["source_message_ids"] == ["m1", "m2"]
    assert result["context_snapshot"]["truncation_reason"] == "message_truncated"


def test_summary_from_another_owner_is_not_injected():
    summary_service = FakeSummaryService(build_summary(owner_id="owner-2"))
    service, _ = build_service([
        message("m1", 1, "user", "old"),
        message("m2", 2, "user", "current", "run-1"),
    ], summary_service)

    result = service.assemble(
        "session-1", "run-1", "owner-1", "current",
        {"context_window_tokens": 100, "reserved_tokens": 10},
    )

    assert result["session_summary"] is None
    assert result["context_snapshot"]["summary_omitted_reason"] == "summary_scope_mismatch"
    assert [item["message_id"] for item in result["conversation_history"]] == ["m1"]

def test_context_snapshot_metadata_never_contains_summary_body():
    snapshot = ContextSnapshot(
        session_id="session-1",
        run_id="run-1",
        conversation_version=3,
        generated_at=datetime.now(timezone.utc),
        policy_version="v1",
        context_window_tokens=100,
        input_tokens=8,
        history_tokens=10,
        conversation_history=(),
        source_message_ids=(),
        session_summary="private summary body",
        summary_id="summary-1",
        summary_coverage_start_sequence=1,
        summary_coverage_end_sequence=2,
    )

    metadata = snapshot.metadata()

    assert metadata["summary_id"] == "summary-1"
    assert metadata["summary_coverage_end_sequence"] == 2
    assert "session_summary" not in metadata
    assert "private summary body" not in str(metadata)


class HistoricalSummaryService(FakeSummaryService):
    def __init__(self, active, versions):
        super().__init__(active)
        self.versions = versions

    def get_version(self, summary_id, owner_id):
        return self.versions.get(summary_id)


def test_context_snapshot_rebuilds_same_conversation_version_and_summary():
    original_summary = build_summary()
    later_summary = build_summary(coverage_end=3, summary_text="Newer summary")
    summary_service = HistoricalSummaryService(
        original_summary,
        {"summary-1": original_summary},
    )
    messages = [
        message("m1", 1, "user", "old fact"),
        message("m2", 2, "assistant", "recent answer"),
        message("m3", 3, "user", "current", "run-1"),
    ]
    service, repository = build_service(messages, summary_service)
    original = service.assemble(
        "session-1", "run-1", "owner-1", "current",
        {"context_window_tokens": 100, "reserved_tokens": 10},
    )

    repository.messages.append(message("m4", 4, "assistant", "later conversation"))
    summary_service.summary = later_summary
    restored = service.assemble(
        "session-1", "run-1", "owner-1", "current",
        {"context_snapshot": original["context_snapshot"]},
    )

    assert restored["context_snapshot"]["conversation_version"] == 3
    assert restored["context_snapshot"]["summary_id"] == "summary-1"
    assert restored["context_snapshot"]["source_message_ids"] == ["m1", "m2", "m3"]
    assert restored["session_summary"] == original["session_summary"]
    assert restored["conversation_history"] == original["conversation_history"]


class FakeMemoryContext:
    def __init__(self, records):
        self.records = records

    def retrieve(self, query, owner_id, session_id, limit=8, task_plan=None, recent_context=None, token_budget=None):
        return list(self.records)[:limit]


def memory_record(memory_id, content):
    return {
        "memory_id": memory_id,
        "source_id": f"source-{memory_id}",
        "source_type": "conversation",
        "source_chunk_ids": [],
        "source_message_ids": [],
        "content": content,
        "score": 1.0,
    }


def test_context_snapshot_restores_memory_selection_by_reference():
    repository = MemoryMessages([
        message("m1", 1, "user", "previous"),
        message("m2", 2, "user", "current", "run-1"),
    ])
    memory_context = FakeMemoryContext([
        memory_record("mem-1", "first memory"),
        memory_record("mem-2", "second memory"),
    ])
    service = ConversationSessionContextService(
        repository, FakeTokenCounter(), memory_context_service=memory_context
    )
    original = service.assemble(
        "session-1", "run-1", "owner-1", "current",
        {"context_window_tokens": 100, "reserved_tokens": 10},
    )
    memory_context.records = [
        memory_record("mem-2", "second memory"),
        memory_record("mem-1", "first memory"),
        memory_record("mem-3", "new memory"),
    ]

    restored = service.assemble(
        "session-1", "run-1", "owner-1", "current",
        {"context_snapshot": original["context_snapshot"]},
    )

    assert [item["memory_id"] for item in restored["relevant_memories"]] == [
        "mem-1", "mem-2"
    ]


def test_context_snapshot_fails_when_referenced_memory_is_missing():
    repository = MemoryMessages([
        message("m1", 1, "user", "previous"),
        message("m2", 2, "user", "current", "run-1"),
    ])
    memory_context = FakeMemoryContext([
        memory_record("mem-1", "first memory"),
        memory_record("mem-2", "second memory"),
    ])
    service = ConversationSessionContextService(
        repository, FakeTokenCounter(), memory_context_service=memory_context
    )
    original = service.assemble(
        "session-1", "run-1", "owner-1", "current",
        {"context_window_tokens": 100, "reserved_tokens": 10},
    )
    memory_context.records = [memory_record("mem-1", "first memory")]

    with pytest.raises(ValueError, match="memory references are unavailable"):
        service.assemble(
            "session-1", "run-1", "owner-1", "current",
            {"context_snapshot": original["context_snapshot"]},
        )


def test_conversation_store_failure_fails_context_assembly_closed():
    class UnavailableMessages:
        def latest_sequence(self, session_id, owner_id):
            raise RuntimeError("conversation store unavailable")

    service = ConversationSessionContextService(
        UnavailableMessages(),
        FakeTokenCounter(),
    )

    with pytest.raises(RuntimeError, match="conversation store unavailable"):
        service.assemble(
            "session-1",
            "run-1",
            "owner-1",
            "current",
            {"context_window_tokens": 100, "reserved_tokens": 10},
        )


def test_memory_retrieval_failure_degrades_to_conversation_history():
    class UnavailableMemory:
        def retrieve(self, *args, **kwargs):
            raise RuntimeError("memory index unavailable")

    service = ConversationSessionContextService(
        MemoryMessages([message("m1", 1, "user", "previous"), message("m2", 2, "user", "current", "run-1")]),
        FakeTokenCounter(),
        memory_context_service=UnavailableMemory(),
    )

    result = service.assemble(
        "session-1",
        "run-1",
        "owner-1",
        "current",
        {"context_window_tokens": 100, "reserved_tokens": 10},
    )

    assert result["relevant_memories"] == []
    assert [item["message_id"] for item in result["conversation_history"]] == ["m1"]


def test_next_run_in_same_session_reads_previous_user_and_assistant_messages():
    service, _ = build_service([
        message("m1", 1, "user", "first run request", "run-1"),
        message("m2", 2, "assistant", "first run answer", "run-1"),
        message("m3", 3, "user", "second run request", "run-2"),
    ])

    result = service.assemble(
        "session-1",
        "run-2",
        "owner-1",
        "second run request",
        {"context_window_tokens": 100, "reserved_tokens": 10},
    )

    assert [item["message_id"] for item in result["conversation_history"]] == ["m1", "m2"]
    assert result["context_snapshot"]["source_message_ids"] == ["m1", "m2", "m3"]
    assert result["context_snapshot"]["conversation_version"] == 3


def test_context_assembly_emits_correlated_token_and_retrieval_metrics(caplog):
    service, _ = build_service([
        message("m1", 1, "user", "previous", "run-1"),
        message("m2", 2, "user", "current", "run-2"),
    ])

    with caplog.at_level("INFO", logger="application.conversation.session_context"):
        service.assemble(
            "session-1",
            "run-2",
            "owner-1",
            "current",
            {"context_window_tokens": 100, "reserved_tokens": 10},
        )

    record = next(record for record in caplog.records if record.message == "session_context_assembled")

    assert record.session_id == "session-1"
    assert record.run_id == "run-2"
    assert record.history_message_count == 1
    assert record.input_tokens > 0
    assert record.assembly_duration_ms >= 0
    assert "current" not in record.getMessage()
