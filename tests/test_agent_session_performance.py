import os
import time
import tracemalloc
from enum import Enum
from types import SimpleNamespace

from application.conversation.session_context import ConversationSessionContextService


class Role(str, Enum):
    USER = "user"
    ASSISTANT = "assistant"


class Messages:
    def __init__(self, items):
        self.items = items

    def latest_sequence(self, session_id, owner_id):
        return self.items[-1].sequence

    def list_messages(self, session_id, owner_id, after_sequence, before_sequence, limit, visibility, direction, run_id):
        items = [
            item for item in self.items
            if item.sequence < before_sequence
            and (after_sequence is None or item.sequence > after_sequence)
            and (run_id is None or item.run_id == run_id)
        ]
        items.sort(key=lambda item: item.sequence, reverse=direction == "desc")
        return SimpleNamespace(messages=items[:limit], has_more=len(items) > limit)


class Tokens:
    def context_window(self):
        return 8192

    def count_messages(self, messages):
        return sum(len(item["content"]) // 4 + 1 for item in messages)

    def truncate_message(self, message, max_tokens):
        return {**message, "content": message["content"][:max_tokens * 4]}


def test_large_history_context_assembly_stays_within_configured_performance_budget():
    items = [
        SimpleNamespace(
            message_id=f"message-{index}",
            sequence=index,
            role=Role.USER if index % 2 else Role.ASSISTANT,
            content="historical context " * 32,
            run_id=f"run-{index}",
            metadata={},
        )
        for index in range(1, 1001)
    ]
    items.append(SimpleNamespace(
        message_id="current-message",
        sequence=1001,
        role=Role.USER,
        content="current request",
        run_id="run-current",
        metadata={},
    ))
    service = ConversationSessionContextService(Messages(items), Tokens())
    maximum_seconds = float(os.getenv("AGENT_PERF_CONTEXT_MAX_SECONDS", "5"))
    maximum_peak_bytes = int(os.getenv("AGENT_PERF_CONTEXT_MAX_PEAK_BYTES", "134217728"))

    tracemalloc.start()
    started = time.perf_counter()
    result = service.assemble(
        "session-1",
        "run-current",
        "owner-1",
        "current request",
        {"context_window_tokens": 8192, "reserved_tokens": 512, "history_limit": 100},
    )
    elapsed = time.perf_counter() - started
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert len(result["conversation_history"]) <= 100
    assert result["context_snapshot"]["conversation_version"] == 1001
    assert elapsed <= maximum_seconds
    assert peak_bytes <= maximum_peak_bytes
