from datetime import datetime, timezone

import pytest

from application.conversation.context_snapshot import ContextSnapshot


def snapshot(**overrides):
    values = {
        "session_id": "session-1",
        "run_id": "run-1",
        "conversation_version": 1,
        "generated_at": datetime.now(timezone.utc),
        "policy_version": "session-context-v1",
        "context_window_tokens": 8192,
        "input_tokens": 10,
        "history_tokens": 20,
        "conversation_history": (),
        "source_message_ids": (),
    }
    values.update(overrides)
    return ContextSnapshot(**values)


def test_context_snapshot_rejects_excessive_history_count():
    history = tuple({"role": "user", "content": "message"} for _ in range(101))

    with pytest.raises(ValueError, match="history count exceeds"):
        snapshot(conversation_history=history)


def test_context_snapshot_rejects_oversized_serialized_payload():
    with pytest.raises(ValueError, match="size exceeds"):
        snapshot(session_summary="x" * 524289)


def test_context_snapshot_accepts_payload_within_limits():
    result = snapshot(conversation_history=({"role": "user", "content": "safe"},))

    assert result.conversation_history[0]["content"] == "safe"
