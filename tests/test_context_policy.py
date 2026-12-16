from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from application.conversation.session_context import ConversationSessionContextService
from domain.conversation.message import ConversationMessageContentType, ConversationMessageRole
from interfaces.http.routes.agent_routes import (
    AgentRunManager,
    ContextPolicyRequest,
    RunRequest,
)
from interfaces.http.routes.run_conversation import _input_fingerprint


class FakeTokenCounter:
    def count_messages(self, messages):
        return sum(len(message["content"]) + 1 for message in messages)

    def context_window(self):
        return 100


class MemoryMessages:
    def __init__(self, messages):
        self.messages = messages

    def latest_sequence(self, session_id, owner_id):
        return max((item.sequence for item in self.messages), default=0)

    def list_messages(self, session_id, owner_id, after_sequence, before_sequence, limit, visibility, direction, run_id):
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


def build_service(messages):
    return ConversationSessionContextService(MemoryMessages(messages), FakeTokenCounter()), None


def test_run_request_defaults_to_compatible_continue_policy():
    request = RunRequest(query="hello")

    assert request.context_policy.mode == "continue"
    assert request.context_policy.history_limit == 100
    assert AgentRunManager._resolve_context_policy(request.context_policy) == {
        "policy_version": "session-context-v2",
        "mode": "continue",
        "history_limit": 100,
    }


def test_current_only_policy_excludes_previous_conversation_messages():
    service, _ = build_service([
        message("m1", 1, "user", "previous"),
        message("m2", 2, "assistant", "answer"),
        message("m3", 3, "user", "current", "run-1"),
    ])

    result = service.assemble(
        "session-1", "run-1", "owner-1", "current",
        {
            "mode": "current_only",
            "history_limit": 0,
            "policy_version": "session-context-v2",
            "context_window_tokens": 100,
            "reserved_tokens": 10,
        },
    )

    assert result["conversation_history"] == []
    assert result["context_snapshot"]["truncation_reason"] == "policy_current_only"
    assert result["context_snapshot"]["context_policy"] == {
        "mode": "current_only",
        "history_limit": 0,
        "reserved_tokens": 10,
    }


def test_window_policy_keeps_only_the_requested_number_of_messages():
    service, _ = build_service([
        message("m1", 1, "user", "first"),
        message("m2", 2, "assistant", "second"),
        message("m3", 3, "user", "current", "run-1"),
    ])

    result = service.assemble(
        "session-1", "run-1", "owner-1", "current",
        {
            "mode": "window",
            "history_limit": 1,
            "policy_version": "session-context-v2",
            "context_window_tokens": 100,
            "reserved_tokens": 10,
        },
    )

    assert [item["message_id"] for item in result["conversation_history"]] == ["m2"]
    assert result["context_snapshot"]["truncation_reason"] == "history_window"
    assert result["context_snapshot"]["context_policy"]["history_limit"] == 1


def test_context_policy_rejects_unlisted_modes_and_extra_fields():
    with pytest.raises(ValidationError):
        ContextPolicyRequest(mode="unbounded")

    with pytest.raises(ValidationError):
        ContextPolicyRequest(mode="window", history_limit=101)

    with pytest.raises(ValidationError):
        ContextPolicyRequest(mode="window", system_prompt="override")

    with pytest.raises(ValidationError):
        ContextPolicyRequest(mode="window", history_limit=True)


def test_client_context_cannot_override_server_context_policy():
    manager = AgentRunManager()
    manager._effective_client_capabilities = lambda *args: []
    request = RunRequest(
        query="hello",
        context={"runtime_policy": {"policy_version": "attacker", "reserved_tokens": 0}},
    )

    context = manager._prepared_context(request, "owner-1", {})

    assert context["runtime_policy"] == {
        "policy_version": "session-context-v2",
        "mode": "continue",
        "history_limit": 100,
    }


def test_context_policy_is_part_of_run_idempotency_fingerprint():
    default = RunRequest(query="hello")
    current_only = RunRequest(query="hello", context_policy={"mode": "current_only"})

    default_fingerprint = _input_fingerprint(
        default, "hello", ConversationMessageContentType.TEXT
    )
    current_only_fingerprint = _input_fingerprint(
        current_only, "hello", ConversationMessageContentType.TEXT
    )

    assert default_fingerprint != current_only_fingerprint

def test_continue_policy_records_history_page_truncation():
    messages = [message(f"m{i}", i, "user", "x") for i in range(1, 103)]
    service, _ = build_service(messages)

    result = service.assemble(
        "session-1", "run-1", "owner-1", "current",
        {
            "mode": "continue",
            "history_limit": 100,
            "policy_version": "session-context-v2",
            "context_window_tokens": 10000,
            "reserved_tokens": 10,
        },
    )

    assert len(result["conversation_history"]) == 100
    assert result["context_snapshot"]["truncation_reason"] == "history_window"
