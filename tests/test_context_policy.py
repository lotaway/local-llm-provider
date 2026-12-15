import pytest
from pydantic import ValidationError

from application.conversation.session_context import ConversationSessionContextService
from interfaces.http.routes.agent_routes import (
    AgentRunManager,
    ContextPolicyRequest,
    RunRequest,
)
from tests.test_session_context_assembly import build_service, message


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
