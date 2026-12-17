from datetime import datetime, timezone

import pytest

from application.runtime.task_context import TaskContextFactory
from domain.runtime.task_dag import AgentTask, AgentTaskStatus
from domain.runtime.task_result import TaskResult


def task(task_id, agent_name="task_llm", run_id="run-1"):
    return AgentTask(
        task_id=task_id,
        run_id=run_id,
        agent_name=agent_name,
        input={"description": task_id},
        input_schema={"type": "object"},
    )


def runtime_context():
    return {
        "run_id": "run-1",
        "session_id": "session-1",
        "owner_id": "owner-1",
        "original_query": "Implement isolated tasks",
        "conversation_history": [{"role": "user", "content": "hello"}],
        "session_summary": "summary",
        "relevant_memories": [{"memory_id": "m1", "content": "memory"}],
        "context_snapshot": {"conversation_version": 7},
        "capabilities": [{"name": "search"}],
        "tool_arguments": {"secret": "task-specific"},
        "operation_approvals": {"old": {"approved": True}},
        "_active_operation_approval": "old",
    }


def test_task_contexts_share_immutable_run_snapshot_and_isolate_mutable_state():
    factory = TaskContextFactory(
        "run-1",
        runtime_context(),
        {"task_llm": {"agent_notes": ["private"]}},
    )
    first = factory.create(task("a"))
    second = factory.create(task("b"))

    assert first.shared_context is second.shared_context
    assert first.shared_context["context_snapshot"]["conversation_version"] == 7
    with pytest.raises(TypeError):
        first.shared_context["context_snapshot"]["conversation_version"] = 8
    with pytest.raises(TypeError):
        first.shared_context["conversation_history"][0]["content"] = "changed"

    first.task_context["scratch"] = "first"
    first.private_context["agent_notes"].append("first")
    assert "scratch" not in second.task_context
    assert second.private_context["agent_notes"] == ["private"]


def test_agent_context_gets_shared_snapshot_without_shared_mutable_dict():
    factory = TaskContextFactory("run-1", runtime_context())
    first = factory.create(task("a"))
    second = factory.create(task("b"))

    first_context = first.agent_context()
    second_context = second.agent_context()
    first_context["local_change"] = True

    assert first_context is not second_context
    assert "local_change" not in second_context
    assert first_context["shared_run_context"] is second_context["shared_run_context"]


def test_task_context_excludes_permission_and_pending_approval_state():
    execution = TaskContextFactory("run-1", runtime_context()).create(task("a"))

    context = execution.agent_context()

    assert "operation_approvals" not in context
    assert "_active_operation_approval" not in context
    assert "tool_arguments" not in context


def test_task_context_rejects_cross_run_tasks():
    factory = TaskContextFactory("run-1", runtime_context())

    with pytest.raises(ValueError, match="another Run"):
        factory.create(task("a", run_id="run-2"))


def test_task_result_requires_scoped_identity_and_terminal_reference():
    now = datetime.now(timezone.utc)
    result = TaskResult(
        task_id="a",
        run_id="run-1",
        agent_name="task_llm",
        status=AgentTaskStatus.SUCCEEDED,
        result_ref="result://a",
        error_code=None,
        retry_count=0,
        started_at=now,
        finished_at=now,
        metadata={"source": "agent"},
    )

    assert result.result_ref == "result://a"
    with pytest.raises(TypeError):
        result.metadata["source"] = "changed"

    with pytest.raises(ValueError, match="requires result_ref"):
        TaskResult("a", "run-1", "task_llm", AgentTaskStatus.SUCCEEDED, None, None, 0, now, now)


def test_task_context_excludes_orchestration_and_decision_state():
    context = runtime_context()
    context.update({
        "current_plan": {"run_id": "run-1"},
        "task_dag": {"run_id": "run-1"},
        "task_aggregation": {"status": "waiting"},
        "human_decision": {"decision": "approve"},
        "last_client_execution": {"success": True},
        "decided_pending_ids": {"pending-1": {"decision": "approve"}},
    })

    execution = TaskContextFactory("run-1", context).create(task("a"))
    agent_context = execution.agent_context()

    assert "current_plan" not in agent_context
    assert "task_dag" not in agent_context
    assert "task_aggregation" not in agent_context
    assert "human_decision" not in agent_context
    assert "last_client_execution" not in agent_context
    assert "decided_pending_ids" not in agent_context


def test_delegated_client_capability_accepts_immutable_authorization_snapshot():
    from clients.agents.execution_policy import client_capability_allowed

    task_value = {
        "tool_name": "read_file",
        "description": "Read a local file",
        "agent_type": "mcp",
        "execution_location": "client",
    }
    context = {
        "run_id": "run-1",
        "client_capabilities": ("filesystem",),
        "authorized_capabilities": ("filesystem",),
    }

    assert client_capability_allowed(task_value, context)
