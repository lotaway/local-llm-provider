import asyncio
import time

import pytest

from clients.agents.agent_runtime import AgentRuntime
from clients.agents.agent_base import AgentResult, AgentStatus
from clients.agents.runtime_state import RuntimeState, RuntimeStatus


class SingleAgent:
    def __init__(self, result=None, error=None):
        self.name = "single"
        self.result = result or AgentResult(AgentStatus.COMPLETE, "answer")
        self.error = error
        self.calls = []

    async def execute(self, input_data, context, private_context, stream_callback=None):
        self.calls.append({
            "input": input_data,
            "task_id": context.get("task_id"),
            "task_epoch": context.get("task_epoch"),
            "run_owner_epoch": context.get("run_owner_epoch"),
            "agent_fencing": context.get("agent_fencing"),
            "resume_checkpoint": private_context.get("_agent_task_resume_checkpoint"),
        })
        if self.error:
            if callable(private_context.get("_agent_task_checkpoint")):
                await private_context["_agent_task_checkpoint"]({
                    "phase": "tool_execution_completed",
                    "tool_name": "read_record",
                    "effect": "read",
                    "provider": "test",
                    "transport": "callable",
                    "tool_schema_version": "1",
                    "tool_identity_fingerprint": "identity",
                    "tool_identity_schema_version": 1,
                    "tool_checkpoint_schema_version": 1,
                    "arguments_fingerprint": "arguments",
                    "operation_id": "operation",
                    "side_effect_state": "none",
                    "observation": {"value": "saved"},
                })
            raise self.error
        return self.result


def build_runtime(agent, run_id="run-1"):
    runtime = AgentRuntime(llm_model=None, max_iterations=4)
    runtime.register_agent("single", agent)
    runtime.initialize_run(
        run_id,
        "question",
        start_agent="single",
        initial_context={
            "owner_id": "owner-1",
            "client_id": "client-1",
            "session_id": "session-1",
        },
    )
    runtime.state.status = RuntimeStatus.RUNNING
    runtime.runtime_owner_epoch = 2
    runtime.runtime_owner_worker_id = "worker-a"
    return runtime


def test_single_agent_run_persists_start_result_and_transition_checkpoints():
    agent = SingleAgent()
    runtime = build_runtime(agent)
    persisted = []

    def persist():
        persisted.append(dict(runtime.state.context["single_agent_checkpoint"]))
        return True

    runtime._persist_callback = persist

    result = asyncio.run(runtime._run_loop("question"))

    phases = [item["phase"] for item in persisted]

    assert result.status == RuntimeStatus.COMPLETED
    assert phases == ["agent_execution_started", "agent_result_completed", "step_completed"]
    assert agent.calls[0]["task_id"] == "run-1:single-agent:1"
    assert agent.calls[0]["task_epoch"] == 1
    assert agent.calls[0]["run_owner_epoch"] == 2
    assert agent.calls[0]["agent_fencing"]["epoch"] == 1
    assert agent.calls[0]["agent_fencing"]["run_owner_epoch"] == 2


def test_single_agent_takeover_reuses_inflight_task_identity_and_checkpoint():
    first_agent = SingleAgent(error=RuntimeError("worker stopped"))
    first_runtime = build_runtime(first_agent)

    with pytest.raises(RuntimeError, match="worker stopped"):
        asyncio.run(first_runtime._run_loop("question"))

    saved = first_runtime.state.to_dict()
    restored_state = RuntimeState.from_dict(saved)
    restored_state.status = RuntimeStatus.RUNNING
    restored_state.context["single_agent_checkpoint"]["run_owner_epoch"] = 3
    restored_state.context["single_agent_checkpoint"]["runtime_owner_worker_id"] = "worker-b"

    resumed_agent = SingleAgent()
    resumed_runtime = AgentRuntime(llm_model=None, max_iterations=4)
    resumed_runtime.register_agent("single", resumed_agent)
    resumed_runtime.initialize_run(
        "run-1",
        "question",
        start_agent="single",
        initial_context={
            "owner_id": "owner-1",
            "client_id": "client-1",
            "session_id": "session-1",
        },
    )
    resumed_runtime.state = restored_state
    resumed_runtime._run_prepared = True
    resumed_runtime.runtime_owner_epoch = 3
    resumed_runtime.runtime_owner_worker_id = "worker-b"

    result = asyncio.run(resumed_runtime.execute("question"))

    assert result.status == RuntimeStatus.COMPLETED
    assert resumed_agent.calls[0]["task_id"] == "run-1:single-agent:1"
    assert resumed_agent.calls[0]["task_epoch"] == 1
    assert resumed_agent.calls[0]["run_owner_epoch"] == 3
    assert resumed_agent.calls[0]["resume_checkpoint"]["phase"] == "tool_execution_completed"
    assert resumed_agent.calls[0]["resume_checkpoint"]["run_owner_epoch"] == 2


def test_single_agent_execution_stops_before_agent_call_when_owner_fence_is_lost():
    agent = SingleAgent()
    runtime = build_runtime(agent)

    def reject_persistence():
        raise RuntimeError("run_owner_fence_lost")

    runtime._persist_callback = reject_persistence

    with pytest.raises(RuntimeError, match="run_owner_fence_lost"):
        asyncio.run(runtime._run_loop("question"))

    assert agent.calls == []


class Budget:
    def __init__(self, used):
        self.used = used

    def snapshot(self):
        return {"used": self.used}

    def restore(self, snapshot):
        self.used = snapshot["used"]


def test_single_agent_takeover_restores_budget_usage_and_deadline():
    first_agent = SingleAgent(error=RuntimeError("worker stopped"))
    first_runtime = build_runtime(first_agent)
    first_runtime.llm_budget = Budget(7)
    first_runtime.tool_call_budget = Budget(3)
    first_runtime.state.context["run_deadline_at_unix"] = time.time() + 3600

    with pytest.raises(RuntimeError, match="worker stopped"):
        asyncio.run(first_runtime._run_loop("question"))

    checkpoint = first_runtime.state.context["single_agent_checkpoint"]
    assert checkpoint["budgets"] == {
        "llm": {"used": 7},
        "tool": {"used": 3},
    }
    assert checkpoint["deadline_at_unix"] == first_runtime.state.context["run_deadline_at_unix"]

    restored_state = RuntimeState.from_dict(first_runtime.state.to_dict())
    restored_state.status = RuntimeStatus.RUNNING
    restored_state.context["single_agent_checkpoint"]["run_owner_epoch"] = 3
    restored_state.context["single_agent_checkpoint"]["runtime_owner_worker_id"] = "worker-b"

    resumed_agent = SingleAgent()
    resumed_runtime = AgentRuntime(llm_model=None, max_iterations=4)
    resumed_runtime.register_agent("single", resumed_agent)
    resumed_runtime.initialize_run(
        "run-1",
        "question",
        start_agent="single",
        initial_context={
            "owner_id": "owner-1",
            "client_id": "client-1",
            "session_id": "session-1",
            "run_deadline_at_unix": first_runtime.state.context["run_deadline_at_unix"],
        },
    )
    resumed_runtime.state = restored_state
    resumed_runtime._run_prepared = True
    resumed_runtime.runtime_owner_epoch = 3
    resumed_runtime.runtime_owner_worker_id = "worker-b"
    resumed_runtime.llm_budget = Budget(0)
    resumed_runtime.tool_call_budget = Budget(0)

    result = asyncio.run(resumed_runtime.execute("question"))

    assert result.status == RuntimeStatus.COMPLETED
    assert resumed_runtime.llm_budget.used == 7
    assert resumed_runtime.tool_call_budget.used == 3


def test_single_agent_run_deadline_expires_before_agent_execution():
    agent = SingleAgent()
    runtime = build_runtime(agent)
    runtime.state.context["run_deadline_at_unix"] = time.time() - 1

    result = asyncio.run(runtime._run_loop("question"))

    assert result.status == RuntimeStatus.FAILED
    assert result.error_message == "single_agent_run_deadline_exceeded"
    assert agent.calls == []


def build_uncertain_resolution_runtime():
    runtime = build_runtime(SingleAgent())
    runtime.state.context["single_agent_run"] = True
    runtime.runtime_owner_epoch = 3
    runtime.runtime_owner_worker_id = "worker-b"
    runtime.state.context["single_agent_checkpoint"] = {
        "schema_version": 1,
        "phase": "pending",
        "agent_name": "single",
        "task_id": "run-1:single-agent:1",
        "task_epoch": 1,
        "run_owner_epoch": 3,
        "runtime_owner_worker_id": "worker-a",
        "input_fingerprint": "fingerprint",
        "budgets": {"llm": None, "tool": None},
        "deadline_at_unix": None,
    }
    operation = {
        "effect": "non_idempotent_write",
        "resource": "record-1",
    }
    checkpoint = {
        "phase": "tool_execution_started",
        "tool_checkpoint_schema_version": 1,
        "tool_identity_schema_version": 1,
        "tool_name": "write_record",
        "effect": "non_idempotent_write",
        "provider": "test-provider",
        "transport": "callable",
        "tool_schema_version": "1",
        "tool_identity_fingerprint": "identity",
        "arguments_fingerprint": "arguments",
        "operation_id": "operation-1",
        "operation": operation,
        "task_id": "run-1:single-agent:1",
        "task_epoch": 1,
        "run_owner_epoch": 2,
    }
    runtime.state.private_contexts["single"] = {
        "_agent_task_resume_checkpoint": checkpoint,
    }
    pending = {
        "pending_id": "pending-1",
        "agent": "single",
        "kind": "write_outcome_confirmation",
        "tool": "write_record",
        "effect": "non_idempotent_write",
        "operation": operation,
        "operation_id": "operation-1",
        "arguments_fingerprint": "arguments",
        "tool_identity_fingerprint": "identity",
        "task_id": "run-1:single-agent:1",
        "task_epoch": 1,
        "run_owner_epoch": 2,
    }
    return runtime, pending


def test_single_agent_uncertain_write_can_be_reconciled_as_completed():
    runtime, pending = build_uncertain_resolution_runtime()

    asyncio.run(runtime._resolve_single_agent_uncertain_checkpoint(pending, "completed"))

    checkpoint = runtime.state.private_contexts["single"]["_agent_task_resume_checkpoint"]

    assert checkpoint["phase"] == "tool_execution_completed"
    assert checkpoint["side_effect_state"] == "committed"
    assert checkpoint["observation"]["confirmed_by_user"] is True
    assert checkpoint["run_owner_epoch"] == 3


def test_single_agent_uncertain_write_can_be_explicitly_retried():
    runtime, pending = build_uncertain_resolution_runtime()

    asyncio.run(runtime._resolve_single_agent_uncertain_checkpoint(pending, "retry"))

    checkpoint = runtime.state.private_contexts["single"]["_agent_task_resume_checkpoint"]

    assert checkpoint["phase"] == "reconciled_retry"
    assert checkpoint["side_effect_state"] == "none"
    assert checkpoint["recovery_resolution"] == "retry"
    assert checkpoint["run_owner_epoch"] == 3
