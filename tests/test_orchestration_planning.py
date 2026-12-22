import asyncio
from datetime import datetime, timezone

import pytest

from application.conversation.context_snapshot import ContextSnapshot
from application.orchestration.orchestrator import (
    AgentDescriptor,
    MultiAgentOrchestrator,
    OrchestrationError,
    OrchestrationInput,
    OrchestrationPhase,
    OrchestrationPolicy,
)
from application.orchestration.planning import (
    PlanOutput,
    PlanRequest,
    normalize_plan_output,
    serialize_dag,
    deserialize_dag,
)
from clients.agents.agent_base import AgentResult, AgentStatus
from domain.runtime.task_dag import AgentTask, AgentTaskDAG, AgentTaskStatus


def snapshot():
    return ContextSnapshot(
        session_id="sess-1",
        run_id="run-1",
        conversation_version=1,
        generated_at=datetime.now(timezone.utc),
        policy_version="policy-v1",
        context_window_tokens=4096,
        input_tokens=10,
        history_tokens=0,
        conversation_history=(),
        source_message_ids=(),
    )


def input_data(**overrides):
    values = {
        "run_id": "run-1",
        "session_id": "sess-1",
        "original_query": "compare two sources",
        "context_snapshot": snapshot(),
        "available_agents": (
            AgentDescriptor(name="task_llm", description="answer", capabilities=("llm",)),
            AgentDescriptor(name="task_rag", description="research", capabilities=("rag",)),
        ),
        "policy": OrchestrationPolicy(),
        "metadata": {
            "planning_policy": {"max_tasks": 4},
            "capabilities": [],
            "authorized_capabilities": [],
            "client_capabilities": [],
        },
    }
    values.update(overrides)
    return OrchestrationInput(**values)


def plan_task(task_id="T1", agent_type="llm", dependencies=(), **extra):
    values = {
        "task_id": task_id,
        "description": f"Task {task_id}",
        "agent_type": agent_type,
        "dependencies": list(dependencies),
        "timeout_seconds": 60,
        "output_schema": {"type": "string"},
    }
    values.update(extra)
    return values


def raw_plan(*tasks, **extra):
    values = {"completed": False, "plan": list(tasks), "reasoning": "split work", "change_reason": "initial_plan"}
    values.update(extra)
    return values


class ScriptedPlanner:
    def __init__(self, *outputs):
        self.outputs = list(outputs)
        self.requests = []

    def __call__(self, request: PlanRequest):
        self.requests.append(request)
        index = min(len(self.requests) - 1, len(self.outputs) - 1)
        value = self.outputs[index]
        if isinstance(value, Exception):
            raise value
        return value


def test_plan_validates_model_output_and_records_plan_versions():
    planner = ScriptedPlanner(PlanOutput(
        raw_plan(plan_task("T1"), plan_task("T2", "rag")),
        model_id="planner-v1",
    ))
    orch = MultiAgentOrchestrator(planner=planner)

    dag = asyncio.run(orch.plan(input_data()))

    assert orch.phase == OrchestrationPhase.VALIDATE
    assert [task.agent_name for task in dag.tasks] == ["task_llm", "task_rag"]
    assert [task.task_id for task in dag.tasks] == ["T1", "T2"]
    record = orch.last_plan_record
    assert record is not None
    assert record.version == 1
    assert record.model_id == "planner-v1"
    assert record.raw_plan["plan"][0]["task_id"] == "T1"
    assert record.normalized_plan["version"] == 1
    assert len(record.normalized_plan["tasks"]) == 2
    assert record.normalized_plan["policy_version"] == "policy-v1"
    assert record.attempts[-1].status == "accepted"
    assert record.attempts[-1].reason is None
    assert planner.requests[0].runtime_context["original_query"] == "compare two sources"
    assert "llm" in planner.requests[0].planning_policy["allowed_agent_types"]
    assert "rag" in planner.requests[0].planning_policy["allowed_agent_types"]


def test_plan_repairs_invalid_plan_with_validator_feedback():
    invalid = raw_plan(plan_task("T1", "python"), plan_task("T2", "rag"))
    valid = raw_plan(plan_task("T1"), plan_task("T2", "rag"))
    planner = ScriptedPlanner(PlanOutput(invalid), PlanOutput(valid))
    orch = MultiAgentOrchestrator(planner=planner)

    dag = asyncio.run(orch.plan(input_data()))

    assert [task.task_id for task in dag.tasks] == ["T1", "T2"]
    assert len(planner.requests) == 2
    assert "agent_type" in planner.requests[1].feedback
    record = orch.last_plan_record
    assert [item.status for item in record.attempts] == ["rejected", "accepted"]
    assert "agent_type" in record.attempts[0].reason


def test_plan_falls_back_after_repair_limit_and_fails_closed_when_disabled():
    invalid = raw_plan(plan_task("T1", "python"), plan_task("T2", "rag"))
    data = input_data()
    planner = ScriptedPlanner(PlanOutput(invalid), PlanOutput(invalid))
    orch = MultiAgentOrchestrator(planner=planner)

    dag = asyncio.run(orch.plan(data))

    assert dag is None
    assert orch.phase == OrchestrationPhase.PLAN
    record = orch.last_plan_record
    assert record is not None
    assert record.fallback_reason == "plan_validation_failed"
    assert len(record.attempts) == 2

    strict = MultiAgentOrchestrator(
        OrchestrationPolicy(allow_single_agent_fallback=False),
        planner=ScriptedPlanner(PlanOutput(invalid), PlanOutput(invalid)),
    )
    with pytest.raises(OrchestrationError) as err:
        asyncio.run(strict.plan(input_data()))
    assert err.value.code == "invalid_plan"


def test_plan_falls_back_for_sequential_plans_without_parallel_benefit():
    planner = ScriptedPlanner(PlanOutput(
        raw_plan(plan_task("T1"), plan_task("T2", "rag", dependencies=("T1",))),
    ))
    orch = MultiAgentOrchestrator(planner=planner)

    dag = asyncio.run(orch.plan(input_data()))

    assert dag is None
    assert orch.phase == OrchestrationPhase.PLAN
    assert orch.last_plan_record.fallback_reason == "no_parallel_benefit"
    assert orch.last_plan_record.attempts[-1].reason == "no_parallel_benefit"


def test_plan_uses_planner_single_agent_completion_as_fallback():
    planner = ScriptedPlanner(PlanOutput(
        fallback_reason="planner_completed",
        final_answer="one step is enough",
        model_id="planner-v1",
    ))
    orch = MultiAgentOrchestrator(planner=planner)

    assert asyncio.run(orch.plan(input_data())) is None
    record = orch.last_plan_record
    assert record.fallback_reason == "planner_completed"
    assert record.final_answer == "one step is enough"
    assert record.model_id == "planner-v1"


def test_plan_rejects_agents_outside_run_allowlist():
    data = input_data(available_agents=(
        AgentDescriptor(name="task_llm", description="answer"),
        AgentDescriptor(name="task_rag", allowed=False),
    ))
    planner = ScriptedPlanner(PlanOutput(raw_plan(plan_task("T1"), plan_task("T2", "rag"))))
    orch = MultiAgentOrchestrator(
        OrchestrationPolicy(allow_single_agent_fallback=False),
        planner=planner,
    )

    with pytest.raises(OrchestrationError) as err:
        asyncio.run(orch.plan(data))

    assert err.value.code == "insufficient_allowed_agents"


def test_plan_redacts_sensitive_tool_arguments_in_records():
    capability = {
        "id": "mcp.secret",
        "kind": "MCP",
        "name": "secret_tool",
        "permission": "mcp.secret",
        "input_schema": {
            "type": "object",
            "required": ["query", "api_key"],
            "properties": {"query": {"type": "string"}, "api_key": {"type": "string"}},
        },
    }
    data = input_data(
        available_agents=(
            AgentDescriptor(name="task_llm", description="answer"),
            AgentDescriptor(name="task_mcp", description="tools"),
        ),
        metadata={
            "planning_policy": {"max_tasks": 4},
            "capabilities": [capability],
            "authorized_capabilities": ["mcp.secret"],
            "client_capabilities": [],
        },
    )
    secret_task = plan_task(
        "T1",
        "mcp",
        tool_name="secret_tool",
        arguments={"query": "find", "api_key": "super-secret"},
    )
    planner = ScriptedPlanner(PlanOutput(raw_plan(secret_task, plan_task("T2"))))
    orch = MultiAgentOrchestrator(planner=planner)

    dag = asyncio.run(orch.plan(data))

    assert dag is not None
    record = orch.last_plan_record
    assert record.raw_plan["plan"][0]["arguments"]["api_key"] == "[REDACTED]"
    assert record.normalized_plan["tasks"][0]["input"]["arguments"]["api_key"] == "[REDACTED]"
    assert record.attempts[0].raw_plan["plan"][0]["arguments"]["api_key"] == "[REDACTED]"


def test_validate_transitions_to_dispatch_and_returns_validated_dag():
    planner = ScriptedPlanner(PlanOutput(raw_plan(plan_task("T1"), plan_task("T2", "rag"))))
    orch = MultiAgentOrchestrator(planner=planner)
    data = input_data()
    dag = asyncio.run(orch.plan(data))

    validated = asyncio.run(orch.validate(data, dag))

    assert validated is dag
    assert orch.phase == OrchestrationPhase.DISPATCH


def test_normalize_plan_output_accepts_planning_agent_current_plan_result():
    request = PlanRequest(
        run_id="run-1",
        session_id="sess-1",
        original_query="compare two sources",
        attempt=1,
        runtime_context={},
        available_agents=(),
        planning_policy={},
    )
    current_plan = {
        "tasks": [
            {
                "task_id": "T1",
                "agent_name": "task_llm",
                "input": {
                    "task_id": "T1",
                    "description": "first",
                    "agent_type": "llm",
                    "dependencies": [],
                },
                "dependencies": [],
                "output_schema": {"type": "string"},
            },
            {
                "task_id": "T2",
                "agent_name": "task_rag",
                "input": {
                    "task_id": "T2",
                    "description": "second",
                    "agent_type": "rag",
                    "dependencies": ["T1"],
                },
                "dependencies": ["T1"],
                "output_schema": {"type": "string"},
            },
        ],
        "change_reason": "initial_plan",
    }

    output = normalize_plan_output(AgentResult(AgentStatus.SUCCESS, current_plan), request)

    assert [item["task_id"] for item in output.data["plan"]] == ["T1", "T2"]
    assert output.data["plan"][1]["agent_type"] == "rag"
    assert output.data["plan"][1]["dependencies"] == ["T1"]


def test_dag_snapshot_round_trip_preserves_task_lifecycle_and_pending_identity():
    now = datetime.now(timezone.utc)
    source = AgentTaskDAG("run-1", (
        AgentTask(
            task_id="task-a",
            run_id="run-1",
            agent_name="task_mcp",
            input={"description": "write"},
            status=AgentTaskStatus.WAITING_HUMAN,
            pending_id="pending-a",
            execution_subject="client-1",
            input_schema={"type": "object"},
            output_schema={"type": "string"},
            created_at=now,
            started_at=now,
            side_effect_state="uncertain",
        ),
    ))

    restored = deserialize_dag(serialize_dag(source, 3))

    task = restored.task_map["task-a"]
    assert restored.run_id == "run-1"
    assert task.status == AgentTaskStatus.WAITING_HUMAN
    assert task.pending_id == "pending-a"
    assert task.execution_subject == "client-1"
    assert task.side_effect_state == "uncertain"
    assert task.started_at == now


def test_plan_context_preserves_original_goal_and_current_round_input():
    from application.orchestration.planning import build_plan_context

    data = input_data(metadata={
        "planning_policy": {"max_tasks": 4},
        "capabilities": [],
        "authorized_capabilities": [],
        "client_capabilities": [],
        "current_round_input": "current follow-up request",
    })
    context, _ = build_plan_context(data)

    assert context["original_query"] == data.original_query
    assert context["current_round_input"] == "current follow-up request"


def test_recovery_marks_interrupted_unknown_tool_effect_as_uncertain():
    now = datetime.now(timezone.utc)
    interrupted = AgentTask(
        task_id="T1",
        run_id="run-1",
        agent_name="task_llm",
        input={"description": "unknown operation", "tool_name": "external.call", "effect": "unknown"},
        status=AgentTaskStatus.RUNNING,
        created_at=now,
        started_at=now,
        input_schema={"type": "object"},
        output_schema={"type": "string"},
    )
    orchestrator = MultiAgentOrchestrator(
        OrchestrationPolicy(),
        planner=lambda request: PlanOutput({"completed": True, "final_answer": "done"}),
        dispatcher=lambda task: None,
    )

    restored = orchestrator.restore_state(
        input_data(),
        AgentTaskDAG("run-1", (interrupted,)),
        OrchestrationPhase.WAIT,
    )

    assert restored.tasks[0].status == AgentTaskStatus.FAILED
    assert restored.tasks[0].side_effect_state == "uncertain"
    assert restored.tasks[0].error == "interrupted_execution_recovery"


def test_replan_context_exposes_completed_outputs_as_redacted_data():
    from application.orchestration.planning import build_plan_context

    data = input_data(metadata={
        "planning_policy": {"max_tasks": 4},
        "capabilities": [],
        "authorized_capabilities": [],
        "client_capabilities": [],
        "completed_task_results": {
            "T1": {"answer": "completed", "api_key": "private"},
        },
        "replan_reason": "task T2 failed",
    })
    context, _ = build_plan_context(data)

    assert context["completed_task_results"]["T1"]["answer"] == "completed"
    assert context["completed_task_results"]["T1"]["api_key"] != "private"
    assert context["replan_reason"] == "task T2 failed"


def test_normalized_plan_preserves_verification_requirement_for_replanning():
    request = PlanRequest(
        run_id="run-1",
        session_id="sess-1",
        original_query="verify the result",
        attempt=1,
        runtime_context={},
        available_agents=(),
        planning_policy={},
    )

    normalized = normalize_plan_output(
        raw_plan(plan_task("T1", verify_output=True)),
        request,
    )

    assert normalized.data["plan"][0]["verify_output"] is True
