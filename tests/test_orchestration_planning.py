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
    PlanGenerationError,
    normalize_plan_output,
    serialize_dag,
    deserialize_dag,
)
from clients.agents.agent_base import AgentResult, AgentStatus
from domain.runtime.task_dag import AgentTaskDAG, AgentTaskStatus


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
    assert record.normalized_plan["decision_reason"] == "parallel_independent_work"
    assert record.to_metadata()["decision_reason"] == "parallel_independent_work"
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


def test_plan_fails_closed_after_validation_repair_limit():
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
        planner=ScriptedPlanner(PlanOutput(invalid), PlanOutput(invalid)),
    )
    with pytest.raises(OrchestrationError) as err:
        asyncio.run(strict.plan(input_data()))
    assert err.value.code == "invalid_plan"


def test_plan_accepts_sequential_dependency_chain_without_parallel_benefit():
    planner = ScriptedPlanner(PlanOutput(
        raw_plan(plan_task("T1"), plan_task("T2", "rag", dependencies=("T1",))),
    ))
    orch = MultiAgentOrchestrator(planner=planner)

    dag = asyncio.run(orch.plan(input_data()))

    assert dag is not None
    assert tuple(task.task_id for task in dag.tasks) == ("T1", "T2")
    assert dag.task_map["T2"].dependencies == ("T1",)


def test_plan_uses_planner_direct_completion_as_main_agent_result():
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
    assert record.to_metadata()["decision_reason"] == "direct_answer"


def test_normalize_plan_output_preserves_planner_clarification_decision():
    request = PlanRequest(
        run_id="run-1",
        session_id="sess-1",
        original_query="configure the deployment",
        attempt=1,
        runtime_context={},
        available_agents=(),
        planning_policy={},
    )

    mapping_output = normalize_plan_output({
        "completed": True,
        "clarification_required": True,
        "final_answer": "Which deployment environment should I target?",
    }, request)
    agent_output = normalize_plan_output(
        AgentResult(
            AgentStatus.COMPLETE,
            "Which deployment environment should I target?",
            metadata={"clarification_required": True},
        ),
        request,
    )

    assert mapping_output.fallback_reason == "planner_clarification"
    assert mapping_output.metadata["decision_reason"] == "clarification_required"
    assert mapping_output.final_answer == "Which deployment environment should I target?"
    assert agent_output.fallback_reason == "planner_clarification"
    assert agent_output.final_answer == "Which deployment environment should I target?"


def test_planner_completion_and_clarification_are_main_agent_outcomes():
    policy = OrchestrationPolicy()
    for reason, answer in (
        ("planner_completed", "Direct answer"),
        ("planner_clarification", "Which environment should I target?"),
    ):
        orchestrator = MultiAgentOrchestrator(
            policy=policy,
            planner=ScriptedPlanner(PlanOutput(
                fallback_reason=reason,
                final_answer=answer,
            )),
        )

        assert asyncio.run(orchestrator.plan(input_data(policy=policy))) is None
        assert orchestrator.last_plan_record.fallback_reason == reason
        assert orchestrator.last_plan_record.final_answer == answer


def test_plan_rejects_agents_outside_run_allowlist():
    data = input_data(available_agents=(
        AgentDescriptor(name="task_llm", description="answer"),
        AgentDescriptor(name="task_rag", allowed=False),
    ))
    planner = ScriptedPlanner(PlanOutput(raw_plan(plan_task("T1"), plan_task("T2", "rag"))))
    orch = MultiAgentOrchestrator(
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

    assert dag is not None, orch.last_plan_record.attempts[-1].reason if orch.last_plan_record and orch.last_plan_record.attempts else "no plan record"
    record = orch.last_plan_record
    assert record.raw_plan["plan"][0]["arguments"]["api_key"] == "[REDACTED]"
    assert record.normalized_plan["tasks"][0]["input"]["arguments"]["api_key"] == "[REDACTED]"
    assert record.attempts[0].raw_plan["plan"][0]["arguments"]["api_key"] == "[REDACTED]"


def test_dag_snapshot_roundtrip_preserves_pending_and_side_effect_state():
    from dataclasses import replace
    from domain.runtime.task_dag import AgentTaskDAG, AgentTaskStatus

    planner = ScriptedPlanner(PlanOutput(raw_plan(plan_task("T1"), plan_task("T2", "rag"))))
    orchestrator = MultiAgentOrchestrator(planner=planner)
    dag = asyncio.run(orchestrator.plan(input_data()))
    pending = replace(
        dag.task_map["T1"],
        status=AgentTaskStatus.WAITING_HUMAN,
        pending_id="pending-T1",
        execution_subject="client-1",
        side_effect_state="not_started",
        execution_mode="long_running",
        requires_wait=True,
        estimated_duration_seconds=120,
    )
    updated = AgentTaskDAG(dag.run_id, (pending, dag.task_map["T2"]))

    restored = deserialize_dag(serialize_dag(updated, 3))

    assert restored.task_map["T1"].status == AgentTaskStatus.WAITING_HUMAN
    assert restored.task_map["T1"].pending_id == "pending-T1"
    assert restored.task_map["T1"].execution_subject == "client-1"
    assert restored.task_map["T1"].side_effect_state == "not_started"
    assert restored.task_map["T1"].execution_mode == "long_running"
    assert restored.task_map["T1"].requires_wait is True
    assert restored.task_map["T1"].estimated_duration_seconds == 120


def test_orchestrator_restores_waiting_dag_in_resume_phase():
    from dataclasses import replace

    planner = ScriptedPlanner(PlanOutput(raw_plan(plan_task("T1"), plan_task("T2", "rag"))))
    source = MultiAgentOrchestrator(planner=planner)
    data = input_data()
    dag = asyncio.run(source.plan(data))
    waiting = replace(
        dag.task_map["T1"],
        status=AgentTaskStatus.WAITING_HUMAN,
        pending_id="pending-T1",
        execution_subject="client-1",
    )
    snapshot_dag = AgentTaskDAG(dag.run_id, (waiting, dag.task_map["T2"]))

    recovered = MultiAgentOrchestrator(planner=ScriptedPlanner(PlanOutput(raw_plan(plan_task("T1"), plan_task("T2", "rag")))))
    restored = recovered.restore_state(data, snapshot_dag)

    assert recovered.phase == OrchestrationPhase.WAIT
    assert recovered.run_state.run_id == "run-1"
    assert restored.task_map["T1"].status == AgentTaskStatus.WAITING_HUMAN
    assert restored.task_map["T1"].pending_id == "pending-T1"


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



def test_normalize_plan_output_preserves_only_known_decision_reasons():
    request = PlanRequest(
        run_id="run-1",
        session_id="sess-1",
        original_query="compare two sources",
        attempt=1,
        runtime_context={},
        available_agents=(),
        planning_policy={},
    )

    valid = normalize_plan_output(
        raw_plan(plan_task("T1"), plan_task("T2", "rag"), decision_reason="dependency_required"),
        request,
    )
    invalid = normalize_plan_output(
        raw_plan(plan_task("T1"), plan_task("T2", "rag"), decision_reason="delegate_everything"),
        request,
    )

    assert valid.metadata["decision_reason"] == "dependency_required"
    assert "decision_reason" not in invalid.metadata


def test_normalize_plan_output_preserves_decision_reason_from_planning_agent_result():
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
                "input": {"task_id": "T1", "description": "first", "agent_type": "llm", "dependencies": []},
                "dependencies": [],
                "output_schema": {"type": "string"},
            },
            {
                "task_id": "T2",
                "agent_name": "task_rag",
                "input": {"task_id": "T2", "description": "second", "agent_type": "rag", "dependencies": []},
                "dependencies": [],
                "output_schema": {"type": "string"},
            },
        ],
        "decision_reason": "parallel_independent_work",
    }

    output = normalize_plan_output(AgentResult(AgentStatus.SUCCESS, current_plan), request)

    assert output.data["decision_reason"] == "parallel_independent_work"


def test_deserialize_dag_migrates_unversioned_legacy_snapshot():
    legacy = {
        "run_id": "run-1",
        "version": 1,
        "tasks": [{
            "task_id": "a",
            "agent_name": "task_llm",
            "input": {"description": "legacy task"},
        }],
    }

    dag = deserialize_dag(legacy)

    assert dag.run_id == "run-1"
    assert dag.task_map["a"].status == AgentTaskStatus.PENDING
    assert dag.task_map["a"].side_effect_state == "none"
    assert dag.task_map["a"].input_schema == {"type": "object"}


def test_deserialize_dag_rejects_unknown_snapshot_schema_version():
    with pytest.raises(PlanGenerationError):
        deserialize_dag({
            "schema_version": 3,
            "run_id": "run-1",
            "tasks": [],
        })



def test_legacy_task_dag_snapshot_migrates_execution_metadata_defaults():
    planner = ScriptedPlanner(PlanOutput(raw_plan(plan_task("T1"))))
    dag = asyncio.run(MultiAgentOrchestrator(planner=planner).plan(input_data()))
    snapshot = serialize_dag(dag, 1)
    snapshot["schema_version"] = 1
    for task in snapshot["tasks"]:
        task.pop("execution_mode", None)
        task.pop("requires_wait", None)
        task.pop("estimated_duration_seconds", None)

    restored = deserialize_dag(snapshot)

    assert restored.tasks[0].execution_mode == "normal"
    assert restored.tasks[0].requires_wait is False
    assert restored.tasks[0].estimated_duration_seconds is None

def test_explicit_plan_output_normalizes_direct_completion():
    request = PlanRequest(
        run_id="run-1",
        session_id="sess-1",
        original_query="hello",
        attempt=1,
        runtime_context={},
        available_agents=(),
        planning_policy={},
    )

    output = normalize_plan_output(
        PlanOutput({"completed": True, "final_answer": "direct answer"}),
        request,
    )

    assert output.fallback_reason == "planner_completed"
    assert output.final_answer == "direct answer"
    assert output.metadata["decision_reason"] == "direct_answer"

def test_planner_clarification_emits_clarification_lifecycle_event():
    events = []
    orchestrator = MultiAgentOrchestrator(
        planner=lambda request: PlanOutput(
            {"completed": True, "clarification_required": True, "final_answer": "Need details"}
        )
    )
    orchestrator._schedule_run_event = lambda event_type, input_data, **metadata: events.append(
        (event_type, metadata)
    )

    result = asyncio.run(orchestrator.plan(input_data()))

    assert result is None
    assert events[0][0] == "clarification_requested"
    assert events[0][1]["reason_code"] == "planner_clarification"

