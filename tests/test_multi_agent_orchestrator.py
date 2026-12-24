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
    ReplanRecord,
)
from application.orchestration.planning import PlanOutput, build_plan_context
from application.orchestration.task_dispatcher import AgentTaskDispatcher
from application.runtime.task_pending import TaskPendingRegistry
from application.runtime.task_result_aggregator import ResolvedTaskOutput, TaskResultAggregator
from clients.agents.agent_base import AgentResult, AgentStatus
from domain.runtime.task_dag import AgentTask, AgentTaskDAG, AgentTaskStatus, TaskRetryPolicy


def _snapshot(run_id="run-1", session_id="sess-1"):
    return ContextSnapshot(
        session_id=session_id,
        run_id=run_id,
        conversation_version=1,
        generated_at=datetime.now(timezone.utc),
        policy_version="v1",
        context_window_tokens=4096,
        input_tokens=10,
        history_tokens=0,
        conversation_history=(),
        source_message_ids=(),
    )


def _input(**overrides):
    data = dict(
        run_id="run-1",
        session_id="sess-1",
        original_query="summarize and analyze",
        context_snapshot=_snapshot(),
        available_agents=(
            AgentDescriptor(name="planner", description="plans", capabilities=("plan",)),
            AgentDescriptor(name="researcher", description="research", capabilities=("search",)),
        ),
        policy=OrchestrationPolicy(),
        llm_budget={"max_tokens": 1000},
        cancel_signal=None,
        metadata={"source": "test"},
    )
    data.update(overrides)
    return OrchestrationInput(**data)


def test_planner_orchestrator_dispatcher_scheduler_pipeline_runs_parallel_and_respects_dependencies():
    async def run():
        gate = asyncio.Event()
        state = {"active": 0, "max_active": 0, "dependent_context": None}

        class PipelineAgent:
            def __init__(self, name):
                self.name = name

            async def execute(self, input_data, context, private_context, stream_callback=None):
                task_id = context["task_execution_request"]["task_id"]
                if task_id in {"T1", "T2"}:
                    state["active"] += 1
                    state["max_active"] = max(state["max_active"], state["active"])
                    if state["active"] == 2:
                        gate.set()
                    await asyncio.wait_for(gate.wait(), timeout=1)
                    state["active"] -= 1
                if task_id == "T3":
                    state["dependent_context"] = context.get("dependency_results")
                return AgentResult(AgentStatus.SUCCESS, {"answer": task_id})

        llm = PipelineAgent("task_llm")
        rag = PipelineAgent("task_rag")
        dispatcher = AgentTaskDispatcher(
            "run-pipeline",
            {"task_llm": llm, "task_rag": rag},
            session_id="sess-pipeline",
            runtime_context={
                "run_id": "run-pipeline",
                "session_id": "sess-pipeline",
                "authorized_capabilities": [],
            },
        )
        planner = lambda request: PlanOutput({"completed": False, "plan": [
            {
                "task_id": "T1",
                "description": "independent language task",
                "agent_type": "llm",
                "dependencies": [],
                "timeout_seconds": 60,
                "output_schema": {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"]},
            },
            {
                "task_id": "T2",
                "description": "independent retrieval task",
                "agent_type": "rag",
                "dependencies": [],
                "timeout_seconds": 60,
                "output_schema": {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"]},
            },
            {
                "task_id": "T3",
                "description": "dependent synthesis task",
                "agent_type": "llm",
                "dependencies": ["T1", "T2"],
                "timeout_seconds": 60,
                "output_schema": {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"]},
            },
        ]})
        data = _input(
            run_id="run-pipeline",
            session_id="sess-pipeline",
            context_snapshot=_snapshot("run-pipeline", "sess-pipeline"),
            available_agents=(
                AgentDescriptor(name="task_llm", capabilities=("llm",)),
                AgentDescriptor(name="task_rag", capabilities=("rag",)),
            ),
            policy=OrchestrationPolicy(
                max_tasks=4,
                max_parallel_tasks=2,
                max_parallel_tasks_per_agent=1,
                require_parallel_benefit=True,
            ),
        )
        orchestrator = MultiAgentOrchestrator(
            data.policy,
            planner=planner,
            dispatcher=dispatcher,
            pending_registry=TaskPendingRegistry(),
        )

        dag = await orchestrator.plan(data)
        dag = await orchestrator.validate(data, dag)
        execution = await orchestrator.dispatch(data, dag)
        report = await TaskResultAggregator(dispatcher.result_loader()).aggregate(execution.dag)

        assert report.status == "ready"
        assert state["max_active"] == 2
        assert state["dependent_context"] == {
            "T1": {"answer": "T1"},
            "T2": {"answer": "T2"},
        }
        assert all(execution.dag.task_map[item].status == AgentTaskStatus.SUCCEEDED for item in ("T1", "T2", "T3"))
        assert set(report.outputs) == {"T1", "T2", "T3"}

    asyncio.run(run())


def test_orchestrator_emits_auditable_plan_created_event():
    from application.runtime.task_observability import TaskObservability

    async def run():
        data = _input(
            available_agents=(
                AgentDescriptor(name="task_llm", capabilities=("llm",)),
                AgentDescriptor(name="task_rag", capabilities=("rag",)),
            ),
            policy=OrchestrationPolicy(require_parallel_benefit=False),
        )
        observability = TaskObservability()
        planner = lambda request: PlanOutput({"completed": False, "plan": [
            {
                "task_id": "T1",
                "description": "language task",
                "agent_type": "llm",
                "dependencies": [],
                "timeout_seconds": 60,
                "output_schema": {"type": "string"},
            },
            {
                "task_id": "T2",
                "description": "retrieval task",
                "agent_type": "rag",
                "dependencies": [],
                "timeout_seconds": 60,
                "output_schema": {"type": "string"},
            },
        ]})
        orchestrator = MultiAgentOrchestrator(
            data.policy,
            planner=planner,
            observability=observability,
        )

        await orchestrator.plan(data)
        await asyncio.sleep(0)
        await observability.flush()

        event = next(item for item in observability.events(data.run_id) if item.event_type == "plan_created")
        assert event.metadata["execution_mode"] == "multi_agent"
        assert event.metadata["reason_code"] == "initial_plan_accepted"
        assert event.metadata["task_count"] == 2
        assert event.metadata["plan_version"] == 1

    asyncio.run(run())


def test_orchestrator_emits_safe_fallback_reason_event():
    from application.runtime.task_observability import TaskObservability

    async def run():
        data = _input(
            available_agents=(
                AgentDescriptor(name="task_llm", capabilities=("llm",)),
                AgentDescriptor(name="task_rag", capabilities=("rag",)),
            ),
        )
        observability = TaskObservability()
        orchestrator = MultiAgentOrchestrator(
            data.policy,
            planner=lambda request: PlanOutput(
                fallback_reason="planner_clarification",
                final_answer="Which environment should I target?",
            ),
            observability=observability,
        )

        await orchestrator.plan(data)
        await asyncio.sleep(0)
        await observability.flush()

        event = next(item for item in observability.events(data.run_id) if item.event_type == "orchestration_fallback")
        assert event.metadata["execution_mode"] == "single_agent"
        assert event.metadata["reason_code"] == "planner_clarification"
        assert event.metadata["fallback_reason"] == "planner_clarification"
        assert "final_answer" not in event.metadata

    asyncio.run(run())


def test_orchestrator_rejects_tool_task_without_registered_capability():
    data = _input(
        available_agents=(AgentDescriptor(name="task_mcp", capabilities=("mcp",)),),
        metadata={
            "capabilities": [{
                "id": "mcp.read_file",
                "kind": "mcp",
                "name": "read_file",
                "permission": "file.read",
            }],
        },
    )
    task = AgentTask(
        task_id="T1",
        run_id="run-1",
        agent_name="task_mcp",
        input={"description": "read", "tool_name": "read_file", "permission": "file.read"},
        input_schema={"type": "object"},
        output_schema={"type": "object"},
    )
    dag = AgentTaskDAG(run_id="run-1", tasks=[task])
    context, planning_policy = build_plan_context(data, data.policy)

    with pytest.raises(Exception, match="registered capability"):
        MultiAgentOrchestrator._validate_dag(data, dag, context, planning_policy)


def test_orchestration_input_validates_identity_and_snapshot_binding():
    with pytest.raises(ValueError, match="run_id"):
        _input(run_id="")

    with pytest.raises(ValueError, match="same run and session"):
        _input(context_snapshot=_snapshot(run_id="other-run"))

    with pytest.raises(ValueError, match="unique"):
        _input(available_agents=(AgentDescriptor(name="a"), AgentDescriptor(name="a")))


def test_policy_rejects_invalid_limits():
    with pytest.raises(ValueError, match="max_parallel_tasks"):
        OrchestrationPolicy(max_tasks=2, max_parallel_tasks=3)

    with pytest.raises(ValueError, match="min_tasks_for_orchestration"):
        OrchestrationPolicy(min_tasks_for_orchestration=1)

    with pytest.raises(ValueError, match="max_parallel_tasks_per_agent"):
        OrchestrationPolicy(max_parallel_tasks_per_agent=65)


def test_phase_transitions_follow_lifecycle_contract():
    orch = MultiAgentOrchestrator()
    assert orch.phase == OrchestrationPhase.PLAN

    assert orch.transition_to(OrchestrationPhase.VALIDATE) == OrchestrationPhase.VALIDATE
    assert orch.transition_to(OrchestrationPhase.DISPATCH) == OrchestrationPhase.DISPATCH
    assert orch.transition_to(OrchestrationPhase.WAIT) == OrchestrationPhase.WAIT
    assert orch.transition_to(OrchestrationPhase.RESUME) == OrchestrationPhase.RESUME
    assert orch.transition_to(OrchestrationPhase.AGGREGATE) == OrchestrationPhase.AGGREGATE
    assert orch.transition_to(OrchestrationPhase.VERIFY) == OrchestrationPhase.VERIFY
    assert orch.transition_to(OrchestrationPhase.COMPLETE) == OrchestrationPhase.COMPLETE

    with pytest.raises(OrchestrationError, match="invalid orchestration phase transition"):
        orch.transition_to(OrchestrationPhase.PLAN)


def test_invalid_phase_transition_is_rejected():
    orch = MultiAgentOrchestrator()
    with pytest.raises(OrchestrationError) as err:
        orch.transition_to(OrchestrationPhase.AGGREGATE)
    assert err.value.code == "invalid_phase_transition"
    assert err.value.phase == OrchestrationPhase.PLAN


def test_simple_task_does_not_force_multi_agent_orchestration():
    data = _input()
    orch = MultiAgentOrchestrator()

    assert orch.select_execution_mode(data, planned_task_count=1) == "single_agent"
    assert orch.should_orchestrate(data, planned_task_count=1) is False
    assert orch.should_orchestrate(data, planned_task_count=2) is True


def test_selection_conditions_require_enabled_policy_and_multiple_allowed_agents():
    orch = MultiAgentOrchestrator()
    disabled = _input(policy=OrchestrationPolicy(enabled=False))
    single = _input(available_agents=(AgentDescriptor(name="solo"),))

    assert orch.select_execution_mode(disabled, planned_task_count=3) == "single_agent"
    assert orch.select_execution_mode(single, planned_task_count=3) == "single_agent"


def test_begin_replan_records_reason_and_transitions():
    orch = MultiAgentOrchestrator()
    orch.transition_to(OrchestrationPhase.VALIDATE)

    record = orch.begin_replan("invalid dependency", failed_task_ids=("task-a",), metadata={"attempt": 1})

    assert isinstance(record, ReplanRecord)
    assert record.version == 1
    assert record.reason == "invalid dependency"
    assert record.previous_phase == OrchestrationPhase.VALIDATE
    assert record.failed_task_ids == ("task-a",)
    assert orch.phase == OrchestrationPhase.REPLAN
    assert orch.replan_records == (record,)

    orch.transition_to(OrchestrationPhase.PLAN)
    orch.transition_to(OrchestrationPhase.VALIDATE)
    record2 = orch.begin_replan("retry planning")
    assert record2.version == 2
    assert record2.previous_phase == OrchestrationPhase.VALIDATE


def test_terminal_result_contracts():
    data = _input()
    orch = MultiAgentOrchestrator()
    result = orch.complete(
        data,
        dag=None,
        task_results=(),
        aggregation=None,
        final_answer="done",
        used_orchestration=False,
        fallback_reason="simple task",
    )
    assert result.phase == OrchestrationPhase.COMPLETE
    assert result.final_answer == "done"
    assert result.used_orchestration is False
    assert result.fallback_reason == "simple task"
    assert result.run_id == "run-1"


def test_fail_and_cancel_require_error_code_and_become_terminal():
    data = _input()

    orch = MultiAgentOrchestrator()
    failed = orch.fail(data, code="planner_failed", message="planner exploded")
    assert failed.phase == OrchestrationPhase.FAIL
    assert failed.error_code == "planner_failed"
    with pytest.raises(OrchestrationError, match="invalid orchestration phase transition"):
        orch.transition_to(OrchestrationPhase.PLAN)

    orch2 = MultiAgentOrchestrator()
    cancelled = orch2.cancel(data, message="user cancelled")
    assert cancelled.phase == OrchestrationPhase.CANCEL
    assert cancelled.error_code == "cancelled"

    with pytest.raises(OrchestrationError, match="already terminal"):
        orch2.fail(data, code="late", message="too late")


def test_cancel_signal_supports_event_and_callable():
    event = asyncio.Event()
    data_event = _input(cancel_signal=event)
    orch = MultiAgentOrchestrator()
    assert orch.is_cancelled(data_event) is False
    event.set()
    assert orch.is_cancelled(data_event) is True

    flag = {"value": False}
    data_callable = _input(cancel_signal=lambda: flag["value"])
    assert orch.is_cancelled(data_callable) is False
    flag["value"] = True
    assert orch.is_cancelled(data_callable) is True


def test_orchestrator_resume_uses_scheduler_pending_claim_and_restores_task():
    from application.runtime.task_dag_scheduler import TaskExecutionOutcome
    from application.runtime.task_pending import TaskPendingRegistry
    from domain.runtime.task_dag import AgentTask, AgentTaskDAG, AgentTaskStatus

    registry = TaskPendingRegistry()

    async def dispatch(item):
        return TaskExecutionOutcome(
            AgentTaskStatus.WAITING_HUMAN,
            pending_id="pending-T1",
            agent_name=item.agent_name,
            execution_subject="run-1",
            pending_kind="tool_approval",
            pending_payload={"kind": "tool_approval"},
        )

    orch = MultiAgentOrchestrator(
        dispatcher=type("Dispatcher", (), {"dispatch": staticmethod(dispatch)})(),
        pending_registry=registry,
    )
    orch.transition_to(OrchestrationPhase.VALIDATE)
    orch.transition_to(OrchestrationPhase.DISPATCH)
    data = _input()
    dag = AgentTaskDAG("run-1", (
        AgentTask(task_id="T1", run_id="run-1", agent_name="planner", input={"description": "wait"}, input_schema={"type": "object"}),
    ))
    execution = asyncio.run(orch.dispatch(data, dag))
    pending = asyncio.run(registry.get("pending-T1"))

    async def resume_handler(item, registered, decision, payload):
        return TaskExecutionOutcome(AgentTaskStatus.SUCCEEDED, result_ref="result://T1-resumed")

    resumed = asyncio.run(orch.resume(
        data,
        execution.dag,
        pending_id=pending.pending_id,
        subject=pending.execution_subject,
        decision="approve",
        decision_id="decision-1",
        handler=resume_handler,
    ))

    assert resumed.dag.task_map["T1"].status == AgentTaskStatus.SUCCEEDED
    assert orch.phase == OrchestrationPhase.RESUME


def test_orchestrator_reconciles_expired_and_interrupted_pending_tasks_without_touching_active_pending():
    import time

    from application.runtime.task_pending import TaskPendingRegistry
    from domain.runtime.task_dag import AgentTask, AgentTaskDAG, AgentTaskStatus

    async def run():
        source = TaskPendingRegistry()
        await source.register(
            "run-1", "T1", "planner", "pending-expired", "run-1",
            "operation_approval", {}, time.time() + 0.01,
        )
        await source.register(
            "run-1", "T2", "planner", "pending-active", "run-1",
            "operation_approval", {}, time.time() + 60,
        )
        await source.register(
            "run-1", "T3", "planner", "pending-interrupted", "run-1",
            "operation_approval", {"effect": "non_idempotent_write"}, time.time() + 60,
        )
        await source.claim_decision(
            "run-1", "T3", "planner", "pending-interrupted", "run-1",
            "approve", "decision-interrupted",
        )
        await asyncio.sleep(0.02)
        snapshot = await source.snapshot_run("run-1")
        restored_registry = TaskPendingRegistry()
        restored = await restored_registry.restore_run("run-1", snapshot)

        dag = AgentTaskDAG("run-1", tuple(
            AgentTask(
                task_id=task_id,
                run_id="run-1",
                agent_name="planner",
                input={"description": task_id},
                input_schema={"type": "object"},
                status=AgentTaskStatus.WAITING_HUMAN,
                pending_id=pending_id,
                execution_subject="run-1",
            )
            for task_id, pending_id in (
                ("T1", "pending-expired"),
                ("T2", "pending-active"),
                ("T3", "pending-interrupted"),
            )
        ))
        orchestrator = MultiAgentOrchestrator(pending_registry=restored_registry)
        reconciled = await orchestrator.reconcile_pending_records(
            _input(),
            dag,
            restored,
        )

        assert reconciled.task_map["T1"].status == AgentTaskStatus.FAILED
        assert reconciled.task_map["T1"].error == "pending_expired"
        assert reconciled.task_map["T2"].status == AgentTaskStatus.WAITING_HUMAN
        assert reconciled.task_map["T3"].status == AgentTaskStatus.FAILED
        assert reconciled.task_map["T3"].error == "pending_interrupted"
        assert reconciled.task_map["T3"].side_effect_state == "uncertain"
        assert orchestrator.run_state.waiting_task_ids == ("T2",)

    asyncio.run(run())


def test_replan_preserves_completed_outputs_and_replans_only_unfinished_required_work():
    from application.orchestration.planning import PlanOutput
    from application.runtime.task_dag_scheduler import TaskExecutionOutcome
    from application.runtime.task_result_aggregator import ResolvedTaskOutput
    from domain.runtime.task_dag import AgentTaskStatus

    calls = []
    captured = []

    async def planner(request):
        calls.append(request)
        if len(calls) == 1:
            plan_data = {
                "completed": False,
                "reasoning": "initial decomposition",
                "plan": [
                    {
                        "task_id": "T1",
                        "description": "completed work",
                        "agent_type": "llm",
                        "dependencies": [],
                        "retry_policy": {"max_attempts": 1, "backoff_seconds": 0, "max_backoff_seconds": 0},
                        "timeout_seconds": 300,
                        "output_schema": {"type": "string"},
                    },
                    {
                        "task_id": "T2",
                        "description": "failed work",
                        "agent_type": "rag",
                        "dependencies": [],
                        "retry_policy": {"max_attempts": 1, "backoff_seconds": 0, "max_backoff_seconds": 0},
                        "timeout_seconds": 200,
                        "output_schema": {"type": "string"},
                    },
                ],
            }
        else:
            captured.append(request.runtime_context["replan_context"])
            plan_data = {
                "completed": False,
                "reasoning": "replace only unfinished work",
                "plan": [
                    {
                        "task_id": "T3",
                        "description": "replacement work",
                        "agent_type": "llm",
                        "dependencies": [],
                        "timeout_seconds": 100,
                        "output_schema": {"type": "string"},
                    }
                ],
            }
        return PlanOutput(data=plan_data)

    class Dispatcher:
        async def dispatch(self, item):
            if item.task_id == "T1":
                return TaskExecutionOutcome(AgentTaskStatus.SUCCEEDED, result_ref="result://T1")
            return TaskExecutionOutcome(AgentTaskStatus.FAILED, error="provider_timeout")

        def result_loader(self):
            async def load(result_ref):
                return ResolvedTaskOutput("run-1", "T1", result_ref, "completed output")
            return load

    policy = OrchestrationPolicy(
        max_tasks=4,
        total_timeout_seconds=600,
        require_parallel_benefit=False,
    )
    data = _input(
        available_agents=(
            AgentDescriptor(name="task_llm"),
            AgentDescriptor(name="task_rag"),
        ),
        policy=policy,
    )
    orchestrator = MultiAgentOrchestrator(planner=planner, dispatcher=Dispatcher())
    planned = asyncio.run(orchestrator.plan(data))
    validated = asyncio.run(orchestrator.validate(data, planned))
    execution = asyncio.run(orchestrator.dispatch(data, validated))

    assert execution.dag.task_map["T1"].status == AgentTaskStatus.SUCCEEDED
    assert execution.dag.task_map["T2"].status == AgentTaskStatus.FAILED

    replanned = asyncio.run(orchestrator.replan(data, execution.dag, "provider timeout"))

    assert tuple(task.task_id for task in replanned.tasks) == ("T1", "T3")
    assert replanned.task_map["T1"].result_ref == "result://T1"
    assert replanned.task_map["T1"].status == AgentTaskStatus.SUCCEEDED
    assert replanned.task_map["T3"].status == AgentTaskStatus.PENDING
    assert captured[0]["completed_results"][0]["output"] == "completed output"
    assert captured[0]["unfinished_tasks"][0]["task_id"] == "T2"
    assert captured[0]["remaining_budget"]["max_tasks"] == 3
    assert orchestrator.replan_records[0].metadata["before_plan_version"] == 1
    assert orchestrator.replan_records[0].metadata["after_plan_version"] == 2
    assert orchestrator.phase == OrchestrationPhase.DISPATCH


def test_orchestrator_cancel_execution_drains_scheduler_and_preserves_uncertain_write():
    from application.runtime.task_dag_scheduler import TaskExecutionOutcome
    from domain.runtime.task_dag import AgentTask, AgentTaskDAG, AgentTaskStatus

    async def run():
        started = asyncio.Event()

        async def dispatch(item):
            started.set()
            await asyncio.Event().wait()
            return TaskExecutionOutcome(AgentTaskStatus.SUCCEEDED, result_ref="result://write")

        orchestrator = MultiAgentOrchestrator(
            dispatcher=type("Dispatcher", (), {"dispatch": staticmethod(dispatch)})()
        )
        orchestrator.transition_to(OrchestrationPhase.VALIDATE)
        orchestrator.transition_to(OrchestrationPhase.DISPATCH)
        data = _input()
        dag = AgentTaskDAG("run-1", (
            AgentTask(
                task_id="write",
                run_id="run-1",
                agent_name="task_llm",
                input={"description": "write", "effect": "non_idempotent_write"},
                timeout_seconds=30,
                input_schema={"type": "object"},
            ),
        ))
        dispatch_task = asyncio.create_task(orchestrator.dispatch(data, dag))
        await started.wait()
        result = await orchestrator.cancel_execution(data, dag)
        with pytest.raises(asyncio.CancelledError):
            await dispatch_task
        return result

    result = asyncio.run(run())
    assert result.phase == OrchestrationPhase.CANCEL
    assert result.dag.task_map["write"].status == AgentTaskStatus.CANCELLED
    assert result.dag.task_map["write"].side_effect_state == "uncertain"


def test_orchestrator_cancel_signal_cancels_active_scheduler_run():
    from application.runtime.task_dag_scheduler import TaskExecutionOutcome
    from domain.runtime.task_dag import AgentTask, AgentTaskDAG, AgentTaskStatus

    async def run():
        started = asyncio.Event()
        cancel_signal = asyncio.Event()

        async def dispatch(item):
            started.set()
            await asyncio.Event().wait()
            return TaskExecutionOutcome(AgentTaskStatus.SUCCEEDED, result_ref="result://T1")

        orchestrator = MultiAgentOrchestrator(
            dispatcher=type("Dispatcher", (), {"dispatch": staticmethod(dispatch)})()
        )
        orchestrator.transition_to(OrchestrationPhase.VALIDATE)
        orchestrator.transition_to(OrchestrationPhase.DISPATCH)
        data = _input(cancel_signal=cancel_signal)
        dag = AgentTaskDAG("run-1", (
            AgentTask(
                task_id="T1",
                run_id="run-1",
                agent_name="task_llm",
                input={"description": "wait"},
                timeout_seconds=30,
                input_schema={"type": "object"},
            ),
        ))
        dispatch_task = asyncio.create_task(orchestrator.dispatch(data, dag))
        await started.wait()
        cancel_signal.set()
        with pytest.raises(OrchestrationError, match="cancelled"):
            await dispatch_task
        return orchestrator

    orchestrator = asyncio.run(run())
    assert orchestrator.phase == OrchestrationPhase.CANCEL
    assert orchestrator.run_state.tasks[0].status.value == "cancelled"


def test_output_validation_repair_does_not_consume_task_retry_attempts():
    async def run():
        task = AgentTask(
            task_id="T1",
            run_id="run-validation",
            agent_name="task_llm",
            input={"required": True},
            input_schema={"type": "object"},
            status=AgentTaskStatus.SUCCEEDED,
            result_ref="result://T1",
            retry_policy=TaskRetryPolicy(max_attempts=1),
            output_schema={
                "type": "object",
                "properties": {"answer": {"type": "string"}},
                "required": ["answer"],
            },
        )
        dag = AgentTaskDAG("run-validation", (task,))
        aggregator = TaskResultAggregator(
            lambda result_ref: ResolvedTaskOutput(
                run_id="run-validation",
                task_id="T1",
                result_ref=result_ref,
                value={},
            )
        )

        report = await aggregator.aggregate(dag)

        assert report.failures["T1"] == "task output is missing required fields"
        assert report.retryable_task_ids == ("T1",)

    asyncio.run(run())


def test_replan_budget_counts_started_tasks_cancelled_without_failure():
    from application.runtime.task_dag_scheduler import TaskExecutionOutcome
    from domain.runtime.task_dag import AgentTaskStatus

    calls = []

    async def planner(request):
        calls.append(request)
        return PlanOutput(data={
            "completed": False,
            "reasoning": "initial plan",
            "plan": [
                {
                    "task_id": task_id,
                    "description": task_id,
                    "agent_type": agent_type,
                    "input_schema": {"type": "object"},
                    "dependencies": [],
                    "retry_policy": {"max_attempts": 1, "backoff_seconds": 0, "max_backoff_seconds": 0},
                    "timeout_seconds": 10,
                    "output_schema": {"type": "string"},
                }
                for task_id, agent_type in (("T1", "llm"), ("T2", "rag"), ("T3", "llm"))
            ],
        })

    class Dispatcher:
        async def dispatch(self, item):
            if item.task_id == "T1":
                return TaskExecutionOutcome(AgentTaskStatus.SUCCEEDED, result_ref="result://T1")
            if item.task_id == "T2":
                return TaskExecutionOutcome(AgentTaskStatus.FAILED, error="provider_timeout")
            return TaskExecutionOutcome(AgentTaskStatus.CANCELLED)

        def result_loader(self):
            async def load(result_ref):
                return ResolvedTaskOutput("run-1", "T1", result_ref, "completed output")
            return load

    data = _input(
        available_agents=(AgentDescriptor(name="task_llm"), AgentDescriptor(name="task_rag")),
        policy=OrchestrationPolicy(max_tasks=4, total_timeout_seconds=60, require_parallel_benefit=False),
        metadata={"planning_policy": {"max_total_attempts": 3}},
    )
    orchestrator = MultiAgentOrchestrator(planner=planner, dispatcher=Dispatcher())

    async def run():
        planned = await orchestrator.plan(data)
        validated = await orchestrator.validate(data, planned)
        execution = await orchestrator.dispatch(data, validated)
        with pytest.raises(OrchestrationError, match="replan execution budget is exhausted"):
            await orchestrator.replan(
                data,
                execution.dag,
                "provider timeout",
                failed_task_ids=("T2", "T3"),
                failure_reasons={"T2": "provider_timeout"},
            )

    asyncio.run(run())

    assert len(calls) == 1


def test_parallel_child_agents_share_one_run_llm_request_budget():
    from application.runtime.llm_budget import LLMCallBudget

    class TokenCounter:
        def count_messages(self, messages, model_id=None):
            return 2

        def count_text(self, value, model_id=None):
            return 2

    class BudgetAgent:
        async def execute(self, input_data, context, private_context, stream_callback=None):
            budget = context["llm_budget"]
            task_id = context["task_execution_request"]["task_id"]

            async def invoke():
                await asyncio.sleep(0.01)
                return task_id

            response = await budget.execute(
                [{"role": "user", "content": task_id}],
                invoke,
                "model-a",
            )
            return AgentResult(AgentStatus.SUCCESS, {"response": response})

    async def run():
        budget = LLMCallBudget(
            TokenCounter(),
            allowed_model_ids=["model-a"],
            max_requests=2,
            max_total_tokens=32,
            max_concurrency=2,
            max_output_tokens=4,
        )
        dispatcher = AgentTaskDispatcher(
            "run-budget",
            {"task_llm": BudgetAgent(), "task_rag": BudgetAgent()},
            session_id="session-budget",
            runtime_context={
                "run_id": "run-budget",
                "session_id": "session-budget",
                "authorized_capabilities": [],
            },
            llm_budget=budget,
        )
        planner = lambda request: PlanOutput({"completed": False, "plan": [
            {
                "task_id": "T1",
                "description": "first independent model task",
                "agent_type": "llm",
                "dependencies": [],
                "timeout_seconds": 60,
                "output_schema": {"type": "object", "properties": {"response": {"type": "string"}}, "required": ["response"]},
            },
            {
                "task_id": "T2",
                "description": "second independent model task",
                "agent_type": "rag",
                "dependencies": [],
                "timeout_seconds": 60,
                "output_schema": {"type": "object", "properties": {"response": {"type": "string"}}, "required": ["response"]},
            },
        ]})
        data = _input(
            run_id="run-budget",
            session_id="session-budget",
            context_snapshot=_snapshot("run-budget", "session-budget"),
            available_agents=(
                AgentDescriptor(name="task_llm", capabilities=("llm",)),
                AgentDescriptor(name="task_rag", capabilities=("rag",)),
            ),
            policy=OrchestrationPolicy(
                max_tasks=2,
                max_parallel_tasks=2,
                max_parallel_tasks_per_agent=1,
                require_parallel_benefit=True,
            ),
        )
        orchestrator = MultiAgentOrchestrator(
            data.policy,
            planner=planner,
            dispatcher=dispatcher,
            pending_registry=TaskPendingRegistry(),
        )

        dag = await orchestrator.plan(data)
        dag = await orchestrator.validate(data, dag)
        execution = await orchestrator.dispatch(data, dag)

        assert all(execution.dag.task_map[task_id].status == AgentTaskStatus.SUCCEEDED for task_id in ("T1", "T2"))
        assert budget.snapshot()["requests"] == 2
        assert budget.snapshot()["used_tokens"] == 8
        assert budget.snapshot()["active_calls"] == 0

    asyncio.run(run())


def test_parallel_child_agents_cannot_exceed_shared_run_request_budget():
    from application.runtime.llm_budget import LLMBudgetExceededError, LLMCallBudget

    class TokenCounter:
        def count_messages(self, messages, model_id=None):
            return 2

        def count_text(self, value, model_id=None):
            return 2

    class BudgetAgent:
        async def execute(self, input_data, context, private_context, stream_callback=None):
            budget = context["llm_budget"]
            task_id = context["task_execution_request"]["task_id"]

            async def invoke():
                await asyncio.sleep(0.01)
                return task_id

            try:
                response = await budget.execute(
                    [{"role": "user", "content": task_id}],
                    invoke,
                    "model-a",
                )
            except LLMBudgetExceededError as error:
                return AgentResult(AgentStatus.FAILURE, None, str(error))
            return AgentResult(AgentStatus.SUCCESS, {"response": response})

    async def run():
        budget = LLMCallBudget(
            TokenCounter(),
            allowed_model_ids=["model-a"],
            max_requests=1,
            max_total_tokens=32,
            max_concurrency=2,
            max_output_tokens=4,
        )
        dispatcher = AgentTaskDispatcher(
            "run-budget-limit",
            {"task_llm": BudgetAgent(), "task_rag": BudgetAgent()},
            session_id="session-budget-limit",
            runtime_context={
                "run_id": "run-budget-limit",
                "session_id": "session-budget-limit",
                "authorized_capabilities": [],
            },
            llm_budget=budget,
        )
        planner = lambda request: PlanOutput({"completed": False, "plan": [
            {
                "task_id": "T1",
                "description": "first independent model task",
                "agent_type": "llm",
                "dependencies": [],
                "timeout_seconds": 60,
                "output_schema": {"type": "object", "properties": {"response": {"type": "string"}}, "required": ["response"]},
            },
            {
                "task_id": "T2",
                "description": "second independent model task",
                "agent_type": "rag",
                "dependencies": [],
                "timeout_seconds": 60,
                "output_schema": {"type": "object", "properties": {"response": {"type": "string"}}, "required": ["response"]},
            },
        ]})
        data = _input(
            run_id="run-budget-limit",
            session_id="session-budget-limit",
            context_snapshot=_snapshot("run-budget-limit", "session-budget-limit"),
            available_agents=(
                AgentDescriptor(name="task_llm", capabilities=("llm",)),
                AgentDescriptor(name="task_rag", capabilities=("rag",)),
            ),
            policy=OrchestrationPolicy(
                max_tasks=2,
                max_parallel_tasks=2,
                max_parallel_tasks_per_agent=1,
                require_parallel_benefit=True,
            ),
        )
        orchestrator = MultiAgentOrchestrator(
            data.policy,
            planner=planner,
            dispatcher=dispatcher,
            pending_registry=TaskPendingRegistry(),
        )

        dag = await orchestrator.plan(data)
        dag = await orchestrator.validate(data, dag)
        execution = await orchestrator.dispatch(data, dag)
        statuses = [execution.dag.task_map[task_id].status for task_id in ("T1", "T2")]

        assert statuses.count(AgentTaskStatus.SUCCEEDED) == 1
        assert statuses.count(AgentTaskStatus.FAILED) == 1
        assert budget.snapshot()["requests"] == 1
        assert budget.snapshot()["active_calls"] == 0

    asyncio.run(run())
