import asyncio
from datetime import datetime, timezone

import pytest

from application.conversation.context_snapshot import ContextSnapshot
from application.orchestration.orchestrator import AgentDescriptor, MultiAgentOrchestrator, OrchestrationError, OrchestrationInput, OrchestrationPhase, OrchestrationPolicy
from application.orchestration.planning import PlanOutput
from application.orchestration.task_dispatcher import AgentTaskDispatcher
from application.runtime.resource_lock import ResourceLockManager
from application.runtime.task_observability import TaskObservability
from application.runtime.task_result_aggregator import AggregationStatus, TaskResultAggregator
from clients.agents.agent_base import AgentResult, AgentStatus
from domain.runtime.task_dag import AgentTaskStatus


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
            AgentDescriptor(name="task_llm", description="answer"),
            AgentDescriptor(name="task_rag", description="research"),
        ),
        "policy": OrchestrationPolicy(),
        "metadata": {"planning_policy": {"max_tasks": 4}, "capabilities": []},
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


def raw_plan(*tasks):
    return {"completed": False, "plan": list(tasks), "reasoning": "split work"}


def success():
    return AgentResult(AgentStatus.SUCCESS, "answer", metadata={"quality_score": 1.0})


class FakeAgent:
    def __init__(self, result_factory=None, observe=None):
        self.result_factory = result_factory or (lambda task_id: success())
        self.observe = observe
        self.calls = []

    async def execute(self, input_data, context, private_context, stream_callback=None):
        task_id = input_data.get("task_id")
        self.calls.append(task_id)
        if self.observe is not None:
            await self.observe(task_id)
        return self.result_factory(task_id)


def dispatcher_for(llm, rag=None, **kwargs):
    agents = {"task_llm": llm}
    if rag is not None:
        agents["task_rag"] = rag
    return AgentTaskDispatcher(
        "run-1",
        agents,
        session_id="sess-1",
        runtime_context={
            "run_id": "run-1",
            "session_id": "sess-1",
            "owner_id": "owner-1",
            "client_id": "client-1",
            "authorized_capabilities": [],
            "original_query": "compare two sources",
        },
        context_snapshot=snapshot(),
        **kwargs,
    )


async def gather_async(*coroutines):
    return await asyncio.gather(*coroutines)


def test_orchestrator_dispatches_validated_dag_without_agent_coupling_in_scheduler():
    active = 0
    peak = 0
    started = []

    async def observe(task_id):
        nonlocal active, peak
        started.append(task_id)
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.01)
        active -= 1

    llm = FakeAgent(observe=observe)
    rag = FakeAgent(observe=observe)
    dispatcher = dispatcher_for(llm, rag)
    observability = TaskObservability()
    data = input_data()
    orch = MultiAgentOrchestrator(
        planner=lambda request: PlanOutput(raw_plan(plan_task("T1"), plan_task("T2", "rag"))),
        dispatcher=dispatcher,
        observability=observability,
        session_id="sess-1",
    )

    dag = asyncio.run(orch.plan(data))
    validated = asyncio.run(orch.validate(data, dag))
    execution = asyncio.run(orch.dispatch(data, validated))

    assert orch.phase == OrchestrationPhase.AGGREGATE
    assert peak == 2
    assert set(started) == {"T1", "T2"}
    assert execution.completed
    assert all(task.status == AgentTaskStatus.SUCCEEDED for task in execution.dag.tasks)
    assert orch.dag is execution.dag
    assert orch.run_state.phase == OrchestrationPhase.AGGREGATE
    assert orch.run_state.completed is True
    assert orch.run_state.waiting_task_ids == ()
    assert [item.task_id for item in orch.run_state.tasks] == ["T1", "T2"]
    event_types = {event.event_type for event in observability.events("run-1")}
    assert {"task_queued", "task_started", "task_completed"} <= event_types


def test_dependents_only_run_after_upstream_success():
    started = []
    llm = FakeAgent(observe=lambda task_id: asyncio.sleep(0, result=started.append(task_id)))
    rag = FakeAgent(observe=lambda task_id: asyncio.sleep(0, result=started.append(task_id)))
    data = input_data(policy=OrchestrationPolicy(require_parallel_benefit=False))
    orch = MultiAgentOrchestrator(
        planner=lambda request: PlanOutput(raw_plan(
            plan_task("T1"),
            plan_task("T2", "rag", dependencies=("T1",)),
        )),
        dispatcher=dispatcher_for(llm, rag),
        session_id="sess-1",
    )

    dag = asyncio.run(orch.plan(data))
    validated = asyncio.run(orch.validate(data, dag))
    execution = asyncio.run(orch.dispatch(data, validated))

    assert started == ["T1", "T2"]
    assert all(task.status == AgentTaskStatus.SUCCEEDED for task in execution.dag.tasks)


def test_handler_caches_attempts_and_retry_uses_new_attempt_key():
    llm_calls = []

    def result_factory(task_id):
        llm_calls.append(task_id)
        if task_id == "T1" and llm_calls.count("T1") == 1:
            return AgentResult(AgentStatus.FAILURE, None, "provider timeout", metadata={"error_code": "provider_timeout"})
        return success()

    dispatcher = dispatcher_for(FakeAgent(result_factory=result_factory), FakeAgent())
    data = input_data()
    orch = MultiAgentOrchestrator(
        planner=lambda request: PlanOutput(raw_plan(
            plan_task("T1", retry_policy={"max_attempts": 2}),
            plan_task("T2", "rag"),
        )),
        dispatcher=dispatcher,
        session_id="sess-1",
    )

    dag = asyncio.run(orch.plan(data))
    validated = asyncio.run(orch.validate(data, dag))
    execution = asyncio.run(orch.dispatch(data, validated))
    handler = orch.dispatch_handler

    assert execution.dag.task_map["T1"].status == AgentTaskStatus.SUCCEEDED
    assert execution.dag.task_map["T1"].retry_count == 1
    assert handler.attempt_keys == {
        ("run-1", "T1", 0),
        ("run-1", "T1", 1),
        ("run-1", "T2", 0),
    }

    before = list(llm_calls)
    results = asyncio.run(gather_async(
        handler(execution.dag.task_map["T1"]),
        handler(execution.dag.task_map["T1"]),
    ))

    assert llm_calls == before
    assert results[0] is results[1]


def test_resource_locks_serialize_tasks_with_the_same_tag():
    active = 0
    peak = 0

    async def observe(task_id):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.01)
        active -= 1

    data = input_data()
    orch = MultiAgentOrchestrator(
        planner=lambda request: PlanOutput(raw_plan(
            plan_task("T1", resource_tags=["shared"]),
            plan_task("T2", "rag", resource_tags=["shared"]),
        )),
        dispatcher=dispatcher_for(FakeAgent(observe=observe), FakeAgent(observe=observe)),
        resource_locks=ResourceLockManager(),
        session_id="sess-1",
    )

    dag = asyncio.run(orch.plan(data))
    validated = asyncio.run(orch.validate(data, dag))
    execution = asyncio.run(orch.dispatch(data, validated))

    assert peak == 1
    assert execution.completed
    assert all(task.status == AgentTaskStatus.SUCCEEDED for task in execution.dag.tasks)


def test_dispatcher_results_are_loadable_by_existing_aggregator():
    dispatcher = dispatcher_for(FakeAgent(), FakeAgent())
    data = input_data()
    orch = MultiAgentOrchestrator(
        planner=lambda request: PlanOutput(raw_plan(plan_task("T1"), plan_task("T2", "rag"))),
        dispatcher=dispatcher,
        session_id="sess-1",
    )

    dag = asyncio.run(orch.plan(data))
    validated = asyncio.run(orch.validate(data, dag))
    execution = asyncio.run(orch.dispatch(data, validated))
    report = asyncio.run(TaskResultAggregator(dispatcher.result_loader()).aggregate(execution.dag))

    assert report.status == AggregationStatus.READY
    assert report.outputs == {"T1": "answer", "T2": "answer"}


def test_dispatch_requires_configured_dispatcher_and_canonical_phase():
    data = input_data()
    orch = MultiAgentOrchestrator(
        planner=lambda request: PlanOutput(raw_plan(plan_task("T1"), plan_task("T2", "rag"))),
    )
    dag = asyncio.run(orch.plan(data))
    validated = asyncio.run(orch.validate(data, dag))

    with pytest.raises(OrchestrationError) as err:
        asyncio.run(orch.dispatch(data, validated))
    assert err.value.code == "dispatcher_not_configured"
