import asyncio

import pytest

from application.runtime.task_dag_scheduler import TaskDAGScheduler, TaskExecutionOutcome
from domain.runtime.task_dag import AgentTask, AgentTaskDAG, AgentTaskStatus, TaskRetryPolicy


def task(task_id, dependencies=(), priority=0, timeout_seconds=1, retry_policy=None, agent_name="task_llm"):
    return AgentTask(
        task_id=task_id,
        run_id="run-1",
        agent_name=agent_name,
        input={"description": task_id},
        dependencies=dependencies,
        priority=priority,
        timeout_seconds=timeout_seconds,
        retry_policy=retry_policy or TaskRetryPolicy(),
        input_schema={"type": "object"},
    )


def dag(*tasks):
    return AgentTaskDAG("run-1", tuple(tasks))


def success(task_id):
    return TaskExecutionOutcome(AgentTaskStatus.SUCCEEDED, result_ref=f"result://{task_id}")


def test_scheduler_runs_independent_tasks_concurrently_and_respects_limit():
    active = 0
    peak = 0

    async def handler(item):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.01)
        active -= 1
        return success(item.task_id)

    result = asyncio.run(TaskDAGScheduler(max_concurrency=2).execute(
        dag(task("a"), task("b"), task("c")), handler
    ))

    assert peak == 2
    assert result.completed
    assert all(item.status == AgentTaskStatus.SUCCEEDED for item in result.dag.tasks)


def test_scheduler_limits_concurrency_per_agent_without_blocking_other_agents():
    active = {}
    peak = {}
    total_peak = 0

    async def handler(item):
        nonlocal total_peak
        active[item.agent_name] = active.get(item.agent_name, 0) + 1
        peak[item.agent_name] = max(peak.get(item.agent_name, 0), active[item.agent_name])
        total_peak = max(total_peak, sum(active.values()))
        await asyncio.sleep(0.02)
        active[item.agent_name] -= 1
        return success(item.task_id)

    result = asyncio.run(TaskDAGScheduler(
        max_concurrency=2,
        max_concurrency_per_agent=1,
    ).execute(
        dag(
            task("a1", agent_name="task_llm"),
            task("a2", agent_name="task_llm"),
            task("b1", agent_name="task_rag"),
        ),
        handler,
    ))

    assert peak == {"task_llm": 1, "task_rag": 1}
    assert total_peak == 2
    assert result.completed


def test_scheduler_never_runs_dependents_before_success():
    started = []

    async def handler(item):
        started.append(item.task_id)
        return success(item.task_id)

    result = asyncio.run(TaskDAGScheduler().execute(
        dag(task("a"), task("b", ("a",))), handler
    ))

    assert started == ["a", "b"]
    assert result.completed


def test_failed_dependency_skips_descendants_but_keeps_independent_work():
    started = []

    async def handler(item):
        started.append(item.task_id)
        if item.task_id == "a":
            return TaskExecutionOutcome(AgentTaskStatus.FAILED, error="provider_error")
        return success(item.task_id)

    result = asyncio.run(TaskDAGScheduler().execute(
        dag(task("a"), task("b", ("a",)), task("c")), handler
    ))

    assert set(started) == {"a", "c"}
    assert result.dag.task_map["b"].status == AgentTaskStatus.SKIPPED
    assert result.dag.task_map["c"].status == AgentTaskStatus.SUCCEEDED


def test_scheduler_retries_timeouts_with_bounded_attempts():
    calls = 0

    async def handler(item):
        nonlocal calls
        calls += 1
        if calls == 1:
            await asyncio.sleep(0.03)
        return success(item.task_id)

    item = task("a", timeout_seconds=0.01, retry_policy=TaskRetryPolicy(max_attempts=2))
    result = asyncio.run(TaskDAGScheduler().execute(dag(item), handler))

    assert calls == 2
    assert result.dag.task_map["a"].status == AgentTaskStatus.SUCCEEDED
    assert result.dag.task_map["a"].retry_count == 1


def test_scheduler_returns_when_task_waits_for_human_or_client():
    started = []

    async def handler(item):
        started.append(item.task_id)
        status = AgentTaskStatus.WAITING_HUMAN if item.task_id == "a" else AgentTaskStatus.SUCCEEDED
        return TaskExecutionOutcome(
            status,
            result_ref="pending://a" if status == AgentTaskStatus.SUCCEEDED else None,
            pending_id="pending-a" if status == AgentTaskStatus.WAITING_HUMAN else None,
            agent_name="task_llm" if status == AgentTaskStatus.WAITING_HUMAN else None,
            execution_subject="client-1" if status == AgentTaskStatus.WAITING_HUMAN else None,
            pending_kind="operation_approval" if status == AgentTaskStatus.WAITING_HUMAN else None,
            pending_payload={"tool": "write"} if status == AgentTaskStatus.WAITING_HUMAN else None,
        )

    result = asyncio.run(TaskDAGScheduler().execute(
        dag(task("a"), task("b", ("a",))), handler
    ))

    assert started == ["a"]
    assert result.waiting_task_ids == ("a",)
    assert result.dag.task_map["b"].status == AgentTaskStatus.PENDING


def test_scheduler_respects_resource_availability_and_priority():
    started = []

    async def handler(item):
        started.append(item.task_id)
        return success(item.task_id)

    result = asyncio.run(TaskDAGScheduler(
        max_concurrency=1,
        resource_available=lambda item: item.task_id != "blocked",
    ).execute(dag(task("blocked", priority=10), task("available")), handler))

    assert started == ["available"]
    assert result.dag.task_map["blocked"].status == AgentTaskStatus.PENDING


def test_scheduler_propagates_cancellation_and_marks_active_tasks_cancelled():
    started = asyncio.Event()

    async def handler(item):
        started.set()
        await asyncio.Event().wait()

    async def execute():
        runner = asyncio.create_task(TaskDAGScheduler(max_concurrency=2).execute(
            dag(task("a"), task("b")), handler
        ))
        await started.wait()
        runner.cancel()
        with pytest.raises(asyncio.CancelledError):
            await runner

    asyncio.run(execute())


def test_scheduler_uses_shared_global_semaphore():
    active = 0
    peak = 0
    global_semaphore = asyncio.Semaphore(1)

    async def handler(item):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.01)
        active -= 1
        return success(item.task_id)

    result = asyncio.run(TaskDAGScheduler(
        max_concurrency=4,
        global_semaphore=global_semaphore,
    ).execute(dag(task("a"), task("b"), task("c")), handler))

    assert peak == 1
    assert result.completed


def test_scheduler_rejects_invalid_handler_outcomes():
    async def handler(item):
        return "not-an-outcome"

    result = asyncio.run(TaskDAGScheduler().execute(dag(task("a")), handler))

    assert result.dag.task_map["a"].status == AgentTaskStatus.FAILED
    assert result.dag.task_map["a"].error == "task_execution_error:TypeError"


def test_waiting_task_outcomes_require_matching_pending_kinds():
    with pytest.raises(ValueError, match="client_execution_required"):
        TaskExecutionOutcome(
            AgentTaskStatus.WAITING_CLIENT,
            pending_id="pending-a",
            agent_name="task_mcp",
            execution_subject="client-1",
            pending_kind="operation_approval",
            pending_payload={},
        )
    with pytest.raises(ValueError, match="human approval"):
        TaskExecutionOutcome(
            AgentTaskStatus.WAITING_HUMAN,
            pending_id="pending-a",
            agent_name="task_mcp",
            execution_subject="client-1",
            pending_kind="client_execution_required",
            pending_payload={},
        )


def test_scheduler_rejects_excessive_concurrency():
    with pytest.raises(ValueError, match="between 1 and 64"):
        TaskDAGScheduler(max_concurrency=65)

    with pytest.raises(ValueError, match="max_concurrency_per_agent"):
        TaskDAGScheduler(max_concurrency_per_agent=65)


def test_scheduler_uses_server_orchestration_environment_concurrency(monkeypatch):
    monkeypatch.setenv("AGENT_ORCHESTRATION_MAX_PARALLEL_TASKS", "7")
    monkeypatch.setenv("AGENT_ORCHESTRATION_MAX_PARALLEL_PER_AGENT", "3")

    scheduler = TaskDAGScheduler()

    assert scheduler._max_concurrency == 7
    assert scheduler._max_concurrency_per_agent == 3


def test_multiple_run_schedulers_share_process_wide_task_limit():
    from application.runtime.llm_budget import AsyncGlobalLimiter

    active = 0
    peak = 0
    limiter = AsyncGlobalLimiter(1)

    async def handler(item):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.01)
        active -= 1
        return success(item.task_id)

    async def execute():
        first = TaskDAGScheduler(max_concurrency=4, global_semaphore=limiter)
        second = TaskDAGScheduler(max_concurrency=4, global_semaphore=limiter)
        return await asyncio.gather(
            first.execute(dag(task("a")), handler),
            second.execute(dag(task("b")), handler),
        )

    results = asyncio.run(execute())

    assert peak == 1
    assert all(result.completed for result in results)


def test_global_task_concurrency_configuration_is_bounded(monkeypatch):
    from application.runtime.task_dag_scheduler import _global_task_concurrency

    monkeypatch.setenv("MAX_AGENT_TASK_CONCURRENCY_GLOBAL", "0")
    assert _global_task_concurrency() == 1

    monkeypatch.setenv("MAX_AGENT_TASK_CONCURRENCY_GLOBAL", "9999")
    assert _global_task_concurrency() == 512

    monkeypatch.setenv("MAX_AGENT_TASK_CONCURRENCY_GLOBAL", "invalid")
    assert _global_task_concurrency() == 8


def test_scheduler_uses_process_wide_limiter_by_default():
    from application.runtime.task_dag_scheduler import GLOBAL_TASK_LIMITER

    scheduler = TaskDAGScheduler()

    assert scheduler._global_semaphore is GLOBAL_TASK_LIMITER


def test_scheduler_does_not_retry_uncertain_non_idempotent_side_effects():
    calls = []

    async def handler(item):
        calls.append(item.task_id)
        return TaskExecutionOutcome(
            AgentTaskStatus.FAILED,
            error="provider_connection_lost",
            side_effect_state="uncertain",
        )

    item = AgentTask(
        task_id="write",
        run_id="run-1",
        agent_name="task_mcp",
        input={"description": "write", "effect": "non_idempotent_write"},
        timeout_seconds=1,
        retry_policy=TaskRetryPolicy(max_attempts=3),
        input_schema={"type": "object"},
    )
    result = asyncio.run(TaskDAGScheduler().execute(
        dag(item, task("dependent", ("write",)), task("independent")),
        handler,
    ))

    assert calls == ["write", "independent"]
    assert result.dag.task_map["write"].status == AgentTaskStatus.FAILED
    assert result.dag.task_map["write"].side_effect_state == "uncertain"
    assert result.dag.task_map["dependent"].status == AgentTaskStatus.SKIPPED
    assert result.dag.task_map["independent"].status == AgentTaskStatus.FAILED


@pytest.mark.parametrize("error_code", [
    "authorization_denied",
    "capability_denied",
    "input_schema_mismatch",
    "client_offline",
    "pending_rejected",
])
def test_scheduler_does_not_retry_permanent_or_user_decision_failures(error_code):
    calls = 0

    async def handler(item):
        nonlocal calls
        calls += 1
        return TaskExecutionOutcome(AgentTaskStatus.FAILED, error=error_code)

    item = task("a", retry_policy=TaskRetryPolicy(max_attempts=3))
    result = asyncio.run(TaskDAGScheduler().execute(dag(item), handler))

    assert calls == 1
    assert result.dag.task_map["a"].status == AgentTaskStatus.FAILED


def test_scheduler_continues_independent_tasks_while_another_task_is_pending():
    started = []

    async def handler(item):
        started.append(item.task_id)
        if item.task_id == "a":
            return TaskExecutionOutcome(
                AgentTaskStatus.WAITING_HUMAN,
                pending_id="pending-a",
                agent_name=item.agent_name,
                execution_subject="run-1",
                pending_kind="tool_approval",
                pending_payload={"kind": "tool_approval", "task_id": item.task_id},
            )
        return success(item.task_id)

    result = asyncio.run(TaskDAGScheduler(max_concurrency=1).execute(
        dag(task("a"), task("b")), handler
    ))

    assert started == ["a", "b"]
    assert result.dag.task_map["a"].status == AgentTaskStatus.WAITING_HUMAN
    assert result.dag.task_map["b"].status == AgentTaskStatus.SUCCEEDED


def test_task_timeout_does_not_cancel_independent_tasks():
    calls = []

    async def handler(item):
        calls.append(item.task_id)
        if item.task_id == "slow":
            await asyncio.sleep(0.04)
        return success(item.task_id)

    result = asyncio.run(TaskDAGScheduler(max_concurrency=2).execute(
        dag(task("slow", timeout_seconds=0.01, retry_policy=TaskRetryPolicy(max_attempts=3)), task("independent", timeout_seconds=1)),
        handler,
    ))

    assert calls.count("slow") == 3
    assert result.dag.task_map["slow"].status == AgentTaskStatus.FAILED
    assert result.dag.task_map["independent"].status == AgentTaskStatus.SUCCEEDED


def test_cancel_run_waits_for_children_and_preserves_uncertain_side_effects():
    async def run():
        started = asyncio.Event()

        async def handler(item):
            started.set()
            await asyncio.Event().wait()

        write = AgentTask(
            task_id="write",
            run_id="run-1",
            agent_name="task_llm",
            input={"description": "write", "effect": "non_idempotent_write"},
            timeout_seconds=30,
            input_schema={"type": "object"},
        )
        scheduler = TaskDAGScheduler()
        run_task = asyncio.create_task(scheduler.execute(dag(write), handler))
        await started.wait()
        cancelled = await scheduler.cancel_run("run-1", dag(write))
        with pytest.raises(asyncio.CancelledError):
            await run_task
        return cancelled

    execution = asyncio.run(run())
    task_state = execution.dag.task_map["write"]
    assert task_state.status == AgentTaskStatus.CANCELLED
    assert task_state.side_effect_state == "uncertain"


def test_scheduler_persists_running_and_terminal_dag_snapshots():
    snapshots = []

    async def persist(snapshot):
        snapshots.append(snapshot)

    async def handler(item):
        return success(item.task_id)

    scheduler = TaskDAGScheduler(max_concurrency=1)
    scheduler.set_state_persister(persist)

    result = asyncio.run(scheduler.execute(dag(task("a")), handler))

    assert result.completed
    assert len(snapshots) == 3
    assert snapshots[0].task_map["a"].status == AgentTaskStatus.RUNNING
    assert snapshots[1].task_map["a"].status == AgentTaskStatus.SUCCEEDED
    assert snapshots[2].task_map["a"].status == AgentTaskStatus.SUCCEEDED


def test_scheduler_fails_closed_when_running_snapshot_cannot_be_persisted():
    calls = []

    async def persist(snapshot):
        raise RuntimeError("snapshot unavailable")

    async def handler(item):
        calls.append(item.task_id)
        return success(item.task_id)

    scheduler = TaskDAGScheduler(max_concurrency=1)
    scheduler.set_state_persister(persist)

    with pytest.raises(RuntimeError, match="snapshot unavailable"):
        asyncio.run(scheduler.execute(dag(task("a")), handler))

    assert calls == []


def test_scheduler_emits_run_and_agent_queue_reasons():
    from application.runtime.task_observability import TaskObservability

    observability = TaskObservability()

    async def handler(item):
        await asyncio.sleep(0.01)
        return success(item.task_id)

    result = asyncio.run(TaskDAGScheduler(
        max_concurrency=2,
        max_concurrency_per_agent=1,
        observability=observability,
    ).execute(
        dag(
            task("a1", agent_name="task_llm"),
            task("a2", agent_name="task_llm"),
            task("b1", agent_name="task_rag"),
            task("b2", agent_name="task_skill"),
        ),
        handler,
    ))

    reasons = {
        event.metadata.get("reason_code")
        for event in observability.events("run-1")
        if event.event_type == "task_waiting"
    }

    assert "agent_task_concurrency" in reasons
    assert "run_task_concurrency" in reasons
    assert result.completed


def test_scheduler_emits_resource_lock_wait_reason():
    from application.runtime.task_observability import TaskObservability

    observability = TaskObservability()

    async def handler(item):
        return success(item.task_id)

    result = asyncio.run(TaskDAGScheduler(
        resource_available=lambda item: False,
        observability=observability,
    ).execute(dag(task("blocked")), handler))

    event = next(event for event in observability.events("run-1") if event.event_type == "resource_wait")

    assert event.metadata["reason_code"] == "resource_lock"
    assert not result.completed


def test_global_task_limiter_reports_queue_wait():
    from application.runtime.llm_budget import AsyncGlobalLimiter
    from application.runtime.task_observability import TaskObservability

    limiter = AsyncGlobalLimiter(1)
    first_observability = TaskObservability()
    second_observability = TaskObservability()
    first_started = asyncio.Event()
    release_first = asyncio.Event()

    async def first_handler(item):
        first_started.set()
        await release_first.wait()
        return success(item.task_id)

    async def second_handler(item):
        return success(item.task_id)

    async def run():
        first = asyncio.create_task(TaskDAGScheduler(
            max_concurrency=1,
            global_semaphore=limiter,
            observability=first_observability,
        ).execute(dag(task("first")), first_handler))
        await first_started.wait()
        second = asyncio.create_task(TaskDAGScheduler(
            max_concurrency=1,
            global_semaphore=limiter,
            observability=second_observability,
        ).execute(dag(task("second")), second_handler))
        await asyncio.sleep(0.03)
        release_first.set()
        await asyncio.gather(first, second)

    asyncio.run(run())

    event = next(
        event for event in second_observability.events("run-1")
        if event.event_type == "task_waiting"
    )
    assert event.metadata["reason_code"] == "global_task_concurrency"
    completed = next(
        event for event in second_observability.events("run-1")
        if event.event_type == "task_wait_completed"
    )
    assert completed.metadata["reason_code"] == "global_task_concurrency"
    assert completed.metadata["wait_ms"] > 0
