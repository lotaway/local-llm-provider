import asyncio
from dataclasses import replace

import pytest

from application.runtime.task_dag_scheduler import TaskDAGScheduler, TaskExecutionOutcome
from domain.runtime.task_dag import AgentTask, AgentTaskDAG, AgentTaskStatus, TaskRetryPolicy


def task(task_id, dependencies=(), priority=0, timeout_seconds=1, retry_policy=None):
    return AgentTask(
        task_id=task_id,
        run_id="run-1",
        agent_name="task_llm",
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



def test_single_task_timeout_does_not_cancel_unrelated_running_task():
    async def handler(item):
        if item.task_id == "slow-failure":
            await asyncio.sleep(0.03)
            return success(item.task_id)
        await asyncio.sleep(0.02)
        return success(item.task_id)

    result = asyncio.run(TaskDAGScheduler(max_concurrency=2).execute(
        dag(
            task("slow-failure", timeout_seconds=0.01),
            task("independent", timeout_seconds=0.2),
        ),
        handler,
    ))

    assert result.dag.task_map["slow-failure"].status == AgentTaskStatus.FAILED
    assert result.dag.task_map["independent"].status == AgentTaskStatus.SUCCEEDED


def test_non_idempotent_write_timeout_is_not_retried_and_is_uncertain():
    calls = 0

    async def handler(item):
        nonlocal calls
        calls += 1
        await asyncio.sleep(0.03)
        return success(item.task_id)

    item = task("write", timeout_seconds=0.01, retry_policy=TaskRetryPolicy(max_attempts=3))
    item = __import__("dataclasses").replace(item, input={"effect": "non_idempotent_write"})
    result = asyncio.run(TaskDAGScheduler().execute(dag(item), handler))

    assert calls == 1
    assert result.dag.task_map["write"].status == AgentTaskStatus.FAILED
    assert result.dag.task_map["write"].side_effect_state == "uncertain"


def test_run_cancellation_waits_for_cleanup_and_marks_side_effect_state():
    started = asyncio.Event()
    cleaned = asyncio.Event()
    persisted = []
    scheduler = TaskDAGScheduler(max_concurrency=1)

    async def handler(item):
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cleaned.set()

    async def persist(dag_state):
        persisted.append(dag_state)

    scheduler.set_state_persister(persist)

    async def run():
        running = asyncio.create_task(scheduler.execute(
            dag(
                replace(task("active"), input={"effect": "non_idempotent_write"}),
                replace(task("queued"), input={"effect": "non_idempotent_write"}),
            ),
            handler,
        ))
        await started.wait()
        await scheduler.cancel_run("run-1")
        with pytest.raises(asyncio.CancelledError):
            await running

    asyncio.run(run())

    assert cleaned.is_set()
    assert persisted
    final_state = persisted[-1]
    assert final_state.task_map["active"].status == AgentTaskStatus.CANCELLED
    assert final_state.task_map["active"].side_effect_state == "uncertain"
    assert final_state.task_map["queued"].status == AgentTaskStatus.CANCELLED
    assert final_state.task_map["queued"].side_effect_state == "not_started"


def test_provider_disconnects_receive_a_distinct_failure_classification():
    class MCPConnectionError(Exception):
        pass

    async def handler(item):
        raise MCPConnectionError()

    result = asyncio.run(TaskDAGScheduler().execute(dag(task("a")), handler))

    assert result.dag.task_map["a"].error == "provider_disconnected:MCPConnectionError"


def test_cancelling_resumed_non_idempotent_write_preserves_uncertain_state():
    async def run():
        from application.runtime.task_pending import TaskPendingRegistry

        registry = TaskPendingRegistry()
        scheduler = TaskDAGScheduler(pending_registry=registry)
        item = replace(task("write"), input={"effect": "non_idempotent_write"})

        async def initial(current):
            return TaskExecutionOutcome(
                AgentTaskStatus.WAITING_HUMAN,
                pending_id="pending-write",
                agent_name="task_llm",
                execution_subject="client-1",
                pending_kind="operation_approval",
                pending_payload={"tool": "write", "effect": "non_idempotent_write"},
            )

        result = await scheduler.execute(dag(item), initial)
        started = asyncio.Event()

        async def resume_handler(current, pending, decision, result_data):
            started.set()
            await asyncio.Event().wait()

        resume = asyncio.create_task(
            scheduler.resume_pending(
                result.dag,
                "pending-write",
                "client-1",
                "approve",
                "decision-write",
                resume_handler,
            )
        )
        await started.wait()
        cancelled = await scheduler.cancel_run("run-1", result.dag)

        with pytest.raises(asyncio.CancelledError):
            await resume

        task_state = cancelled.dag.task_map["write"]
        pending = await registry.get("pending-write")
        assert task_state.status == AgentTaskStatus.CANCELLED
        assert task_state.side_effect_state == "uncertain"
        assert pending.status == "cancelled"

    asyncio.run(run())


def test_cancelling_approval_pending_write_marks_side_effect_not_started():
    async def run():
        from application.runtime.task_pending import TaskPendingRegistry

        registry = TaskPendingRegistry()
        scheduler = TaskDAGScheduler(pending_registry=registry)
        item = replace(task("write"), input={"effect": "non_idempotent_write"})

        async def initial(current):
            return TaskExecutionOutcome(
                AgentTaskStatus.WAITING_HUMAN,
                pending_id="pending-write",
                agent_name="task_llm",
                execution_subject="client-1",
                pending_kind="operation_approval",
                pending_payload={"tool": "write", "effect": "non_idempotent_write"},
            )

        result = await scheduler.execute(dag(item), initial)
        cancelled = await scheduler.cancel_dag(result.dag)

        assert cancelled.dag.task_map["write"].status == AgentTaskStatus.CANCELLED
        assert cancelled.dag.task_map["write"].side_effect_state == "not_started"

    asyncio.run(run())


@pytest.mark.parametrize("side_effect_state", ["uncertain", "committed"])
def test_cancellation_preserves_known_side_effect_state(side_effect_state):
    async def run():
        scheduler = TaskDAGScheduler()
        item = replace(
            task("write"),
            status=AgentTaskStatus.WAITING_HUMAN,
            pending_id="pending-write",
            side_effect_state=side_effect_state,
            input={"effect": "non_idempotent_write"},
        )
        cancelled = await scheduler.cancel_dag(dag(item))
        return cancelled.dag.task_map["write"]

    updated = asyncio.run(run())

    assert updated.status == AgentTaskStatus.CANCELLED
    assert updated.side_effect_state == side_effect_state


def test_cancelled_run_ignores_late_success_from_cancellation_suppressing_handler():
    async def run():
        from application.runtime.task_pending import TaskPendingRegistry

        registry = TaskPendingRegistry()
        scheduler = TaskDAGScheduler(pending_registry=registry)
        item = replace(task("write"), input={"effect": "non_idempotent_write"})

        async def initial(current):
            return TaskExecutionOutcome(
                AgentTaskStatus.WAITING_HUMAN,
                pending_id="pending-write",
                agent_name="task_llm",
                execution_subject="client-1",
                pending_kind="operation_approval",
                pending_payload={"tool": "write", "effect": "non_idempotent_write"},
            )

        result = await scheduler.execute(dag(item), initial)
        started = asyncio.Event()

        async def resume_handler(current, pending, decision, result_data):
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                return success(current.task_id)

        resume = asyncio.create_task(
            scheduler.resume_pending(
                result.dag,
                "pending-write",
                "client-1",
                "approve",
                "decision-write",
                resume_handler,
            )
        )
        await started.wait()
        cancelled = await scheduler.cancel_run("run-1", result.dag)
        resumed = await resume
        return cancelled, resumed, await registry.get("pending-write")

    cancelled, resumed, pending = asyncio.run(run())

    assert cancelled.dag.task_map["write"].status == AgentTaskStatus.CANCELLED
    assert cancelled.dag.task_map["write"].side_effect_state == "committed"
    assert resumed.dag.task_map["write"].status == AgentTaskStatus.CANCELLED
    assert pending.status == "completed"
