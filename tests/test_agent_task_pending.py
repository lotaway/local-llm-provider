import asyncio
import time
from dataclasses import replace

import pytest

from application.runtime.task_dag_scheduler import TaskDAGScheduler, TaskExecutionOutcome
from application.runtime.task_pending import (
    TaskPendingAuthorizationError,
    TaskPendingConflictError,
    TaskPendingExpiredError,
    TaskPendingError,
    TaskPendingRegistry,
)
from domain.runtime.task_dag import AgentTask, AgentTaskDAG, AgentTaskStatus


def task(task_id, dependencies=()):
    return AgentTask(
        task_id=task_id,
        run_id="run-1",
        agent_name="task_mcp",
        input={"description": task_id},
        dependencies=dependencies,
        input_schema={"type": "object"},
    )


def waiting(task_id, kind="operation_approval", status=AgentTaskStatus.WAITING_HUMAN):
    return TaskExecutionOutcome(
        status=status,
        pending_id=f"pending-{task_id}",
        agent_name="task_mcp",
        execution_subject="client-1",
        pending_kind=kind,
        pending_payload={"tool": "write", "task": task_id},
        expires_at=time.time() + 60,
    )


def test_registry_supports_multiple_pending_tasks_in_one_run():
    async def run():
        registry = TaskPendingRegistry()
        first = await registry.register("run-1", "a", "task_mcp", "p-a", "client-1", "operation_approval", {"tool": "write"})
        second = await registry.register("run-1", "b", "task_mcp", "p-b", "client-1", "operation_approval", {"tool": "write"})

        assert first.task_id == "a"
        assert second.task_id == "b"
        assert {item.pending_id for item in await registry.list_pending("run-1")} == {"p-a", "p-b"}

    asyncio.run(run())


def test_scheduler_registers_multiple_waiting_tasks_and_resumes_only_target_task():
    registry = TaskPendingRegistry()
    scheduler = TaskDAGScheduler(max_concurrency=2, pending_registry=registry)

    async def handler(item):
        return waiting(item.task_id)

    result = asyncio.run(scheduler.execute(
        AgentTaskDAG("run-1", (task("a"), task("b"), task("c"))),
        handler,
    ))

    async def resume():
        async def resume_handler(item, pending, decision, result_data):
            return TaskExecutionOutcome(AgentTaskStatus.SUCCEEDED, result_ref=f"result://{item.task_id}")

        updated = await scheduler.resume_pending(
            result.dag,
            "pending-a",
            "client-1",
            "approve",
            "decision-a",
            resume_handler,
        )
        return updated

    resumed = asyncio.run(resume())

    assert resumed.dag.task_map["a"].status == AgentTaskStatus.SUCCEEDED
    assert resumed.dag.task_map["b"].status == AgentTaskStatus.WAITING_HUMAN
    assert resumed.dag.task_map["c"].status == AgentTaskStatus.WAITING_HUMAN


def test_registry_decisions_are_idempotent_and_bound_to_execution_subject():
    async def run():
        registry = TaskPendingRegistry()
        await registry.register("run-1", "a", "task_mcp", "p-a", "client-1", "client_execution_required", {"tool": "filesystem"})
        with pytest.raises(TaskPendingAuthorizationError):
            await registry.claim_decision("run-1", "a", "task_mcp", "p-a", "client-2", "client_result", "d-1", {"success": True})
        record, replay = await registry.claim_decision(
            "run-1", "a", "task_mcp", "p-a", "client-1", "client_result", "d-1", {"success": True}
        )
        with pytest.raises(TaskPendingConflictError, match="differs from claimed result"):
            await registry.complete("p-a", "d-1", {"success": False})
        await registry.complete("p-a", "d-1", {"success": True})
        completed, replay = await registry.claim_decision(
            "run-1", "a", "task_mcp", "p-a", "client-1", "client_result", "d-1", {"success": True}
        )

        assert record.status == "claimed"
        assert completed.status == "completed"
        assert replay is True
        with pytest.raises(TaskPendingConflictError):
            await registry.claim_decision(
                "run-1", "a", "task_mcp", "p-a", "client-1", "client_result", "d-2", {"success": False}
            )

    asyncio.run(run())


def test_registry_rejects_expired_pending_and_wrong_decision_kind():
    async def run():
        registry = TaskPendingRegistry()
        await registry.register("run-1", "a", "task_mcp", "p-a", "client-1", "operation_approval", {}, time.time() + 0.01)
        await asyncio.sleep(0.02)
        assert (await registry.get("p-a")).status == "expired"
        with pytest.raises(TaskPendingExpiredError):
            await registry.claim_decision("run-1", "a", "task_mcp", "p-a", "client-1", "approve", "d-1")
        await registry.register("run-1", "b", "task_mcp", "p-b", "client-1", "client_execution_required", {})
        with pytest.raises(ValueError, match="not allowed"):
            await registry.claim_decision("run-1", "b", "task_mcp", "p-b", "client-1", "approve", "d-2")

    asyncio.run(run())


def test_rejecting_pending_cancels_only_target_task():
    registry = TaskPendingRegistry()
    scheduler = TaskDAGScheduler(pending_registry=registry)

    async def run():
        async def initial(item):
            return waiting(item.task_id)

        result = await scheduler.execute(
            AgentTaskDAG("run-1", (task("a"), task("b"))),
            initial,
        )

        async def unused(*args):
            raise AssertionError("rejected tasks must not be executed")

        return await scheduler.resume_pending(
            result.dag, "pending-a", "client-1", "reject", "decision-a", unused
        )

    updated = asyncio.run(run())

    assert updated.dag.task_map["a"].status == AgentTaskStatus.FAILED
    assert updated.dag.task_map["b"].status == AgentTaskStatus.WAITING_HUMAN


@pytest.mark.parametrize("expires_at", [float("nan"), float("inf"), True])
def test_registry_rejects_non_finite_or_boolean_expiry(expires_at):
    async def run():
        registry = TaskPendingRegistry()
        with pytest.raises(TaskPendingError, match="finite timestamp"):
            await registry.register(
                "run-1",
                "task-a",
                "task_mcp",
                "pending-a",
                "client-1",
                "operation_approval",
                {},
                expires_at,
            )

    asyncio.run(run())


def test_registry_rejects_zero_expiry_instead_of_defaulting_it():
    async def run():
        registry = TaskPendingRegistry()
        with pytest.raises(TaskPendingExpiredError):
            await registry.register(
                "run-1",
                "task-a",
                "task_mcp",
                "pending-a",
                "client-1",
                "operation_approval",
                {},
                0,
            )

    asyncio.run(run())


def test_scheduler_releases_claim_when_pending_completion_fails():
    class FailingCompleteRegistry(TaskPendingRegistry):
        async def complete(self, pending_id, decision_id, result=None, task_outcome=None):
            raise RuntimeError("completion persistence failed")

    registry = FailingCompleteRegistry()
    scheduler = TaskDAGScheduler(pending_registry=registry)

    async def initial(item):
        return waiting(item.task_id)

    result = asyncio.run(scheduler.execute(
        AgentTaskDAG("run-1", (task("a"),)),
        initial,
    ))

    async def resume():
        async def resume_handler(item, pending, decision, result_data):
            return TaskExecutionOutcome(
                AgentTaskStatus.SUCCEEDED,
                result_ref="result://a",
            )

        with pytest.raises(RuntimeError, match="completion persistence failed"):
            await scheduler.resume_pending(
                result.dag,
                "pending-a",
                "client-1",
                "approve",
                "decision-a",
                resume_handler,
            )
        return await registry.get("pending-a")

    pending = asyncio.run(resume())

    assert pending.status == "pending"
    assert pending.decision_id is None


def test_scheduler_resume_handler_timeout_releases_claim():
    registry = TaskPendingRegistry()
    scheduler = TaskDAGScheduler(pending_registry=registry)

    async def initial(item):
        return waiting(item.task_id)

    result = asyncio.run(scheduler.execute(
        AgentTaskDAG("run-1", (replace(task("a"), timeout_seconds=0.01),)),
        initial,
    ))

    async def resume():
        async def resume_handler(item, pending, decision, result_data):
            await asyncio.sleep(0.03)
            return TaskExecutionOutcome(
                AgentTaskStatus.SUCCEEDED,
                result_ref="result://a",
            )

        with pytest.raises(TimeoutError):
            await scheduler.resume_pending(
                result.dag,
                "pending-a",
                "client-1",
                "approve",
                "decision-timeout",
                resume_handler,
            )
        return await registry.get("pending-a")

    pending = asyncio.run(resume())

    assert pending.status == "pending"


def test_concurrent_resumes_share_global_semaphore():
    async def run():
        registry = TaskPendingRegistry()
        scheduler = TaskDAGScheduler(
            max_concurrency=2,
            global_semaphore=asyncio.Semaphore(1),
            pending_registry=registry,
        )

        async def initial(item):
            return waiting(item.task_id)

        result = await scheduler.execute(
            AgentTaskDAG("run-1", (task("a"), task("b"))),
            initial,
        )
        active = 0
        peak = 0

        async def resume_handler(item, pending, decision, result_data):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0.01)
            active -= 1
            return TaskExecutionOutcome(
                AgentTaskStatus.SUCCEEDED,
                result_ref=f"result://{item.task_id}",
            )

        await asyncio.gather(
            scheduler.resume_pending(result.dag, "pending-a", "client-1", "approve", "decision-a", resume_handler),
            scheduler.resume_pending(result.dag, "pending-b", "client-1", "approve", "decision-b", resume_handler),
        )
        return peak

    assert asyncio.run(run()) == 1


def test_registry_expires_pending_records_during_listing_and_lookup():
    async def run():
        registry = TaskPendingRegistry()
        await registry.register(
            "run-1",
            "task-a",
            "task_mcp",
            "pending-a",
            "client-1",
            "operation_approval",
            {},
            time.time() + 0.01,
        )
        await asyncio.sleep(0.02)

        assert await registry.list_pending("run-1") == ()
        assert (await registry.get("pending-a")).status == "expired"

    asyncio.run(run())


def test_releasing_claim_after_expiry_keeps_pending_expired():
    async def run():
        registry = TaskPendingRegistry()
        await registry.register(
            "run-1",
            "task-a",
            "task_mcp",
            "pending-a",
            "client-1",
            "operation_approval",
            {},
            time.time() + 0.02,
        )
        await registry.claim_decision(
            "run-1",
            "task-a",
            "task_mcp",
            "pending-a",
            "client-1",
            "approve",
            "decision-a",
        )
        await asyncio.sleep(0.03)
        released = await registry.release("pending-a", "decision-a")

        assert released.status == "expired"

    asyncio.run(run())


def test_registry_binds_execution_ids_uniquely_to_pending_records():
    async def run():
        registry = TaskPendingRegistry()
        await registry.register(
            "run-1",
            "task-a",
            "task_mcp",
            "pending-a",
            "client-1",
            "client_execution_required",
            {},
            execution_id="execution-a",
        )
        with pytest.raises(TaskPendingConflictError, match="execution_id"):
            await registry.register(
                "run-1",
                "task-b",
                "task_mcp",
                "pending-b",
                "client-1",
                "client_execution_required",
                {},
                execution_id="execution-a",
            )
        with pytest.raises(TaskPendingConflictError, match="pending_id"):
            await registry.register(
                "run-1",
                "task-a",
                "task_mcp",
                "pending-a",
                "client-1",
                "client_execution_required",
                {},
                execution_id="execution-b",
            )

    asyncio.run(run())


@pytest.mark.parametrize("decision", [{}, [], None, ""])
def test_registry_rejects_non_string_or_empty_decisions(decision):
    async def run():
        registry = TaskPendingRegistry()
        await registry.register(
            "run-1",
            "task-a",
            "task_mcp",
            "pending-a",
            "client-1",
            "operation_approval",
            {},
        )
        with pytest.raises(TaskPendingError, match="non-empty string"):
            await registry.claim_decision(
                "run-1",
                "task-a",
                "task_mcp",
                "pending-a",
                "client-1",
                decision,
                "decision-a",
            )

    asyncio.run(run())


@pytest.mark.parametrize("result", [object(), float("nan"), {1: "value"}])
def test_registry_rejects_non_json_decision_results(result):
    async def run():
        registry = TaskPendingRegistry()
        await registry.register(
            "run-1",
            "task-a",
            "task_mcp",
            "pending-a",
            "client-1",
            "client_execution_required",
            {},
        )
        with pytest.raises(TaskPendingError, match="finite JSON values"):
            await registry.claim_decision(
                "run-1",
                "task-a",
                "task_mcp",
                "pending-a",
                "client-1",
                "client_result",
                "decision-a",
                result,
            )
        assert (await registry.get("pending-a")).status == "pending"

    asyncio.run(run())


def test_replaying_completed_decision_returns_stored_task_outcome():
    registry = TaskPendingRegistry()
    scheduler = TaskDAGScheduler(pending_registry=registry)

    async def initial(item):
        return waiting(item.task_id)

    item = replace(
        task("a"),
        input={"effect": "idempotent_write", "idempotency_key": "key-a"},
    )
    result = asyncio.run(scheduler.execute(
        AgentTaskDAG("run-1", (item,)),
        initial,
    ))
    calls = []

    async def resume():
        async def resume_handler(item, pending, decision, result_data):
            calls.append(item.task_id)
            return TaskExecutionOutcome(
                AgentTaskStatus.SUCCEEDED,
                result_ref="result://a",
            )

        first = await scheduler.resume_pending(
            result.dag,
            "pending-a",
            "client-1",
            "approve",
            "decision-a",
            resume_handler,
        )

        async def duplicate_handler(*args):
            raise AssertionError("completed decisions must not execute again")

        replay = await scheduler.resume_pending(
            result.dag,
            "pending-a",
            "client-1",
            "approve",
            "decision-a",
            duplicate_handler,
        )
        return first, replay

    first, replay = asyncio.run(resume())

    assert calls == ["a"]
    assert first.dag.task_map["a"].status == AgentTaskStatus.SUCCEEDED
    assert replay.dag.task_map["a"].status == AgentTaskStatus.SUCCEEDED
    assert replay.dag.task_map["a"].result_ref == "result://a"
    assert replay.dag.task_map["a"].side_effect_state == "committed"


def test_scheduler_rejects_pending_task_or_agent_mismatch():
    async def run():
        registry = TaskPendingRegistry()
        scheduler = TaskDAGScheduler(pending_registry=registry)
        await registry.register(
            "run-1",
            "task-a",
            "task_mcp",
            "pending-a",
            "client-1",
            "operation_approval",
            {},
        )
        with pytest.raises(ValueError, match="not part of the Run DAG"):
            await scheduler.resume_pending(
                AgentTaskDAG("run-1", (task("task-b"),)),
                "pending-a",
                "client-1",
                "approve",
                "decision-a",
                lambda *args: None,
            )

        registry = TaskPendingRegistry()
        scheduler = TaskDAGScheduler(pending_registry=registry)
        await registry.register(
            "run-1",
            "task-a",
            "task_figma",
            "pending-a",
            "client-1",
            "operation_approval",
            {},
        )
        with pytest.raises(ValueError, match="Agent does not match"):
            await scheduler.resume_pending(
                AgentTaskDAG("run-1", (task("task-a"),)),
                "pending-a",
                "client-1",
                "approve",
                "decision-a",
                lambda *args: None,
            )

    asyncio.run(run())


def test_registry_supports_write_outcome_confirmation_decisions():
    async def run():
        registry = TaskPendingRegistry()
        await registry.register(
            "run-1",
            "task-a",
            "task_figma",
            "pending-a",
            "owner-1",
            "write_outcome_confirmation",
            {"effect": "non_idempotent_write"},
        )
        with pytest.raises(TaskPendingError, match="not allowed"):
            await registry.claim_decision(
                "run-1",
                "task-a",
                "task_figma",
                "pending-a",
                "owner-1",
                "approve",
                "decision-a",
            )
        claimed, replay = await registry.claim_decision(
            "run-1",
            "task-a",
            "task_figma",
            "pending-a",
            "owner-1",
            "mark_completed",
            "decision-a",
        )

        assert claimed.status == "claimed"
        assert replay is False

    asyncio.run(run())


def test_scheduler_rejects_pending_resume_while_batch_is_still_active():
    async def run():
        registry = TaskPendingRegistry()
        scheduler = TaskDAGScheduler(max_concurrency=2, pending_registry=registry)
        started = asyncio.Event()
        release = asyncio.Event()
        dag = AgentTaskDAG("run-1", (task("a"), task("b")))

        async def initial(item):
            if item.task_id == "a":
                return waiting(item.task_id)
            started.set()
            await release.wait()
            return TaskExecutionOutcome(
                AgentTaskStatus.SUCCEEDED,
                result_ref="result://b",
            )

        execution = asyncio.create_task(scheduler.execute(dag, initial))
        await started.wait()
        await registry.list_pending("run-1")

        async def resume_handler(item, pending, decision, result_data):
            return TaskExecutionOutcome(
                AgentTaskStatus.SUCCEEDED,
                result_ref="result://a",
            )

        with pytest.raises(ValueError, match="scheduler is still active"):
            await scheduler.resume_pending(
                dag,
                "pending-a",
                "client-1",
                "approve",
                "decision-a",
                resume_handler,
            )

        release.set()
        completed = await execution
        resumed = await scheduler.resume_pending(
            completed.dag,
            "pending-a",
            "client-1",
            "approve",
            "decision-a",
            resume_handler,
        )

        assert resumed.dag.task_map["a"].status == AgentTaskStatus.SUCCEEDED
        assert resumed.dag.task_map["b"].status == AgentTaskStatus.SUCCEEDED

    asyncio.run(run())


def test_registry_cancels_all_active_pending_records_for_run():
    async def run():
        registry = TaskPendingRegistry()
        for task_id in ("a", "b"):
            await registry.register(
                "run-1",
                task_id,
                "task_mcp",
                f"pending-{task_id}",
                "client-1",
                "operation_approval",
                {},
            )

        cancelled = await registry.cancel_run("run-1")

        assert {item.status for item in cancelled} == {"cancelled"}
        assert await registry.list_pending("run-1") == ()
        with pytest.raises(TaskPendingConflictError, match="was cancelled"):
            await registry.claim_decision(
                "run-1",
                "a",
                "task_mcp",
                "pending-a",
                "client-1",
                "approve",
                "decision-a",
            )

    asyncio.run(run())


def test_scheduler_cancels_active_pending_resume_with_run():
    async def run():
        registry = TaskPendingRegistry()
        scheduler = TaskDAGScheduler(pending_registry=registry)
        item = task("a")
        dag = AgentTaskDAG("run-1", (item,))

        async def initial(current):
            return waiting(current.task_id)

        result = await scheduler.execute(dag, initial)
        started = asyncio.Event()

        async def resume_handler(current, pending, decision, result_data):
            started.set()
            await asyncio.Event().wait()

        resume = asyncio.create_task(
            scheduler.resume_pending(
                result.dag,
                "pending-a",
                "client-1",
                "approve",
                "decision-a",
                resume_handler,
            )
        )
        await started.wait()
        cancelled = await scheduler.cancel_run("run-1", result.dag)

        with pytest.raises(asyncio.CancelledError):
            await resume

        pending = await registry.get("pending-a")
        assert pending.status == "cancelled"
        assert cancelled.dag.task_map["a"].status == AgentTaskStatus.CANCELLED

    asyncio.run(run())


def test_uncertain_non_idempotent_resume_creates_write_outcome_pending():
    async def run():
        registry = TaskPendingRegistry()
        scheduler = TaskDAGScheduler(pending_registry=registry)
        item = replace(
            task("a"),
            input={"tool_name": "figma.write", "effect": "non_idempotent_write"},
        )

        async def initial(current):
            return waiting(current.task_id)

        result = await scheduler.execute(AgentTaskDAG("run-1", (item,)), initial)

        async def failed_resume(current, pending, decision, result_data):
            raise TimeoutError("provider response timed out")

        resumed = await scheduler.resume_pending(
            result.dag,
            "pending-a",
            "client-1",
            "approve",
            "decision-a",
            failed_resume,
        )
        updated = resumed.dag.task_map["a"]
        previous = await registry.get("pending-a")
        current = await registry.get(updated.pending_id)

        assert updated.status == AgentTaskStatus.WAITING_HUMAN
        assert updated.pending_id != "pending-a"
        assert previous.status == "completed"
        assert current.status == "pending"
        assert current.kind == "write_outcome_confirmation"
        assert current.payload["effect"] == "non_idempotent_write"
        assert updated.side_effect_state == "uncertain"

    asyncio.run(run())


def test_registry_snapshots_and_restores_pending_decisions_safely():
    async def run():
        source = TaskPendingRegistry()
        await source.register(
            "run-1",
            "read-task",
            "task_mcp",
            "pending-read",
            "client-1",
            "tool_approval",
            {"effect": "read"},
        )
        await source.claim_decision(
            "run-1",
            "read-task",
            "task_mcp",
            "pending-read",
            "client-1",
            "approve",
            "decision-read",
        )
        await source.register(
            "run-1",
            "write-task",
            "task_mcp",
            "pending-write",
            "client-1",
            "operation_approval",
            {"effect": "non_idempotent_write"},
        )
        await source.claim_decision(
            "run-1",
            "write-task",
            "task_mcp",
            "pending-write",
            "client-1",
            "approve",
            "decision-write",
        )
        await source.register(
            "run-1",
            "recovery-task",
            "task_mcp",
            "pending-recovery",
            "client-1",
            "write_outcome_confirmation",
            {"effect": "non_idempotent_write"},
        )
        await source.claim_decision(
            "run-1",
            "recovery-task",
            "task_mcp",
            "pending-recovery",
            "client-1",
            "mark_completed",
            "decision-recovery",
        )
        snapshot = await source.snapshot_run("run-1")

        restored = TaskPendingRegistry()
        await restored.restore_run("run-1", snapshot)

        return restored

    registry = asyncio.run(run())

    async def inspect():
        read = await registry.get("pending-read")
        write = await registry.get("pending-write")
        recovery = await registry.get("pending-recovery")
        assert read.status == "pending"
        assert read.decision_id is None
        assert write.status == "expired"
        assert recovery.status == "pending"
        assert recovery.decision_id is None

    asyncio.run(inspect())


def test_restore_expires_claimed_write_actions_but_replays_same_key_idempotent_actions():
    async def run():
        source = TaskPendingRegistry()
        await source.register(
            "run-1",
            "tool-write",
            "task_mcp",
            "pending-tool-write",
            "client-1",
            "tool_approval",
            {"effect": "write"},
        )
        await source.claim_decision(
            "run-1",
            "tool-write",
            "task_mcp",
            "pending-tool-write",
            "client-1",
            "approve",
            "decision-tool-write",
        )
        await source.register(
            "run-1",
            "client-write",
            "task_mcp",
            "pending-client-write",
            "client-1",
            "client_execution_required",
            {
                "effect": "non_idempotent_write",
                "client_id": "client-1",
                "execution_id": "pending-client-write",
            },
        )
        await source.claim_decision(
            "run-1",
            "client-write",
            "task_mcp",
            "pending-client-write",
            "client-1",
            "client_result",
            "decision-client-write",
        )
        await source.register(
            "run-1",
            "idempotent-write",
            "task_mcp",
            "pending-idempotent",
            "client-1",
            "operation_approval",
            {"effect": "idempotent_write", "idempotency_key": "operation-1"},
        )
        await source.claim_decision(
            "run-1",
            "idempotent-write",
            "task_mcp",
            "pending-idempotent",
            "client-1",
            "approve",
            "decision-idempotent",
        )
        restored = TaskPendingRegistry()
        await restored.restore_run("run-1", await source.snapshot_run("run-1"))
        return restored

    registry = asyncio.run(run())

    async def inspect():
        tool_write = await registry.get("pending-tool-write")
        client_write = await registry.get("pending-client-write")
        idempotent = await registry.get("pending-idempotent")
        assert tool_write.status == "expired"
        assert tool_write.task_outcome["error_code"] == "claimed_action_interrupted"
        assert client_write.status == "expired"
        assert idempotent.status == "pending"
        assert idempotent.decision_id is None

    asyncio.run(inspect())


def test_resumed_task_snapshot_preserves_replacement_pending_metadata():
    original = replace(
        task("a"),
        status=AgentTaskStatus.WAITING_HUMAN,
        pending_id="pending-new",
        execution_subject="client-1",
        pending_kind="write_outcome_confirmation",
        pending_payload={"tool": "write", "effect": "non_idempotent_write"},
        expires_at=time.time() + 60,
    )
    snapshot = TaskDAGScheduler._task_outcome_snapshot(original)
    restored = TaskDAGScheduler._restore_task_outcome(task("a"), snapshot)

    assert restored.pending_id == "pending-new"
    assert restored.pending_kind == "write_outcome_confirmation"
    assert dict(restored.pending_payload) == {"tool": "write", "effect": "non_idempotent_write"}
    assert restored.expires_at == original.expires_at
