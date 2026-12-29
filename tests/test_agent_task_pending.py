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
        AgentTaskDAG("run-1", (task("a"), task("b"), task("c", dependencies=("a",)))),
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
    assert resumed.dag.task_map["c"].status == AgentTaskStatus.PENDING


def test_pending_registry_snapshot_restores_records_and_fails_closed_for_claimed_writes():
    async def run():
        source = TaskPendingRegistry()
        await source.register(
            "run-1", "a", "task_mcp", "p-a", "client-1",
            "operation_approval", {"tool": "write", "effect": "non_idempotent_write"},
        )
        await source.register(
            "run-1", "b", "task_mcp", "p-b", "client-1",
            "operation_approval", {"tool": "read", "effect": "read"},
        )
        await source.claim_decision("run-1", "a", "task_mcp", "p-a", "client-1", "approve", "decision-a")
        snapshot = await source.snapshot_run("run-1")

        restored = TaskPendingRegistry()
        records = await restored.restore_run("run-1", snapshot)

        assert len(records) == 2
        assert (await restored.get("p-b")).status == "pending"
        interrupted = await restored.get("p-a")
        assert interrupted.status == "expired"
        assert interrupted.task_outcome["error"] == "claimed_action_interrupted"
        assert interrupted.task_outcome["side_effect_state"] == "uncertain"

    asyncio.run(run())


def test_pending_registry_snapshot_rejects_foreign_run():
    async def run():
        registry = TaskPendingRegistry()
        with pytest.raises(TaskPendingError, match="another Run"):
            await registry.restore_run("run-1", [{
                "run_id": "run-2",
                "task_id": "a",
                "agent_name": "task_mcp",
                "pending_id": "p-a",
                "execution_subject": "client-1",
                "kind": "operation_approval",
                "payload": {},
                "expires_at": time.time() + 60,
            }])

    asyncio.run(run())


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


def test_parallel_pending_resumes_respect_per_agent_concurrency_limit():
    async def run():
        registry = TaskPendingRegistry()
        scheduler = TaskDAGScheduler(
            max_concurrency=2,
            max_concurrency_per_agent=1,
            global_semaphore=asyncio.Semaphore(2),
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
            await asyncio.sleep(0.02)
            active -= 1
            return TaskExecutionOutcome(
                AgentTaskStatus.SUCCEEDED,
                result_ref=f"result://{item.task_id}",
            )

        resumed = await asyncio.gather(
            scheduler.resume_pending(result.dag, "pending-a", "client-1", "approve", "decision-a", resume_handler),
            scheduler.resume_pending(result.dag, "pending-b", "client-1", "approve", "decision-b", resume_handler),
        )
        return peak, resumed

    peak, resumed = asyncio.run(run())

    assert peak == 1
    assert len(resumed) == 2
    assert all(item.dag.task_map[task_id].status == AgentTaskStatus.SUCCEEDED for item, task_id in zip(resumed, ("a", "b")))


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


def test_pending_snapshot_v2_includes_schema_version():
    async def run():
        registry = TaskPendingRegistry()
        await registry.register(
            "run-1",
            "a",
            "task_mcp",
            "pending-a",
            "client-1",
            "operation_approval",
            {"tool": "write"},
        )

        snapshot = await registry.snapshot_run("run-1")

        assert snapshot[0]["schema_version"] == 2

    asyncio.run(run())


def test_pending_registry_migrates_legacy_unversioned_snapshot():
    async def run():
        registry = TaskPendingRegistry()
        expiry = time.time() + 60

        records = await registry.restore_run("run-1", [{
            "run_id": "run-1",
            "task_id": "a",
            "agent_name": "task_mcp",
            "pending_id": "legacy-pending",
            "execution_subject": "client-1",
            "kind": "operation_approval",
            "payload": {
                "kind": "operation_approval",
                "client_id": "client-1",
                "tool": "write",
                "expires_at": expiry,
            },
            "expires_at": expiry,
        }])

        assert records[0].execution_id == "legacy-pending"
        assert records[0].status == "pending"
        assert records[0].execution_subject == "client-1"

    asyncio.run(run())


def test_pending_registry_rejects_unknown_snapshot_schema_version():
    async def run():
        registry = TaskPendingRegistry()
        with pytest.raises(TaskPendingError, match="schema version is unsupported"):
            await registry.restore_run("run-1", [{
                "schema_version": 99,
                "run_id": "run-1",
                "task_id": "a",
                "agent_name": "task_mcp",
                "pending_id": "future-pending",
                "execution_subject": "client-1",
                "kind": "operation_approval",
                "payload": {},
                "expires_at": time.time() + 60,
            }])

    asyncio.run(run())


def test_cancel_pending_marks_revoked_client_action_cancelled():
    registry = TaskPendingRegistry()
    asyncio.run(registry.register(
        "run-1",
        "task-1",
        "task_mcp",
        "pending-1",
        "browser",
        "client_execution_required",
        {"required_capability": "filesystem"},
        expires_at=time.time() + 600,
    ))

    cancelled = asyncio.run(registry.cancel_pending("pending-1"))

    assert cancelled.status == "cancelled"
    assert asyncio.run(registry.get("pending-1")).status == "cancelled"


def test_pending_snapshot_versions_nested_tool_identity():
    registry = TaskPendingRegistry()
    asyncio.run(registry.register(
        "run-1",
        "task-1",
        "task_mcp",
        "pending-identity",
        "browser",
        "tool_approval",
        {"tool_identity_fingerprint": "identity"},
        expires_at=time.time() + 600,
    ))

    snapshot = asyncio.run(registry.snapshot_run("run-1"))

    assert snapshot[0]["schema_version"] == 2
    assert snapshot[0]["payload"]["tool_identity_schema_version"] == 1

    restored = asyncio.run(TaskPendingRegistry().restore_run("run-1", snapshot))

    assert restored[0].payload["tool_identity_schema_version"] == 1


def test_cancelling_claimed_pending_preserves_uncertain_side_effect_state():
    registry = TaskPendingRegistry()
    asyncio.run(registry.register(
        "run-1",
        "task-1",
        "task_mcp",
        "pending-claimed",
        "client-1",
        "client_execution_required",
        {"required_capability": "filesystem"},
        expires_at=time.time() + 600,
    ))
    asyncio.run(registry.claim_decision(
        "run-1",
        "task-1",
        "task_mcp",
        "pending-claimed",
        "client-1",
        "client_result",
        "decision-1",
        {"success": True},
    ))

    expired = asyncio.run(registry.cancel_pending("pending-claimed"))

    assert expired.status == "expired"
    assert expired.task_outcome["error"] == "claimed_action_interrupted"
    assert expired.task_outcome["side_effect_state"] == "uncertain"


def test_pending_v1_snapshot_migrates_nested_tool_identity_to_v2():
    registry = TaskPendingRegistry()
    asyncio.run(registry.register(
        "run-1",
        "task-1",
        "task_mcp",
        "pending-v1",
        "browser",
        "tool_approval",
        {"tool_identity_fingerprint": "identity"},
        expires_at=time.time() + 600,
    ))
    snapshot = asyncio.run(registry.snapshot_run("run-1"))
    legacy = dict(snapshot[0])
    legacy["schema_version"] = 1
    legacy["payload"] = dict(legacy["payload"])
    legacy["payload"].pop("tool_identity_schema_version")

    restored = asyncio.run(TaskPendingRegistry().restore_run("run-1", [legacy]))

    assert restored[0].payload["tool_identity_schema_version"] == 1


def test_pending_cancellation_can_preserve_uncertain_unclaimed_write_outcome():
    registry = TaskPendingRegistry()
    asyncio.run(registry.register(
        "run-1",
        "task-1",
        "task_mcp",
        "pending-uncertain",
        "browser",
        "client_execution_required",
        {"required_capability": "filesystem", "effect": "non_idempotent_write"},
        expires_at=time.time() + 600,
    ))

    expired = asyncio.run(registry.cancel_pending("pending-uncertain", uncertain=True))

    assert expired.status == "expired"
    assert expired.task_outcome["side_effect_state"] == "uncertain"
