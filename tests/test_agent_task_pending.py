import asyncio
import time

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
    assert resumed.dag.task_map["c"].status == AgentTaskStatus.PENDING


def test_registry_decisions_are_idempotent_and_bound_to_execution_subject():
    async def run():
        registry = TaskPendingRegistry()
        await registry.register("run-1", "a", "task_mcp", "p-a", "client-1", "client_execution_required", {"tool": "filesystem"})
        with pytest.raises(TaskPendingAuthorizationError):
            await registry.claim_decision("run-1", "a", "task_mcp", "p-a", "client-2", "client_result", "d-1", {"success": True})
        record, replay = await registry.claim_decision(
            "run-1", "a", "task_mcp", "p-a", "client-1", "client_result", "d-1", {"success": True}
        )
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
        with pytest.raises(TaskPendingExpiredError):
            await registry.claim_decision("run-1", "a", "task_mcp", "p-a", "client-1", "approve", "d-1")
        await registry.register("run-1", "b", "task_mcp", "p-b", "client-1", "client_execution_required", {})
        with pytest.raises(ValueError, match="not allowed"):
            await registry.claim_decision("run-1", "b", "task_mcp", "p-b", "client-1", "approve", "d-2")

    asyncio.run(run())


def test_rejecting_pending_cancels_only_target_task():
    registry = TaskPendingRegistry()
    scheduler = TaskDAGScheduler(pending_registry=registry)

    async def initial(item):
        return waiting(item.task_id)

    result = asyncio.run(scheduler.execute(
        AgentTaskDAG("run-1", (task("a"), task("b"))),
        initial,
    ))

    async def resume():
        async def unused(*args):
            raise AssertionError("rejected tasks must not be executed")

        return await scheduler.resume_pending(
            result.dag, "pending-a", "client-1", "reject", "decision-a", unused
        )

    updated = asyncio.run(resume())

    assert updated.dag.task_map["a"].status == AgentTaskStatus.FAILED
    assert updated.dag.task_map["b"].status == AgentTaskStatus.WAITING_HUMANdef test_scheduler_registers_multiple_pending_tasks_and_resumes_only_target_task():
    registry = TaskPendingRegistry()
    scheduler = TaskDAGScheduler(max_concurrency=2, pending_registry=registry)

    async def run():
        async def handler(item):
            return waiting(item.task_id)

        result = await scheduler.execute(
            AgentTaskDAG("run-1", (task("a"), task("b"), task("c"))),
            handler,
        )

        async def resume_handler(item, pending, decision, result_data):
            return TaskExecutionOutcome(AgentTaskStatus.SUCCEEDED, result_ref=f"result://{item.task_id}")

        resumed = await scheduler.resume_pending(
            result.dag,
            "pending-a",
            "client-1",
            "approve",
            "decision-a",
            resume_handler,
        )
        return result, resumed

    result, resumed = asyncio.run(run())

    assert result.dag.task_map["a"].status == AgentTaskStatus.WAITING_HUMAN
    assert resumed.dag.task_map["a"].status == AgentTaskStatus.SUCCEEDED
    assert resumed.dag.task_map["b"].status == AgentTaskStatus.WAITING_HUMAN
    assert resumed.dag.task_map["c"].status == AgentTaskStatus.PENDING

def test_registry_decisions_are_idempotent_and_bound_to_execution_subject():
    async def run():
        registry = TaskPendingRegistry()
        await registry.register("run-1", "a", "task_mcp", "p-a", "client-1", "client_execution_required", {"tool": "filesystem"})
        with pytest.raises(TaskPendingAuthorizationError):
            await registry.claim_decision("run-1", "a", "task_mcp", "p-a", "client-2", "client_result", "d-1", {"success": True})
        record, replay = await registry.claim_decision(
            "run-1", "a", "task_mcp", "p-a", "client-1", "client_result", "d-1", {"success": True}
        )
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
        await registry.register("run-1", "a", "task_mcp", "p-a", "client-1", "operation_approval", {}, time.time() - 1)
        with pytest.raises(TaskPendingExpiredError):
            await registry.claim_decision("run-1", "a", "task_mcp", "p-a", "client-1", "approve", "d-1")
        await registry.register("run-1", "b", "task_mcp", "p-b", "client-1", "client_execution_required", {})
        with pytest.raises(ValueError, match="not allowed"):
            await registry.claim_decision("run-1", "b", "task_mcp", "p-b", "client-1", "approve", "d-2")

    asyncio.run(run())


def test_rejecting_pending_cancels_only_target_task():
    registry = TaskPendingRegistry()
    scheduler = TaskDAGScheduler(pending_registry=registry)

    async def initial(item):
        return waiting(item.task_id)

    result = asyncio.run(scheduler.execute(
        AgentTaskDAG("run-1", (task("a"), task("b"))),
        initial,
    ))

    async def resume():
        async def unused(*args):
            raise AssertionError("rejected tasks must not be executed")

        return await scheduler.resume_pending(
            result.dag, "pending-a", "client-1", "reject", "decision-a", unused
        )

    updated = asyncio.run(resume())

    assert updated.dag.task_map["a"].status == AgentTaskStatus.FAILED
    assert updated.dag.task_map["b"].status == AgentTaskStatus.WAITING_HUMAN


def test_resumed_task_can_register_a_follow_up_pending_decision():
    registry = TaskPendingRegistry()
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
                AgentTaskStatus.WAITING_HUMAN,
                pending_id="pending-a-next",
                agent_name="task_mcp",
                execution_subject="client-1",
                pending_kind="operation_approval",
                pending_payload={"tool": "write-next"},
                expires_at=time.time() + 60,
            )

        return await scheduler.resume_pending(
            result.dag,
            "pending-a",
            "client-1",
            "approve",
            "decision-a",
            resume_handler,
        )

    resumed = asyncio.run(resume())

    assert resumed.dag.task_map["a"].status == AgentTaskStatus.WAITING_HUMAN
    assert resumed.dag.task_map["a"].pending_id == "pending-a-next"

    async def inspect():
        previous = await registry.get("pending-a")
        current = await registry.get("pending-a-next")
        assert previous.status == "completed"
        assert current.status == "pending"

    asyncio.run(inspect())


def test_registry_deep_freezes_pending_payload_and_rejects_non_json_values():
    async def run():
        registry = TaskPendingRegistry()
        payload = {"operation": {"resource_ids": ["file-1"]}}
        pending = await registry.register(
            "run-1",
            "task-a",
            "task_mcp",
            "pending-a",
            "client-1",
            "operation_approval",
            payload,
        )
        payload["operation"]["resource_ids"].append("file-2")

        assert pending.payload["operation"]["resource_ids"] == ("file-1",)
        with pytest.raises(TypeError):
            pending.payload["operation"]["resource"] = "file-3"
        with pytest.raises(TaskPendingError, match="finite JSON values"):
            await registry.register(
                "run-1",
                "task-b",
                "task_mcp",
                "pending-b",
                "client-1",
                "operation_approval",
                {"invalid": object()},
            )

    asyncio.run(run())
