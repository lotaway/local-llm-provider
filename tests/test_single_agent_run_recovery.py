import copy

import pytest

from application.runtime.single_agent_recovery import SingleAgentRunRecovery
from application.runtime.task_execution_lease import TaskExecutionLease
from clients.agents.agent_base import AgentResult, AgentStatus
from clients.agents.operation_fingerprint import arguments_fingerprint


class FakeLeaseStore:
    def __init__(self, record=None):
        self.record = record
        self.now = 1000

    def get(self, run_id, task_id):
        if self.record is None:
            return None
        return copy.deepcopy(self.record)

    def claim(self, run_id, task_id, worker_id, lease_seconds=30, owner_epoch=1):
        if self.record and self.record["status"] in {"completed", "failed", "uncertain"}:
            return None
        epoch = int(self.record.get("epoch", 0) if self.record else 0) + 1
        checkpoint = self.record.get("checkpoint") if self.record else None
        checkpoint_version = self.record.get("checkpoint_version", 0) if self.record else 0
        self.record = {
            "run_id": run_id,
            "task_id": task_id,
            "worker_id": worker_id,
            "epoch": epoch,
            "run_owner_epoch": owner_epoch,
            "status": "running",
            "checkpoint": checkpoint,
            "checkpoint_version": checkpoint_version,
            "expires_at": self.now + lease_seconds,
        }
        return TaskExecutionLease(
            run_id,
            task_id,
            worker_id,
            f"token-{epoch}",
            epoch,
            lease_seconds * 1000,
            owner_epoch,
            checkpoint,
            checkpoint_version,
        )

    def save_checkpoint(self, lease, checkpoint, expected_version):
        if self.record["epoch"] != lease.epoch or self.record["checkpoint_version"] != expected_version:
            return None
        self.record["checkpoint"] = copy.deepcopy(dict(checkpoint))
        self.record["checkpoint_version"] += 1
        return self.record["checkpoint_version"]

    def complete(self, lease, result_ref):
        if self.record["epoch"] != lease.epoch:
            return False
        self.record["status"] = "completed"
        self.record["result_ref"] = result_ref
        return True

    def release(self, lease, status, error_code=""):
        if self.record["epoch"] != lease.epoch:
            return False
        self.record["status"] = status
        self.record["last_error_code"] = error_code
        return True

    def renew(self, lease):
        return self.record["epoch"] == lease.epoch


class FakeToolAgent:
    name = "task_mcp"
    tools = {
        "provider.write": {
            "effect": "non_idempotent_write",
            "provider": "provider",
            "transport": "mcp",
            "schema_version": "1",
        }
    }

    def __init__(self):
        self.calls = 0

    @staticmethod
    def _tool_identity_fingerprint(tool):
        return "identity"

    async def execute(self, input_data, context, private_context, stream_callback=None):
        self.calls += 1
        return AgentResult(AgentStatus.SUCCESS, "unexpected")


class FakeAgent:
    name = "qa"

    def __init__(self):
        self.calls = 0

    @staticmethod
    def _agent_checkpoint_fingerprint(value):
        return str(value)

    async def execute(self, input_data, context, private_context, stream_callback=None):
        self.calls += 1
        return AgentResult(AgentStatus.SUCCESS, {"answer": input_data}, "completed")


@pytest.mark.asyncio
async def test_single_agent_result_is_restored_without_reexecution():
    store = FakeLeaseStore()
    agent = FakeAgent()
    recovery = SingleAgentRunRecovery(store, "worker-a")

    first = await recovery.execute("run-1", "step-1", 1, agent, "question", {}, {})
    second = await recovery.execute("run-1", "step-1", 2, agent, "question", {}, {})

    assert first.data == {"answer": "question"}
    assert second.data == first.data
    assert agent.calls == 1
    assert store.record["status"] == "completed"


@pytest.mark.asyncio
async def test_interrupted_non_idempotent_write_requires_reconciliation():
    store = FakeLeaseStore({
        "run_id": "run-1",
        "task_id": "step-1",
        "worker_id": "worker-a",
        "epoch": 1,
        "run_owner_epoch": 1,
        "status": "running",
        "checkpoint_version": 1,
        "checkpoint": {
            "phase": "tool_execution_started",
            "effect": "non_idempotent_write",
            "tool_name": "provider.write",
            "tool_identity_fingerprint": "identity",
            "tool_schema_version": "1",
            "arguments_fingerprint": "arguments",
            "operation_id": "operation-1",
            "operation": {"effect": "non_idempotent_write"},
        },
    })
    agent = FakeToolAgent()
    recovery = SingleAgentRunRecovery(store, "worker-b")
    arguments = {"value": 1}
    store.record["checkpoint"].update({
        "tool_checkpoint_schema_version": 1,
        "tool_identity_schema_version": 1,
        "transport": "mcp",
        "provider": "provider",
        "arguments_fingerprint": arguments_fingerprint(arguments),
    })

    result = await recovery.execute("run-1", "step-1", 2, agent, {
        "tool_name": "provider.write",
        "description": "write",
        "arguments": arguments,
    }, {}, {})

    assert result.status == AgentStatus.NEEDS_HUMAN
    assert result.data["operation_id"] == "operation-1"
    assert result.data["task_execution_epoch"] == 2
    assert store.record["status"] == "uncertain"
    assert agent.calls == 0
