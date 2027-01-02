import asyncio
from types import SimpleNamespace
from datetime import datetime, timezone

import pytest

from application.conversation.context_snapshot import ContextSnapshot
from application.orchestration.task_dispatcher import (
    AgentBinding,
    AgentTaskDispatcher,
    TaskResultStore,
)
from application.runtime.task_dag_scheduler import TaskDAGScheduler
from clients.agents.agent_base import AgentResult, AgentStatus
from clients.agents.task_agents.mcp_agent import MCPTaskAgent
from domain.runtime.task_dag import AgentTask, AgentTaskDAG, AgentTaskStatus


def snapshot(run_id="run-1", session_id="sess-1"):
    return ContextSnapshot(
        session_id=session_id,
        run_id=run_id,
        conversation_version=1,
        generated_at=datetime.now(timezone.utc),
        policy_version="v1",
        context_window_tokens=4096,
        input_tokens=10,
        history_tokens=0,
        conversation_history=({"role": "user", "content": "hello"},),
        source_message_ids=("msg-1",),
    )


def task(task_id="a", agent_name="task_llm", **overrides):
    values = dict(
        task_id=task_id,
        run_id="run-1",
        agent_name=agent_name,
        input={"description": task_id},
        input_schema={
            "type": "object",
            "required": ["description"],
            "properties": {"description": {"type": "string"}},
        },
        output_schema={"type": "object", "required": ["answer"], "properties": {"answer": {"type": "string"}}},
    )
    values.update(overrides)
    if values.get("status") in {
        AgentTaskStatus.RUNNING,
        AgentTaskStatus.WAITING_HUMAN,
        AgentTaskStatus.WAITING_CLIENT,
        AgentTaskStatus.SUCCEEDED,
        AgentTaskStatus.FAILED,
    } and values.get("started_at") is None:
        created_at = values.get("created_at") or datetime.now(timezone.utc)
        values["created_at"] = created_at
        values["started_at"] = created_at
    return AgentTask(**values)


async def gather_async(*coroutines):
    return await asyncio.gather(*coroutines)


class FakeAgent:
    def __init__(self, result=None, error=None, *, observe=None):
        self.result = result or AgentResult(
            AgentStatus.SUCCESS,
            {"answer": "done"},
            metadata={"quality_score": 0.9},
        )
        self.error = error
        self.observe = observe
        self.calls = []
        self.closed = 0

    async def execute(self, input_data, context, private_context, stream_callback=None):
        self.calls.append((input_data, context, private_context, stream_callback))
        if self.observe:
            await self.observe()
        if self.error:
            raise self.error
        return self.result

    async def cleanup(self):
        self.closed += 1


def runtime_context(**overrides):
    values = {
        "run_id": "run-1",
        "session_id": "sess-1",
        "owner_id": "owner-1",
        "client_id": "client-1",
        "authorized_capabilities": [],
        "original_query": "original goal",
        "conversation_history": [{"role": "user", "content": "old"}],
        "operation_approvals": {"secret": True},
    }
    values.update(overrides)
    return values


def dispatcher_for(agent, **kwargs):
    return AgentTaskDispatcher(
        "run-1",
        {"task_llm": agent},
        session_id="sess-1",
        runtime_context=runtime_context(),
        context_snapshot=snapshot(),
        **kwargs,
    )


def test_dispatcher_resolves_registered_agent_and_normalizes_success():
    agent = FakeAgent()
    dispatcher = dispatcher_for(agent)

    result = asyncio.run(dispatcher.execute(task()))

    assert result.outcome.status == AgentTaskStatus.SUCCEEDED
    assert result.outcome.result_ref
    assert result.task_result.status == AgentTaskStatus.SUCCEEDED
    assert result.task_result.result_ref == result.outcome.result_ref
    assert result.task_result.metadata["source"] == "agent_dispatcher"

    output = asyncio.run(dispatcher.result_store.load(result.outcome.result_ref))
    assert output.run_id == "run-1"
    assert output.task_id == "a"
    assert output.value == {"answer": "done"}
    assert output.quality_score == 0.9

    input_data, context, private_context, _ = agent.calls[0]
    assert input_data == {"description": "a"}
    assert context["original_query"] == "original goal"
    assert context["session_summary"] is None
    assert "operation_approvals" not in context
    assert context["shared_run_context"]["context_snapshot"]["conversation_version"] == 1
    assert private_context == {}

    with pytest.raises(TypeError):
        context["shared_run_context"]["conversation_history"][0]["content"] = "changed"


def test_dispatcher_does_not_fallback_to_another_agent_on_missing_target():
    fallback = FakeAgent()
    dispatcher = AgentTaskDispatcher(
        "run-1",
        {"task_rag": fallback},
        session_id="sess-1",
        runtime_context=runtime_context(),
    )

    result = asyncio.run(dispatcher.execute(task(agent_name="task_llm")))

    assert result.outcome.status == AgentTaskStatus.FAILED
    assert result.task_result.error_code == "agent_not_registered"
    assert fallback.calls == []


def test_dispatcher_rejects_unavailable_undelegable_and_unauthorized_agents():
    unavailable = dispatcher_for(FakeAgent(), agents=None) if False else None
    del unavailable

    unavailable_agent = FakeAgent()
    d1 = AgentTaskDispatcher(
        "run-1",
        {"task_llm": AgentBinding("task_llm", agent=unavailable_agent, available=False)},
        session_id="sess-1",
        runtime_context=runtime_context(),
    )
    assert asyncio.run(d1.execute(task())).task_result.error_code == "agent_unavailable"

    d2 = AgentTaskDispatcher(
        "run-1",
        {"task_llm": AgentBinding("task_llm", agent=FakeAgent(), delegable=False)},
        session_id="sess-1",
        runtime_context=runtime_context(),
    )
    assert asyncio.run(d2.execute(task())).task_result.error_code == "agent_not_delegable"

    denied = dispatcher_for(FakeAgent(), authorization_checker=lambda *_: False)
    assert asyncio.run(denied.execute(task())).task_result.error_code == "authorization_denied"


def test_dispatcher_rejects_schema_mismatch_before_execution():
    agent = FakeAgent()
    dispatcher = dispatcher_for(agent)
    invalid = task(input={"description": 123})

    result = asyncio.run(dispatcher.execute(invalid))

    assert result.task_result.error_code == "input_schema_mismatch"
    assert agent.calls == []


def test_dispatcher_reports_execution_failure_with_uncertain_side_effect():
    agent = FakeAgent(error=RuntimeError("boom"))
    dispatcher = dispatcher_for(agent)
    item = task(input={"description": "a", "effect": "non_idempotent_write"})

    result = asyncio.run(dispatcher.execute(item))

    assert result.outcome.status == AgentTaskStatus.FAILED
    assert result.task_result.error_code == "agent_execution_failed"
    assert result.outcome.side_effect_state == "uncertain"
    assert "boom" in result.task_result.metadata["error_message"]


def test_dispatcher_serializes_shared_agent_and_cleans_task_scoped_agents():
    active = 0
    max_active = 0

    async def observe():
        nonlocal active, max_active
        active += 1
        max_active = max(max_active, active)
        await asyncio.sleep(0.01)
        active -= 1

    shared = FakeAgent(observe=observe)
    shared_dispatcher = dispatcher_for(shared)
    results = asyncio.run(gather_async(
        shared_dispatcher.execute(task("a")),
        shared_dispatcher.execute(task("b")),
    ))
    assert max_active == 1
    assert len(results) == 2

    created = []

    def factory(name):
        agent = FakeAgent()
        created.append(agent)
        return agent

    scoped = AgentTaskDispatcher(
        "run-1",
        {"task_llm": AgentBinding("task_llm", factory=factory)},
        session_id="sess-1",
        runtime_context=runtime_context(),
    )
    scoped_results = asyncio.run(gather_async(
        scoped.execute(task("c")),
        scoped.execute(task("d")),
    ))
    assert len(created) == 2
    assert len({result.agent_instance_id for result in scoped_results}) == 2
    assert all(agent.closed == 1 for agent in created)


def test_dispatcher_normalizes_human_and_client_pending_results():
    human = FakeAgent(AgentResult(
        AgentStatus.NEEDS_HUMAN,
        {"kind": "tool_approval", "tool": "danger", "api_key": "secret"},
    ))
    human_result = asyncio.run(dispatcher_for(human).execute(task()))

    assert human_result.outcome.status == AgentTaskStatus.WAITING_HUMAN
    assert human_result.outcome.pending_kind == "tool_approval"
    assert human_result.outcome.pending_id
    assert human_result.outcome.execution_subject == "client-1"
    assert human_result.outcome.pending_payload["api_key"] == "[REDACTED]"
    assert human_result.task_result.finished_at is None

    client = FakeAgent(AgentResult(
        AgentStatus.NEEDS_CLIENT_EXECUTION,
        {"tool": "shell", "description": "run command"},
    ))
    client_result = asyncio.run(dispatcher_for(client).execute(task()))

    assert client_result.outcome.status == AgentTaskStatus.WAITING_CLIENT
    assert client_result.outcome.pending_kind == "client_execution_required"


def test_dispatcher_rejects_client_execution_without_capability():
    agent = FakeAgent(AgentResult(AgentStatus.NEEDS_CLIENT_EXECUTION, {"tool": "shell"}))
    dispatcher = dispatcher_for(agent)
    item = task(input={"description": "a", "execution_location": "client", "tool_name": "shell"})

    result = asyncio.run(dispatcher.execute(item))

    assert result.task_result.error_code == "client_capability_denied"
    assert agent.calls == []


def test_dispatcher_result_snapshot_restores_successful_outputs():
    original = dispatcher_for(FakeAgent())
    result = asyncio.run(original.execute(task()))
    snapshot = asyncio.run(original.result_snapshot())

    recovered = dispatcher_for(FakeAgent())
    asyncio.run(recovered.restore_result_snapshot(snapshot))
    output = asyncio.run(recovered.result_store.load(result.outcome.result_ref))

    assert output is not None
    assert output.value == {"answer": "done"}
    assert output.task_id == "a"


def test_dispatcher_result_store_accepts_validation_repair_result():
    store = TaskResultStore()
    dispatcher = AgentTaskDispatcher(
        "run-1",
        {"task_llm": FakeAgent()},
        session_id="sess-1",
        runtime_context=runtime_context(),
        result_store=store,
    )
    first = asyncio.run(dispatcher.execute(task()))
    repaired = first.task_result.__class__(
        task_id="a",
        run_id="run-1",
        agent_name="task_llm",
        status=AgentTaskStatus.SUCCEEDED,
        result_ref="result://repaired",
        error_code=None,
        retry_count=first.task_result.retry_count + 1,
        started_at=datetime.now(timezone.utc),
        finished_at=datetime.now(timezone.utc),
    )

    saved = asyncio.run(store.save_task_result(repaired))

    assert saved == repaired
    assert asyncio.run(store.get_task_result("run-1", "a")) == repaired


def test_dispatcher_result_store_rejects_validation_repair_from_another_agent():
    store = TaskResultStore()
    dispatcher = AgentTaskDispatcher(
        "run-1",
        {"task_llm": FakeAgent()},
        session_id="sess-1",
        runtime_context=runtime_context(),
        result_store=store,
    )
    first = asyncio.run(dispatcher.execute(task()))

    with pytest.raises(Exception, match="terminal"):
        asyncio.run(store.save_task_result(
            first.task_result.__class__(
                task_id="a",
                run_id="run-1",
                agent_name="task_rag",
                status=AgentTaskStatus.SUCCEEDED,
                result_ref="result://repaired",
                error_code=None,
                retry_count=first.task_result.retry_count + 1,
                started_at=datetime.now(timezone.utc),
                finished_at=datetime.now(timezone.utc),
            )
        ))


def test_dispatcher_result_store_rejects_terminal_result_replacement():
    store = TaskResultStore()
    dispatcher = AgentTaskDispatcher(
        "run-1",
        {"task_llm": FakeAgent()},
        session_id="sess-1",
        runtime_context=runtime_context(),
        result_store=store,
    )
    first = asyncio.run(dispatcher.execute(task()))

    with pytest.raises(Exception, match="terminal"):
        asyncio.run(store.save_task_result(
            first.task_result.__class__(
                task_id="a",
                run_id="run-1",
                agent_name="task_llm",
                status=AgentTaskStatus.SUCCEEDED,
                result_ref="result://other",
                error_code=None,
                retry_count=0,
                started_at=datetime.now(timezone.utc),
                finished_at=datetime.now(timezone.utc),
            )
        ))


def test_scheduler_accepts_dispatcher_handler_without_agent_coupling():
    agent = FakeAgent()
    dispatcher = dispatcher_for(agent)
    first = task("a")
    second = task("b", dependencies=("a",))
    dag = AgentTaskDAG("run-1", (first, second))
    scheduler = TaskDAGScheduler(max_concurrency=1)

    execution = asyncio.run(scheduler.execute(dag, dispatcher.dispatch))

    assert execution.completed is True
    assert all(item.status == AgentTaskStatus.SUCCEEDED for item in execution.dag.tasks)
    assert len(agent.calls) == 2


def tool_task(**overrides):
    values = {
        "task_id": "tool-task",
        "run_id": "run-1",
        "agent_name": "task_mcp",
        "input": {
            "description": "read file",
            "tool_name": "read_file",
            "capability_id": "mcp.read_file",
            "permission": "file.read",
        },
        "input_schema": {
            "type": "object",
            "required": ["description"],
            "properties": {"description": {"type": "string"}},
        },
        "output_schema": {"type": "object", "required": ["answer"], "properties": {"answer": {"type": "string"}}},
    }
    values.update(overrides)
    return AgentTask(**values)


def tool_dispatcher(agent, authorization_checker=None):
    capabilities = [{
        "id": "mcp.read_file",
        "kind": "mcp",
        "name": "read_file",
        "permission": "file.read",
    }]
    return AgentTaskDispatcher(
        "run-1",
        {"task_mcp": agent},
        session_id="sess-1",
        runtime_context=runtime_context(
            authorized_capabilities=["file.read"],
            capabilities=capabilities,
        ),
        context_snapshot=snapshot(),
        authorization_checker=authorization_checker,
    )


def test_dispatcher_requires_registered_tool_capability_binding():
    agent = FakeAgent()
    dispatcher = tool_dispatcher(agent)
    invalid = tool_task(input={
        "description": "read file",
        "tool_name": "read_file",
        "permission": "file.read",
    })

    result = asyncio.run(dispatcher.execute(invalid))

    assert result.task_result.error_code == "capability_not_registered"
    assert agent.calls == []


def test_dispatcher_binds_tool_name_and_permission_to_run_capability():
    agent = FakeAgent()
    dispatcher = tool_dispatcher(agent)

    result = asyncio.run(dispatcher.execute(tool_task()))

    assert result.outcome.status == AgentTaskStatus.SUCCEEDED
    assert len(agent.calls) == 1


def test_dispatcher_accepts_registered_capability_alias():
    agent = FakeAgent()
    capabilities = [{
        "id": "mcp.read_file",
        "kind": "mcp",
        "name": "read_file",
        "permission": "file.read",
        "capability_aliases": ["files.read"],
    }]
    dispatcher = AgentTaskDispatcher(
        "run-1",
        {"task_mcp": agent},
        session_id="sess-1",
        runtime_context=runtime_context(
            authorized_capabilities=["files.read"],
            capabilities=capabilities,
        ),
        context_snapshot=snapshot(),
    )
    item = tool_task(input={
        "description": "read file",
        "tool_name": "read_file",
        "capability_id": "mcp.read_file",
        "permission": "file.read",
        "required_capability": "files.read",
    })

    result = asyncio.run(dispatcher.execute(item))

    assert result.outcome.status == AgentTaskStatus.SUCCEEDED
    assert len(agent.calls) == 1


def test_dispatcher_rejects_required_capability_mismatch():
    agent = FakeAgent()
    dispatcher = tool_dispatcher(agent)
    invalid = tool_task(input={
        "description": "read file",
        "tool_name": "read_file",
        "capability_id": "mcp.read_file",
        "permission": "file.read",
        "required_capability": "file.write",
    })

    result = asyncio.run(dispatcher.execute(invalid))

    assert result.task_result.error_code == "capability_identity_mismatch"
    assert agent.calls == []


def test_dispatcher_rejects_tool_identity_mismatch_and_revoked_permission():
    agent = FakeAgent()
    dispatcher = tool_dispatcher(agent)
    invalid = tool_task(input={
        "description": "read file",
        "tool_name": "delete_file",
        "capability_id": "mcp.read_file",
        "permission": "file.read",
    })

    result = asyncio.run(dispatcher.execute(invalid))
    assert result.task_result.error_code == "capability_identity_mismatch"
    assert agent.calls == []

    revoked = tool_dispatcher(FakeAgent(), authorization_checker=lambda *_: False)
    denied = asyncio.run(revoked.execute(tool_task()))
    assert denied.task_result.error_code == "authorization_denied"




class FakeTaskExecutionLeaseStore:
    def __init__(self, *, active=False, checkpoint=None):
        self.record = {
            "status": "running" if active else "available",
            "worker_id": "worker-other" if active else None,
            "epoch": 1 if active else 0,
            "run_owner_epoch": 1 if active else 0,
            "checkpoint": checkpoint,
            "checkpoint_version": 1 if checkpoint else 0,
        }
        self.claims = 0
        self.renewals = 0
        self.checkpoints = []
        self.completions = []
        self.releases = []

    def claim(self, run_id, task_id, worker_id, lease_seconds=30, owner_epoch=1):
        self.claims += 1
        if (
            self.record["status"] == "running"
            and owner_epoch <= self.record["run_owner_epoch"]
        ):
            return None
        self.record["status"] = "running"
        self.record["worker_id"] = worker_id
        self.record["epoch"] += 1
        self.record["run_owner_epoch"] = owner_epoch
        return SimpleNamespace(
            run_id=run_id,
            task_id=task_id,
            worker_id=worker_id,
            token=f"token-{self.record['epoch']}",
            epoch=self.record["epoch"],
            lease_ms=lease_seconds * 1000,
            run_owner_epoch=owner_epoch,
            checkpoint=self.record["checkpoint"],
            checkpoint_version=self.record["checkpoint_version"],
        )

    def get(self, run_id, task_id):
        return dict(self.record)

    def save_checkpoint(self, lease, checkpoint, expected_version):
        if (
            self.record["status"] != "running"
            or self.record["epoch"] != lease.epoch
            or self.record["run_owner_epoch"] != lease.run_owner_epoch
        ):
            return None
        if self.record["checkpoint_version"] != expected_version:
            return None
        self.record["checkpoint"] = dict(checkpoint)
        self.record["checkpoint_version"] += 1
        self.checkpoints.append(dict(checkpoint))
        return self.record["checkpoint_version"]

    def renew(self, lease):
        self.renewals += 1
        return (
            self.record["status"] == "running"
            and self.record["epoch"] == lease.epoch
            and self.record["run_owner_epoch"] == lease.run_owner_epoch
        )

    def complete(self, lease, result_ref):
        if (
            self.record["status"] != "running"
            or self.record["epoch"] != lease.epoch
            or self.record["run_owner_epoch"] != lease.run_owner_epoch
        ):
            return False
        self.record["status"] = "completed"
        self.record["result_ref"] = result_ref
        self.completions.append(result_ref)
        return True

    def release(self, lease, next_status, error_code=""):
        if (
            self.record["status"] != "running"
            or self.record["epoch"] != lease.epoch
            or self.record["run_owner_epoch"] != lease.run_owner_epoch
        ):
            return False
        self.record["status"] = next_status
        self.record["error_code"] = error_code
        self.releases.append((next_status, error_code))
        return True

    def resolve_uncertain(
        self,
        run_id,
        task_id,
        expected_epoch,
        resolution,
        result_ref="",
        *,
        expected_owner_epoch=1,
        reconciliation,
        checkpoint,
    ):
        if (
            self.record["status"] != "uncertain"
            or self.record["epoch"] != expected_epoch
            or self.record["run_owner_epoch"] != expected_owner_epoch
        ):
            return False
        self.record["status"] = {
            "retry": "available",
            "failed": "failed",
            "completed": "completed",
        }[resolution]
        self.record["reconciliation"] = dict(reconciliation)
        self.record["checkpoint"] = dict(checkpoint)
        self.record["result_ref"] = result_ref or self.record.get("result_ref")
        return True


def test_dispatcher_claims_and_completes_task_execution_lease_with_fencing_context():
    agent = FakeAgent()
    lease_store = FakeTaskExecutionLeaseStore()
    dispatcher = dispatcher_for(
        agent,
        task_execution_lease_store=lease_store,
        worker_id="worker-a",
    )

    result = asyncio.run(dispatcher.execute(task()))

    assert result.outcome.status == AgentTaskStatus.SUCCEEDED
    assert lease_store.claims == 1
    assert lease_store.record["status"] == "completed"
    assert lease_store.completions == [result.outcome.result_ref]
    assert lease_store.checkpoints[0]["phase"] == "agent_execution_started"
    assert lease_store.checkpoints[-1]["phase"] == "result_persisted"
    assert lease_store.checkpoints[-1]["result_ref"] == result.outcome.result_ref
    assert agent.calls[0][1]["agent_fencing"] == {
        "run_id": "run-1",
        "task_id": "a",
        "worker_id": "worker-a",
        "epoch": 1,
        "run_owner_epoch": 1,
    }


def test_dispatcher_does_not_execute_when_another_worker_owns_task_lease():
    agent = FakeAgent()
    lease_store = FakeTaskExecutionLeaseStore(active=True)
    dispatcher = dispatcher_for(
        agent,
        task_execution_lease_store=lease_store,
        worker_id="worker-a",
    )

    with pytest.raises(RuntimeError, match="lease is not available"):
        asyncio.run(dispatcher.execute(task()))

    assert agent.calls == []
    assert lease_store.claims == 1


def test_dispatcher_marks_interrupted_non_idempotent_task_uncertain():
    agent = FakeAgent(error=RuntimeError("provider connection lost"))
    lease_store = FakeTaskExecutionLeaseStore()
    dispatcher = dispatcher_for(
        agent,
        task_execution_lease_store=lease_store,
        worker_id="worker-a",
    )

    result = asyncio.run(dispatcher.execute(task(input={
        "description": "write",
        "effect": "non_idempotent_write",
    })))

    assert result.outcome.status == AgentTaskStatus.FAILED
    assert lease_store.record["status"] == "uncertain"
    assert lease_store.releases[-1][0] == "uncertain"


def test_dispatcher_restores_result_checkpoint_when_lease_completion_races_with_takeover():
    agent = FakeAgent()
    lease_store = FakeTaskExecutionLeaseStore()
    lease_store.record.update({
        "status": "running",
        "result_ref": "result://recovered",
        "checkpoint": {
            "phase": "result_persisted",
            "result_ref": "result://recovered",
            "value": {"answer": "recovered"},
            "quality_score": 0.8,
            "agent_name": "task_llm",
            "retry_count": 0,
            "side_effect_state": "committed",
        },
    })
    dispatcher = dispatcher_for(
        agent,
        task_execution_lease_store=lease_store,
        worker_id="worker-a",
    )
    running = task(status=AgentTaskStatus.RUNNING)

    recovered = asyncio.run(
        dispatcher.reconcile_task_execution_leases(AgentTaskDAG("run-1", (running,)))
    )

    assert recovered.task_map["a"].status == AgentTaskStatus.SUCCEEDED
    assert recovered.task_map["a"].result_ref == "result://recovered"
    output = asyncio.run(dispatcher.result_store.load("result://recovered"))
    assert output.value == {"answer": "recovered"}
    assert output.quality_score == 0.8
    task_result = asyncio.run(dispatcher.result_store.get_task_result("run-1", "a"))
    assert task_result.status == AgentTaskStatus.SUCCEEDED
    assert task_result.result_ref == "result://recovered"
    assert agent.calls == []


def test_dispatcher_restores_waiting_task_and_pending_record_from_lease_checkpoint():
    agent = FakeAgent()
    lease_store = FakeTaskExecutionLeaseStore()
    pending_record = {
        "run_id": "run-1",
        "task_id": "a",
        "agent_name": "task_llm",
        "pending_id": "pending-1",
        "execution_id": "pending-1",
        "execution_subject": "client-1",
        "kind": "operation_approval",
        "payload": {"effect": "write"},
        "status": "pending",
        "created_at": 1000.0,
        "expires_at": 2000.0,
    }
    lease_store.record.update({
        "status": "waiting",
        "checkpoint": {
            "phase": "waiting",
            "pending_record": pending_record,
            "side_effect_state": "not_started",
        },
    })
    dispatcher = dispatcher_for(
        agent,
        task_execution_lease_store=lease_store,
        worker_id="worker-a",
    )
    running = task(status=AgentTaskStatus.RUNNING)

    pending_snapshots = asyncio.run(
        dispatcher.recover_task_pending_snapshots(AgentTaskDAG("run-1", (running,)))
    )
    recovered = asyncio.run(
        dispatcher.reconcile_task_execution_leases(AgentTaskDAG("run-1", (running,)))
    )

    assert pending_snapshots == [pending_record]
    assert recovered.task_map["a"].status == AgentTaskStatus.WAITING_HUMAN
    assert recovered.task_map["a"].pending_id == "pending-1"
    assert recovered.task_map["a"].execution_subject == "client-1"


def test_dispatcher_claims_lease_with_current_run_owner_epoch():
    agent = FakeAgent()
    lease_store = FakeTaskExecutionLeaseStore()
    dispatcher = dispatcher_for(
        agent,
        task_execution_lease_store=lease_store,
        worker_id="worker-b",
        run_owner_epoch=9,
    )

    result = asyncio.run(dispatcher.execute(task()))

    assert result.outcome.status == AgentTaskStatus.SUCCEEDED
    assert lease_store.record["run_owner_epoch"] == 9
    assert agent.calls[0][1]["agent_fencing"]["run_owner_epoch"] == 9


class CheckpointingFakeAgent(FakeAgent):
    def __init__(self):
        super().__init__()
        self.resume_checkpoints = []

    async def execute(self, input_data, context, private_context, stream_callback=None):
        self.resume_checkpoints.append(private_context.get("_agent_task_resume_checkpoint"))
        checkpoint = private_context.get("_agent_task_checkpoint")
        await checkpoint({
            "phase": "agent_checkpoint",
            "effect": "read",
            "step": "source_loaded",
        })
        return await super().execute(input_data, context, private_context, stream_callback)


def test_dispatcher_persists_agent_cooperative_checkpoint_callback():
    agent = CheckpointingFakeAgent()
    lease_store = FakeTaskExecutionLeaseStore()
    dispatcher = dispatcher_for(
        agent,
        task_execution_lease_store=lease_store,
        worker_id="worker-a",
    )

    result = asyncio.run(dispatcher.execute(task()))

    assert result.outcome.status == AgentTaskStatus.SUCCEEDED
    assert lease_store.checkpoints[0]["phase"] == "agent_execution_started"
    checkpoint = lease_store.checkpoints[1]
    assert {
        key: checkpoint[key]
        for key in ("phase", "effect", "retry_count", "step")
    } == {
        "phase": "agent_checkpoint",
        "effect": "read",
        "retry_count": 0,
        "step": "source_loaded",
    }
    assert lease_store.checkpoints[-1]["phase"] == "result_persisted"


def test_dispatcher_passes_recovered_agent_checkpoint_to_private_context():
    agent = CheckpointingFakeAgent()
    saved_checkpoint = {
        "phase": "agent_checkpoint",
        "effect": "read",
        "step": "source_loaded",
        "cursor": 5,
    }
    lease_store = FakeTaskExecutionLeaseStore(checkpoint=saved_checkpoint)
    dispatcher = dispatcher_for(
        agent,
        task_execution_lease_store=lease_store,
        worker_id="worker-b",
    )

    result = asyncio.run(dispatcher.execute(task()))

    assert result.outcome.status == AgentTaskStatus.SUCCEEDED
    assert agent.resume_checkpoints == [saved_checkpoint]
    assert lease_store.checkpoints[0]["resume_checkpoint"] == saved_checkpoint


def test_dispatcher_recovers_approval_record_from_interrupted_read_resume():
    agent = FakeAgent()
    lease_store = FakeTaskExecutionLeaseStore()
    pending_record = {
        "run_id": "run-1",
        "task_id": "a",
        "agent_name": "task_llm",
        "pending_id": "pending-1",
        "execution_id": "pending-1",
        "execution_subject": "client-1",
        "kind": "operation_approval",
        "payload": {"effect": "read"},
        "status": "pending",
        "created_at": 1000.0,
        "expires_at": 2000.0,
    }
    lease_store.record.update({
        "status": "running",
        "checkpoint": {
            "phase": "tool_execution_completed",
            "effect": "read",
            "pending_id": "pending-1",
            "decision": "approve",
            "resume_checkpoint": {
                "phase": "waiting",
                "pending_record": pending_record,
            },
        },
    })
    dispatcher = dispatcher_for(
        agent,
        task_execution_lease_store=lease_store,
        worker_id="worker-b",
    )

    running = task(status=AgentTaskStatus.RUNNING)
    dag = AgentTaskDAG("run-1", (running,))
    recovered = asyncio.run(dispatcher.recover_task_pending_snapshots(dag))
    reconciled = asyncio.run(dispatcher.reconcile_task_execution_leases(dag))

    assert recovered == [pending_record]
    assert reconciled.task_map["a"].status == AgentTaskStatus.WAITING_HUMAN
    assert reconciled.task_map["a"].pending_id == "pending-1"


def test_dispatcher_resumes_task_with_fenced_checkpoint_writer():
    agent = CheckpointingFakeAgent()
    lease_store = FakeTaskExecutionLeaseStore(checkpoint={
        "phase": "waiting",
        "effect": "read",
        "pending_id": "pending-1",
    })
    lease_store.record["status"] = "waiting"
    dispatcher = dispatcher_for(
        agent,
        task_execution_lease_store=lease_store,
        worker_id="worker-b",
        run_owner_epoch=4,
    )
    pending = SimpleNamespace(
        run_id="run-1",
        task_id="a",
        agent_name="task_llm",
        pending_id="pending-1",
        execution_subject="client-1",
    )

    outcome = asyncio.run(dispatcher.resume(task(), pending, "approve"))

    assert outcome.status == AgentTaskStatus.SUCCEEDED
    assert lease_store.record["status"] == "completed"
    assert lease_store.completions == [outcome.result_ref]
    assert lease_store.checkpoints[0]["phase"] == "resume_execution_started"
    assert lease_store.checkpoints[0]["decision"] == "approve"
    assert lease_store.checkpoints[1]["phase"] == "agent_checkpoint"
    assert lease_store.checkpoints[-1]["phase"] == "result_persisted"
    assert agent.calls[0][1]["agent_fencing"]["run_owner_epoch"] == 4


def test_llm_task_agent_restores_completed_result_without_repeating_model_call():
    from clients.agents.task_agents.llm_agent import LLMTaskAgent

    class FakeLLM:
        def __init__(self):
            self.calls = 0

        async def chat_at_once(self, messages, **kwargs):
            self.calls += 1
            return "completed answer"

        def extract_after_think(self, response):
            return response

        def extract_thought(self, response):
            return ""

    async def run():
        model = FakeLLM()
        agent = LLMTaskAgent(model, name="task_llm")
        checkpoints = []

        async def checkpoint(value):
            checkpoints.append(dict(value))
            return len(checkpoints)

        input_data = {"description": "answer", "model_id": "model-a"}
        context = {"original_query": "original question"}
        first = await agent.execute(input_data, dict(context), {"_agent_task_checkpoint": checkpoint})
        restored = await agent.execute(
            input_data,
            dict(context),
            {"_agent_task_resume_checkpoint": checkpoints[-1]},
        )

        assert first.data == "completed answer"
        assert restored.data == "completed answer"
        assert model.calls == 1
        assert checkpoints[-1]["phase"] == "agent_result_completed"
        assert checkpoints[-1]["agent_checkpoint_schema_version"] == 1
        assert checkpoints[-1]["input_fingerprint"]

    asyncio.run(run())


def test_rag_task_agent_restores_completed_result_and_retrieval_metadata():
    from clients.agents.task_agents.rag_agent import RAGTaskAgent

    class FakeRAG:
        def __init__(self):
            self.calls = 0
            self.last_retrieved_chunk_ids = ["chunk-1", "chunk-2"]

        async def generate_answer(self, query, stream_callback=None, **kwargs):
            self.calls += 1
            return {"answer": "retrieved answer", "thought": ""}

    async def run():
        rag = FakeRAG()
        agent = RAGTaskAgent(None, rag_instance=rag, name="task_rag")
        checkpoints = []

        async def checkpoint(value):
            checkpoints.append(dict(value))
            return len(checkpoints)

        input_data = {"description": "retrieve answer", "model_id": "model-a"}
        context = {"original_query": "original question"}
        first = await agent.execute(input_data, dict(context), {"_agent_task_checkpoint": checkpoint})
        restored_context = {"original_query": "original question"}
        restored = await agent.execute(
            input_data,
            restored_context,
            {"_agent_task_resume_checkpoint": checkpoints[-1]},
        )

        assert first.data == "retrieved answer"
        assert restored.data == "retrieved answer"
        assert rag.calls == 1
        assert restored_context["last_retrieved_chunk_ids"] == ["chunk-1", "chunk-2"]
        assert checkpoints[-1]["phase"] == "agent_result_completed"

    asyncio.run(run())


def test_scheduler_requeues_task_after_explicit_safe_retry_confirmation():
    from application.runtime.task_dag_scheduler import TaskExecutionOutcome
    from domain.runtime.task_dag import TaskRetryPolicy

    async def run():
        scheduler = TaskDAGScheduler()
        running = task(
            status=AgentTaskStatus.RUNNING,
            retry_policy=TaskRetryPolicy(max_attempts=2),
        )

        updated = await scheduler._apply_outcome(
            running,
            TaskExecutionOutcome(
                AgentTaskStatus.READY,
                side_effect_state="not_started",
            ),
        )

        assert updated.status == AgentTaskStatus.READY
        assert updated.retry_count == 1
        assert updated.side_effect_state == "not_started"
        assert updated.finished_at is None

    asyncio.run(run())


def test_scheduler_rejects_safe_retry_confirmation_when_attempt_budget_is_exhausted():
    from application.runtime.task_dag_scheduler import TaskExecutionOutcome

    async def run():
        scheduler = TaskDAGScheduler()
        running = task(status=AgentTaskStatus.RUNNING)

        with pytest.raises(ValueError, match="retry limit"):
            await scheduler._apply_outcome(
                running,
                TaskExecutionOutcome(
                    AgentTaskStatus.READY,
                    side_effect_state="not_started",
                ),
            )

    asyncio.run(run())


def test_dispatcher_requeues_task_after_evidence_backed_safe_retry():
    from domain.runtime.task_dag import TaskRetryPolicy

    agent = FakeAgent()
    lease_store = FakeTaskExecutionLeaseStore()
    lease_store.record.update({
        "status": "available",
        "checkpoint": {
            "phase": "reconciled_retry",
            "effect": "non_idempotent_write",
            "retry_count": 1,
        },
    })
    original = task(retry_policy=TaskRetryPolicy(max_attempts=2))
    dag = AgentTaskDAG("run-1", (original,))
    dispatcher = dispatcher_for(
        agent,
        task_execution_lease_store=lease_store,
        worker_id="worker-b",
    )

    reconciled = asyncio.run(dispatcher.reconcile_task_execution_leases(dag))

    assert reconciled.task_map["a"].status == AgentTaskStatus.READY
    assert reconciled.task_map["a"].retry_count == 1
    assert reconciled.task_map["a"].side_effect_state == "not_started"


def test_dispatcher_rejects_safe_retry_when_task_attempt_budget_is_exhausted():
    from domain.runtime.task_dag import TaskRetryPolicy

    agent = FakeAgent()
    lease_store = FakeTaskExecutionLeaseStore()
    lease_store.record.update({
        "status": "available",
        "checkpoint": {
            "phase": "reconciled_retry",
            "effect": "non_idempotent_write",
            "retry_count": 1,
        },
    })
    original = task(retry_policy=TaskRetryPolicy(max_attempts=1))
    dag = AgentTaskDAG("run-1", (original,))
    dispatcher = dispatcher_for(
        agent,
        task_execution_lease_store=lease_store,
        worker_id="worker-b",
    )

    reconciled = asyncio.run(dispatcher.reconcile_task_execution_leases(dag))

    assert reconciled.task_map["a"].status == AgentTaskStatus.FAILED
    assert reconciled.task_map["a"].error == "task retry limit has been reached after side-effect reconciliation"


def test_dispatcher_converts_interrupted_non_idempotent_write_into_reconciliation_pending():
    from clients.agents.operation_fingerprint import arguments_fingerprint

    arguments = {"record_id": "record-1"}
    fingerprint = arguments_fingerprint(arguments)
    lease_store = FakeTaskExecutionLeaseStore()
    lease_store.record.update({
        "status": "running",
        "epoch": 1,
        "run_owner_epoch": 1,
        "updated_at": datetime.now(timezone.utc).timestamp(),
        "checkpoint": {
            "phase": "tool_execution_started",
            "tool_name": "write_record",
            "effect": "non_idempotent_write",
            "provider": "test-provider",
            "transport": "mcp",
            "tool_schema_version": "schema-1",
            "tool_checkpoint_schema_version": 1,
            "tool_identity_schema_version": 1,
            "tool_identity_fingerprint": "tool-identity-1",
            "arguments_fingerprint": fingerprint,
            "operation_id": "operation-1",
            "operation": {
                "effect": "non_idempotent_write",
                "arguments_fingerprint": fingerprint,
                "tool_schema_version": "schema-1",
                "resource_id": "record-1",
            },
        },
    })
    dispatcher = dispatcher_for(
        FakeAgent(),
        task_execution_lease_store=lease_store,
        worker_id="worker-b",
        run_owner_epoch=2,
    )
    interrupted = task(
        status=AgentTaskStatus.RUNNING,
        input={
            "description": "write record",
            "tool_name": "write_record",
            "arguments": arguments,
            "effect": "non_idempotent_write",
        },
    )
    dag = AgentTaskDAG("run-1", (interrupted,))

    pending_records = asyncio.run(dispatcher.recover_task_pending_snapshots(dag))
    reconciled = asyncio.run(dispatcher.reconcile_task_execution_leases(dag))

    assert lease_store.record["status"] == "uncertain"
    assert lease_store.record["run_owner_epoch"] == 2
    assert len(pending_records) == 1
    pending = pending_records[0]
    assert pending["kind"] == "write_outcome_confirmation"
    assert pending["payload"]["operation_id"] == "operation-1"
    assert pending["payload"]["task_execution_epoch"] == lease_store.record["epoch"]
    from application.runtime.task_pending import TaskPendingRegistry
    restored_pending = asyncio.run(TaskPendingRegistry().restore_run("run-1", pending_records))
    assert restored_pending[0].kind == "write_outcome_confirmation"
    assert reconciled.task_map["a"].status == AgentTaskStatus.WAITING_HUMAN
    assert reconciled.task_map["a"].pending_id == pending["pending_id"]


def test_dispatcher_fails_closed_when_interrupted_write_arguments_cannot_be_safely_recovered():
    lease_store = FakeTaskExecutionLeaseStore()
    lease_store.record.update({
        "status": "uncertain",
        "updated_at": datetime.now(timezone.utc).timestamp(),
        "checkpoint": {
            "phase": "tool_execution_started",
            "tool_name": "write_record",
            "effect": "non_idempotent_write",
            "tool_schema_version": "schema-1",
            "tool_identity_fingerprint": "tool-identity-1",
            "arguments_fingerprint": "invalid",
            "operation": {
                "effect": "non_idempotent_write",
                "arguments_fingerprint": "invalid",
                "tool_schema_version": "schema-1",
            },
        },
    })
    dispatcher = dispatcher_for(
        FakeAgent(),
        task_execution_lease_store=lease_store,
        worker_id="worker-a",
    )
    interrupted = task(
        status=AgentTaskStatus.RUNNING,
        input={
            "description": "write record",
            "tool_name": "write_record",
            "arguments": {"record_id": "record-1"},
            "effect": "non_idempotent_write",
        },
    )
    dag = AgentTaskDAG("run-1", (interrupted,))

    pending_records = asyncio.run(dispatcher.recover_task_pending_snapshots(dag))
    reconciled = asyncio.run(dispatcher.reconcile_task_execution_leases(dag))

    assert pending_records == []
    assert reconciled.task_map["a"].status == AgentTaskStatus.FAILED
    assert reconciled.task_map["a"].side_effect_state == "uncertain"


def test_dispatcher_resolves_uncertain_write_as_safe_retry_with_operator_evidence():
    from domain.runtime.task_dag import TaskRetryPolicy

    lease_store = FakeTaskExecutionLeaseStore()
    lease_store.record.update({
        "status": "uncertain",
        "epoch": 4,
        "run_owner_epoch": 2,
        "checkpoint": {
            "phase": "tool_execution_started",
            "effect": "non_idempotent_write",
            "operation_id": "operation-1",
            "arguments_fingerprint": "arguments-1",
            "tool_identity_fingerprint": "tool-identity-1",
        },
    })
    dispatcher = dispatcher_for(
        FakeAgent(),
        task_execution_lease_store=lease_store,
        worker_id="worker-b",
        run_owner_epoch=2,
    )
    waiting = task(
        status=AgentTaskStatus.WAITING_HUMAN,
        retry_policy=TaskRetryPolicy(max_attempts=2),
        input={"description": "write", "effect": "non_idempotent_write"},
    )
    pending = SimpleNamespace(
        run_id="run-1",
        task_id="a",
        agent_name="task_llm",
        kind="write_outcome_confirmation",
        decision_id="decision-1",
        payload={
            "operation_id": "operation-1",
            "arguments_fingerprint": "arguments-1",
            "tool_identity_fingerprint": "tool-identity-1",
            "task_execution_epoch": 4,
            "run_owner_epoch": 2,
        },
    )

    outcome = asyncio.run(
        dispatcher.resume(
            waiting,
            pending,
            "confirm_retry",
            {"feedback": "Provider lookup confirmed the operation was not applied"},
        )
    )

    assert outcome.status == AgentTaskStatus.READY
    assert lease_store.record["status"] == "available"
    assert lease_store.record["checkpoint"]["phase"] == "reconciled_retry"
    assert lease_store.record["reconciliation"]["outcome"] == "not_applied"


def test_dispatcher_resolves_uncertain_write_as_completed_and_persists_result():
    lease_store = FakeTaskExecutionLeaseStore()
    lease_store.record.update({
        "status": "uncertain",
        "epoch": 5,
        "run_owner_epoch": 3,
        "checkpoint": {
            "phase": "tool_execution_started",
            "effect": "non_idempotent_write",
            "operation_id": "operation-2",
            "arguments_fingerprint": "arguments-2",
            "tool_identity_fingerprint": "tool-identity-2",
        },
    })
    dispatcher = dispatcher_for(
        FakeAgent(),
        task_execution_lease_store=lease_store,
        worker_id="worker-c",
        run_owner_epoch=3,
    )
    waiting = task(
        status=AgentTaskStatus.WAITING_HUMAN,
        input={"description": "write", "effect": "non_idempotent_write"},
    )
    pending = SimpleNamespace(
        run_id="run-1",
        task_id="a",
        agent_name="task_llm",
        kind="write_outcome_confirmation",
        decision_id="decision-2",
        payload={
            "operation_id": "operation-2",
            "arguments_fingerprint": "arguments-2",
            "tool_identity_fingerprint": "tool-identity-2",
            "task_execution_epoch": 5,
            "run_owner_epoch": 3,
        },
    )

    outcome = asyncio.run(
        dispatcher.resume(
            waiting,
            pending,
            "mark_completed",
            {
                "feedback": "Provider audit confirms completion",
                "data": {
                    "result": {"record_id": "record-1", "updated": True},
                    "evidence_ref": "provider-audit-1",
                },
            },
        )
    )

    assert outcome.status == AgentTaskStatus.SUCCEEDED
    assert outcome.side_effect_state == "committed"
    assert lease_store.record["status"] == "completed"
    assert lease_store.record["reconciliation"]["evidence_ref"] == "provider-audit-1"
    assert lease_store.record["checkpoint"]["phase"] == "result_persisted"
    output = asyncio.run(dispatcher.result_store.load(outcome.result_ref))
    task_result = asyncio.run(dispatcher.result_store.get_task_result("run-1", "a"))
    assert output.value == {"record_id": "record-1", "updated": True}
    assert task_result.status == AgentTaskStatus.SUCCEEDED


def test_dispatcher_rejects_stale_owner_during_uncertain_write_reconciliation():
    lease_store = FakeTaskExecutionLeaseStore()
    lease_store.record.update({
        "status": "uncertain",
        "epoch": 5,
        "run_owner_epoch": 3,
        "checkpoint": {
            "phase": "tool_execution_started",
            "effect": "non_idempotent_write",
            "operation_id": "operation-2",
            "arguments_fingerprint": "arguments-2",
            "tool_identity_fingerprint": "tool-identity-2",
        },
    })
    dispatcher = dispatcher_for(
        FakeAgent(),
        task_execution_lease_store=lease_store,
        worker_id="worker-old",
        run_owner_epoch=2,
    )
    waiting = task(
        status=AgentTaskStatus.WAITING_HUMAN,
        input={"description": "write", "effect": "non_idempotent_write"},
    )
    pending = SimpleNamespace(
        run_id="run-1",
        task_id="a",
        agent_name="task_llm",
        kind="write_outcome_confirmation",
        decision_id="decision-3",
        payload={
            "operation_id": "operation-2",
            "arguments_fingerprint": "arguments-2",
            "tool_identity_fingerprint": "tool-identity-2",
            "task_execution_epoch": 5,
            "run_owner_epoch": 3,
        },
    )

    with pytest.raises(RuntimeError, match="lease identity is stale"):
        asyncio.run(dispatcher.resume(waiting, pending, "confirm_retry", {}))

    assert lease_store.record["status"] == "uncertain"


def test_mcp_client_execution_result_is_checkpointed_and_restored():
    agent = MCPTaskAgent(None)
    input_data = {"tool_name": "browser.click", "description": "click the requested item", "effect": "non_idempotent_write"}
    checkpoints = []

    async def checkpoint(value):
        checkpoints.append(dict(value))
        return len(checkpoints)

    context = runtime_context(
        task_id="task-1",
        last_client_execution={
            "success": True,
            "data": {"title": "Original result"},
            "error": "Success",
        },
    )
    first = asyncio.run(agent.execute(
        input_data,
        context,
        {"_agent_task_checkpoint": checkpoint},
    ))

    assert first.status == AgentStatus.SUCCESS
    assert checkpoints[-1]["phase"] == "agent_result_completed"
    assert checkpoints[-1]["agent_name"] == agent.name
    assert checkpoints[-1]["agent_checkpoint_schema_version"] == 1
    assert checkpoints[-1]["effect"] == "non_idempotent_write"
    assert checkpoints[-1]["side_effect_state"] == "committed"

    restored_context = runtime_context(
        task_id="task-1",
        last_client_execution={
            "success": False,
            "data": {"title": "Conflicting replay"},
            "error": "different replay",
        },
    )
    restored = asyncio.run(agent.execute(
        input_data,
        restored_context,
        {"_agent_task_resume_checkpoint": checkpoints[-1]},
    ))

    assert restored.status == first.status
    assert restored.data == first.data
    assert restored.message == first.message


def test_dispatcher_uses_authoritative_provider_query_to_restore_completed_write():
    class ProviderReconcileAgent(FakeAgent):
        def __init__(self):
            super().__init__()
            self.reconciliation_context = None

        async def reconcile_tool_operation(self, name, checkpoint, context):
            self.reconciliation_context = (name, checkpoint, context)
            return {
                "outcome": "completed",
                "result": {"record_id": "record-1", "updated": True},
                "evidence_ref": "provider-operation-1",
            }

    arguments = {"record_id": "record-1"}
    from clients.agents.operation_fingerprint import arguments_fingerprint
    fingerprint = arguments_fingerprint(arguments)
    agent = ProviderReconcileAgent()
    lease_store = FakeTaskExecutionLeaseStore()
    lease_store.record.update({
        "status": "running",
        "epoch": 1,
        "run_owner_epoch": 1,
        "updated_at": datetime.now(timezone.utc).timestamp(),
        "checkpoint": {
            "phase": "tool_execution_started",
            "tool_name": "write_record",
            "effect": "non_idempotent_write",
            "provider": "test-provider",
            "transport": "mcp",
            "tool_schema_version": "schema-1",
            "tool_identity_fingerprint": "tool-identity-1",
            "arguments_fingerprint": fingerprint,
            "operation_id": "operation-1",
            "operation": {
                "effect": "non_idempotent_write",
                "arguments_fingerprint": fingerprint,
                "tool_schema_version": "schema-1",
            },
        },
    })
    dispatcher = dispatcher_for(
        agent,
        task_execution_lease_store=lease_store,
        worker_id="worker-b",
        run_owner_epoch=2,
    )
    interrupted = task(
        status=AgentTaskStatus.RUNNING,
        input={
            "description": "write record",
            "arguments": arguments,
            "effect": "non_idempotent_write",
        },
    )
    dag = AgentTaskDAG("run-1", (interrupted,))

    pending_records = asyncio.run(dispatcher.recover_task_pending_snapshots(dag))
    reconciled = asyncio.run(dispatcher.reconcile_task_execution_leases(dag))

    assert pending_records == []
    assert lease_store.record["status"] == "completed"
    assert lease_store.record["reconciliation"]["source"] == "provider"
    assert reconciled.task_map["a"].status == AgentTaskStatus.SUCCEEDED
    output = asyncio.run(dispatcher.result_store.load(reconciled.task_map["a"].result_ref))
    assert output.value == {"record_id": "record-1", "updated": True}
    assert agent.reconciliation_context[0] == "write_record"
    assert agent.reconciliation_context[2]["agent_fencing"]["run_owner_epoch"] == 2


def test_dispatcher_uses_authoritative_provider_query_to_retry_not_applied_write():
    from domain.runtime.task_dag import TaskRetryPolicy
    from clients.agents.operation_fingerprint import arguments_fingerprint

    class ProviderReconcileAgent(FakeAgent):
        async def reconcile_tool_operation(self, name, checkpoint, context):
            return {
                "outcome": "not_applied",
                "evidence_ref": "provider-operation-not-applied",
            }

    arguments = {"record_id": "record-1"}
    fingerprint = arguments_fingerprint(arguments)
    lease_store = FakeTaskExecutionLeaseStore()
    lease_store.record.update({
        "status": "running",
        "epoch": 1,
        "run_owner_epoch": 1,
        "updated_at": datetime.now(timezone.utc).timestamp(),
        "checkpoint": {
            "phase": "tool_execution_started",
            "tool_name": "write_record",
            "effect": "non_idempotent_write",
            "provider": "test-provider",
            "transport": "mcp",
            "tool_schema_version": "schema-1",
            "tool_identity_fingerprint": "tool-identity-1",
            "arguments_fingerprint": fingerprint,
            "operation_id": "operation-1",
            "operation": {
                "effect": "non_idempotent_write",
                "arguments_fingerprint": fingerprint,
                "tool_schema_version": "schema-1",
            },
        },
    })
    dispatcher = dispatcher_for(
        ProviderReconcileAgent(),
        task_execution_lease_store=lease_store,
        worker_id="worker-b",
        run_owner_epoch=2,
    )
    interrupted = task(
        status=AgentTaskStatus.RUNNING,
        retry_policy=TaskRetryPolicy(max_attempts=2),
        input={
            "description": "write record",
            "arguments": arguments,
            "effect": "non_idempotent_write",
        },
    )
    dag = AgentTaskDAG("run-1", (interrupted,))

    pending_records = asyncio.run(dispatcher.recover_task_pending_snapshots(dag))
    reconciled = asyncio.run(dispatcher.reconcile_task_execution_leases(dag))

    assert pending_records == []
    assert lease_store.record["status"] == "available"
    assert lease_store.record["checkpoint"]["phase"] == "reconciled_retry"
    assert reconciled.task_map["a"].status == AgentTaskStatus.READY
    assert reconciled.task_map["a"].retry_count == 1
    assert reconciled.task_map["a"].side_effect_state == "not_started"


def test_dispatcher_closes_uncertain_write_as_failed_when_manual_retry_budget_is_exhausted():
    lease_store = FakeTaskExecutionLeaseStore()
    lease_store.record.update({
        "status": "uncertain",
        "epoch": 4,
        "run_owner_epoch": 2,
        "checkpoint": {
            "phase": "tool_execution_started",
            "effect": "non_idempotent_write",
            "operation_id": "operation-1",
            "arguments_fingerprint": "arguments-1",
            "tool_identity_fingerprint": "tool-identity-1",
        },
    })
    dispatcher = dispatcher_for(
        FakeAgent(),
        task_execution_lease_store=lease_store,
        worker_id="worker-b",
        run_owner_epoch=2,
    )
    waiting = task(status=AgentTaskStatus.WAITING_HUMAN)
    pending = SimpleNamespace(
        run_id="run-1",
        task_id="a",
        agent_name="task_llm",
        kind="write_outcome_confirmation",
        decision_id="decision-4",
        payload={
            "operation_id": "operation-1",
            "arguments_fingerprint": "arguments-1",
            "tool_identity_fingerprint": "tool-identity-1",
            "task_execution_epoch": 4,
            "run_owner_epoch": 2,
        },
    )

    outcome = asyncio.run(
        dispatcher.resume(
            waiting,
            pending,
            "confirm_retry",
            {"feedback": "Provider lookup confirmed the operation was not applied"},
        )
    )

    assert outcome.status == AgentTaskStatus.FAILED
    assert outcome.side_effect_state == "not_started"
    assert lease_store.record["status"] == "failed"
    assert lease_store.record["checkpoint"]["phase"] == "reconciled_failed"
    task_result = asyncio.run(dispatcher.result_store.get_task_result("run-1", "a"))
    assert task_result.status == AgentTaskStatus.FAILED
    assert task_result.error_code == "task_retry_limit_reached_after_side_effect_reconciliation"


def test_dispatcher_closes_provider_confirmed_unapplied_write_when_retry_budget_is_exhausted():
    from clients.agents.operation_fingerprint import arguments_fingerprint

    class ProviderReconcileAgent(FakeAgent):
        async def reconcile_tool_operation(self, name, checkpoint, context):
            return {
                "outcome": "not_applied",
                "evidence_ref": "provider-operation-not-applied",
            }

    arguments = {"record_id": "record-1"}
    fingerprint = arguments_fingerprint(arguments)
    lease_store = FakeTaskExecutionLeaseStore()
    lease_store.record.update({
        "status": "running",
        "epoch": 1,
        "run_owner_epoch": 1,
        "updated_at": datetime.now(timezone.utc).timestamp(),
        "checkpoint": {
            "phase": "tool_execution_started",
            "tool_name": "write_record",
            "effect": "non_idempotent_write",
            "provider": "test-provider",
            "tool_schema_version": "schema-1",
            "tool_identity_fingerprint": "tool-identity-1",
            "arguments_fingerprint": fingerprint,
            "operation_id": "operation-1",
            "operation": {
                "effect": "non_idempotent_write",
                "arguments_fingerprint": fingerprint,
                "tool_schema_version": "schema-1",
            },
        },
    })
    dispatcher = dispatcher_for(
        ProviderReconcileAgent(),
        task_execution_lease_store=lease_store,
        worker_id="worker-b",
        run_owner_epoch=2,
    )
    interrupted = task(
        status=AgentTaskStatus.RUNNING,
        input={
            "description": "write record",
            "arguments": arguments,
            "effect": "non_idempotent_write",
        },
    )
    dag = AgentTaskDAG("run-1", (interrupted,))

    pending_records = asyncio.run(dispatcher.recover_task_pending_snapshots(dag))
    reconciled = asyncio.run(dispatcher.reconcile_task_execution_leases(dag))

    assert pending_records == []
    assert lease_store.record["status"] == "failed"
    assert lease_store.record["checkpoint"]["phase"] == "reconciled_failed"
    assert reconciled.task_map["a"].status == AgentTaskStatus.FAILED
    assert reconciled.task_map["a"].side_effect_state == "not_started"
    task_result = asyncio.run(dispatcher.result_store.get_task_result("run-1", "a"))
    assert task_result.error_code == "provider_confirmed_not_applied_retry_exhausted"


def test_dispatcher_restores_committed_agent_result_checkpoint_as_ready():
    lease_store = FakeTaskExecutionLeaseStore()
    lease_store.record.update({
        "status": "running",
        "worker_id": "worker-old",
        "epoch": 3,
        "run_owner_epoch": 1,
        "checkpoint_version": 1,
        "checkpoint": {
            "phase": "agent_result_completed",
            "effect": "non_idempotent_write",
            "side_effect_state": "committed",
            "agent_name": "MCPTaskAgent",
            "input_fingerprint": "task-fingerprint",
            "result_data": "client action completed",
            "message": "Client tool execution result: Success",
            "metadata": {
                "effect": "non_idempotent_write",
                "side_effect_state": "committed",
            },
            "next_agent": "verification",
        },
    })
    agent = FakeAgent()
    dispatcher = dispatcher_for(
        agent,
        task_execution_lease_store=lease_store,
        worker_id="worker-new",
        run_owner_epoch=2,
    )
    interrupted = task(
        status=AgentTaskStatus.RUNNING,
        input={
            "description": "client action",
            "tool_name": "browser.click",
            "effect": "non_idempotent_write",
        },
    )
    dag = AgentTaskDAG("run-1", (interrupted,))

    pending = asyncio.run(dispatcher.recover_task_pending_snapshots(dag))
    recovered = asyncio.run(dispatcher.reconcile_task_execution_leases(dag))

    assert pending == []
    assert recovered.task_map["a"].status == AgentTaskStatus.READY
    assert recovered.task_map["a"].side_effect_state == "committed"
    assert agent.calls == []


def test_dispatcher_fails_closed_for_legacy_write_checkpoint_without_recovery_identity():
    lease_store = FakeTaskExecutionLeaseStore()
    lease_store.record.update({
        "status": "running",
        "checkpoint": {
            "phase": "tool_execution_started",
            "effect": "non_idempotent_write",
            "recovery_disposition": "fail_closed",
            "legacy_checkpoint_schema_version": 1,
        },
    })
    dispatcher = dispatcher_for(
        FakeAgent(),
        task_execution_lease_store=lease_store,
        worker_id="worker-a",
        run_owner_epoch=1,
    )
    running = task(
        status=AgentTaskStatus.RUNNING,
        input={"effect": "non_idempotent_write"},
    )

    reconciled = asyncio.run(
        dispatcher.reconcile_task_execution_leases(AgentTaskDAG("run-1", (running,)))
    )

    assert reconciled.task_map["a"].status == AgentTaskStatus.FAILED
    assert reconciled.task_map["a"].side_effect_state == "uncertain"
    assert reconciled.task_map["a"].error == "legacy_task_checkpoint_requires_fail_closed_recovery"


def test_dispatcher_replays_legacy_read_checkpoint_after_safe_migration():
    lease_store = FakeTaskExecutionLeaseStore()
    lease_store.record.update({
        "status": "running",
        "checkpoint": {
            "phase": "tool_execution_completed",
            "effect": "read",
            "recovery_disposition": "replay_read",
            "legacy_checkpoint_schema_version": 1,
        },
    })
    dispatcher = dispatcher_for(
        FakeAgent(),
        task_execution_lease_store=lease_store,
        worker_id="worker-a",
        run_owner_epoch=1,
    )
    running = task(
        status=AgentTaskStatus.RUNNING,
        input={"effect": "read"},
    )

    reconciled = asyncio.run(
        dispatcher.reconcile_task_execution_leases(AgentTaskDAG("run-1", (running,)))
    )

    assert reconciled.task_map["a"].status == AgentTaskStatus.READY
    assert reconciled.task_map["a"].side_effect_state == "none"


def test_llm_agent_replays_unknown_agent_checkpoint_schema():
    from clients.agents.task_agents.llm_agent import LLMTaskAgent

    class FakeLLM:
        def __init__(self):
            self.calls = 0

        async def chat_at_once(self, messages, **kwargs):
            self.calls += 1
            return "fresh answer"

        def extract_after_think(self, response):
            return response

        def extract_thought(self, response):
            return ""

    async def run():
        model = FakeLLM()
        agent = LLMTaskAgent(model, name="task_llm")
        input_data = {"description": "answer question"}
        context = {"original_query": "question"}
        messages = agent._build_task_messages(input_data, context)
        fingerprint = agent._agent_checkpoint_fingerprint(messages)
        legacy_checkpoint = {
            "agent_checkpoint_schema_version": 999,
            "phase": "agent_result_completed",
            "agent_name": "task_llm",
            "effect": "read",
            "side_effect_state": "none",
            "input_fingerprint": fingerprint,
            "result_data": "stale answer",
        }

        result = await agent.execute(
            input_data,
            context,
            {"_agent_task_resume_checkpoint": legacy_checkpoint},
        )

        assert result.data == "fresh answer"
        assert model.calls == 1

    asyncio.run(run())
