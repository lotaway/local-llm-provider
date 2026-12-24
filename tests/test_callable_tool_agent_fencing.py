import asyncio
from contextlib import asynccontextmanager

import pytest

from clients.agents.callable_tool_agent import CallableToolAgent
from clients.agents.agent_base import AgentResult, AgentStatus
from clients.agents.operation_fingerprint import arguments_fingerprint


class FakeResourceLockManager:
    def __init__(self, token=7, valid=True):
        self.token = token
        self.valid = valid
        self.acquired = []
        self.validated = []

    @asynccontextmanager
    async def acquire(self, key):
        self.acquired.append(key)
        yield self.token

    def validate_fencing_token(self, key, token):
        self.validated.append((key, token))
        return self.valid


class FencedProvider:
    def __init__(self):
        self.calls = []

    async def __call__(self, query, task, context):
        return {"applied": True}

    async def execute_fenced(
        self,
        query,
        task,
        context,
        resource_key,
        fencing_token,
        operation_id="",
        run_id="",
        task_id="",
        run_owner_epoch=None,
        task_epoch=None,
    ):
        self.calls.append({
            "query": query,
            "task": task,
            "context": dict(context),
            "resource_key": resource_key,
            "fencing_token": fencing_token,
            "operation_id": operation_id,
            "run_id": run_id,
            "task_id": task_id,
            "run_owner_epoch": run_owner_epoch,
            "task_epoch": task_epoch,
        })
        return {"applied": True}


def make_agent(provider, provider_fencing="atomic", lock_manager=None):
    agent = CallableToolAgent()
    agent.resource_lock_manager = lock_manager or FakeResourceLockManager()
    agent.register_tool(
        "write_record",
        provider,
        effect="write",
        provider="test-provider",
        provider_fencing=provider_fencing,
        operation_builder=lambda arguments: {"resource": arguments["record_id"]},
    )
    return agent


def test_atomic_provider_receives_validated_resource_fencing_context():
    provider = FencedProvider()
    lock_manager = FakeResourceLockManager(token=19)
    agent = make_agent(provider, lock_manager=lock_manager)
    context = {
        "original_query": "update record",
        "tool_arguments": {"record_id": "record-1"},
        "_resource_fencing_token": 3,
        "_resource_fencing_key": "previous-resource",
        "agent_fencing": {
            "run_id": "run-1",
            "task_id": "task-1",
            "worker_id": "worker-a",
            "epoch": 8,
            "run_owner_epoch": 3,
        },
        "operation_id": "operation-1",
    }

    result = asyncio.run(
        agent._call_tool_with_lock(
            agent.tools["write_record"],
            "write_record",
            "Update record",
            context,
        )
    )

    assert result == {"applied": True}
    assert lock_manager.acquired == ["callable:test-provider:record-1"]
    assert lock_manager.validated == [("callable:test-provider:record-1", 19)]
    assert provider.calls[0]["resource_key"] == "callable:test-provider:record-1"
    assert provider.calls[0]["fencing_token"] == 19
    assert provider.calls[0]["operation_id"] == "operation-1"
    assert provider.calls[0]["run_id"] == "run-1"
    assert provider.calls[0]["task_id"] == "task-1"
    assert provider.calls[0]["run_owner_epoch"] == 3
    assert provider.calls[0]["task_epoch"] == 8
    assert provider.calls[0]["context"]["_resource_fencing_token"] == 19
    assert provider.calls[0]["context"]["_resource_fencing_key"] == "callable:test-provider:record-1"
    assert context["_resource_fencing_token"] == 3
    assert context["_resource_fencing_key"] == "previous-resource"


def test_write_provider_without_atomic_declaration_fails_closed():
    provider = FencedProvider()
    agent = make_agent(provider, provider_fencing="")

    with pytest.raises(RuntimeError, match="does not declare atomic fencing support"):
        asyncio.run(
            agent._call_tool_with_lock(
                agent.tools["write_record"],
                "write_record",
                "Update record",
                {"tool_arguments": {"record_id": "record-1"}},
            )
        )

    assert provider.calls == []


def test_write_provider_without_execute_fenced_fails_closed():
    called = []

    async def ordinary_provider(query, task, context):
        called.append(True)
        return {"applied": True}

    agent = make_agent(ordinary_provider)

    with pytest.raises(RuntimeError, match="does not implement atomic fenced execution"):
        asyncio.run(
            agent._call_tool_with_lock(
                agent.tools["write_record"],
                "write_record",
                "Update record",
                {"tool_arguments": {"record_id": "record-1"}},
            )
        )

    assert called == []


def test_stale_fencing_token_prevents_provider_execution():
    provider = FencedProvider()
    lock_manager = FakeResourceLockManager(token=20, valid=False)
    agent = make_agent(provider, lock_manager=lock_manager)

    with pytest.raises(RuntimeError, match="fencing token is stale or unsupported"):
        asyncio.run(
            agent._call_tool_with_lock(
                agent.tools["write_record"],
                "write_record",
                "Update record",
                {"tool_arguments": {"record_id": "record-1"}},
            )
        )

    assert provider.calls == []


def test_builtin_figma_rest_write_fails_closed_without_downstream_atomic_fencing():
    from clients.agents.task_agents.figma_agent import FigmaRestAgent

    class FigmaClient:
        def __init__(self):
            self.calls = []

        def request(self, *args, **kwargs):
            self.calls.append((args, kwargs))
            return {"deleted": True}

    client = FigmaClient()
    agent = FigmaRestAgent(client=client)
    agent.resource_lock_manager = FakeResourceLockManager()

    with pytest.raises(RuntimeError, match="does not declare atomic fencing support"):
        asyncio.run(
            agent._call_tool_with_lock(
                agent.tools["figma.delete_file_comment"],
                "figma.delete_file_comment",
                "Delete comment",
                {"tool_arguments": {"file_key": "file-1", "comment_id": "comment-1"}},
            )
        )

    assert client.calls == []


def test_builtin_figma_read_remains_available_without_provider_fencing():
    from clients.agents.task_agents.figma_agent import FigmaRestAgent

    class FigmaClient:
        def __init__(self):
            self.calls = []

        def request(self, method, path, **kwargs):
            self.calls.append((method, path, kwargs))
            return {"id": "user-1"}

    client = FigmaClient()
    agent = FigmaRestAgent(client=client)
    agent.resource_lock_manager = FakeResourceLockManager()

    result = asyncio.run(
        agent._call_tool_with_lock(
            agent.tools["figma.get_current_user"],
            "figma.get_current_user",
            "Read current user",
            {"tool_arguments": {}},
        )
    )

    assert result == {"id": "user-1"}
    assert client.calls == [("GET", "/v1/me", {"params": {}, "body": None, "effect": "read", "correlation_id": ""})]


def test_execute_emits_durable_checkpoints_around_tool_invocation():
    agent = CallableToolAgent()
    calls = []

    async def provider(query, task, context):
        calls.append((query, task, dict(context)))
        return {"read": True}

    checkpoints = []

    async def checkpoint(value):
        checkpoints.append(dict(value))
        return len(checkpoints)

    agent.register_tool(
        "read_record",
        provider,
        effect="read",
        provider="test-provider",
    )

    result = asyncio.run(
        agent.execute(
            {
                "tool_name": "read_record",
                "description": "read record",
                "arguments": {"record_id": "record-1"},
            },
            {"original_query": "read record"},
            {"_agent_task_checkpoint": checkpoint},
        )
    )

    assert result.status == AgentStatus.SUCCESS
    assert len(calls) == 1
    assert [item["phase"] for item in checkpoints] == [
        "tool_execution_started",
        "tool_execution_completed",
    ]
    assert checkpoints[0]["effect"] == "read"
    assert checkpoints[0]["tool_checkpoint_schema_version"] == 1
    assert checkpoints[0]["tool_identity_schema_version"] == 1
    assert checkpoints[0]["arguments_fingerprint"] == checkpoints[1]["arguments_fingerprint"]


def test_read_tool_resumes_from_completed_tool_checkpoint_without_repeating_call():
    agent = CallableToolAgent()
    calls = []

    async def provider(query, task, context):
        calls.append(1)
        return {"read": True}

    checkpoints = []

    async def checkpoint(value):
        checkpoints.append(dict(value))
        return len(checkpoints)

    agent.register_tool(
        "read_record",
        provider,
        effect="read",
        provider="test-provider",
    )
    tool_input = {
        "tool_name": "read_record",
        "description": "read record",
        "arguments": {"record_id": "record-1"},
    }
    context = {"original_query": "read record"}

    first = asyncio.run(
        agent.execute(
            tool_input,
            context,
            {"_agent_task_checkpoint": checkpoint},
        )
    )
    second = asyncio.run(
        agent.execute(
            tool_input,
            context,
            {"_agent_task_resume_checkpoint": checkpoints[-1]},
        )
    )

    assert first.status == AgentStatus.SUCCESS
    assert second.status == AgentStatus.SUCCESS
    assert second.data == first.data
    assert calls == [1]


def test_invalid_run_task_epochs_fail_closed_before_provider_execution():
    provider = FencedProvider()
    agent = make_agent(provider)
    context = {
        "tool_arguments": {"record_id": "record-1"},
        "agent_fencing": {
            "run_id": "run-1",
            "task_id": "task-1",
            "epoch": 0,
            "run_owner_epoch": 2,
        },
    }

    with pytest.raises(RuntimeError, match="Run/Task fencing epochs are invalid"):
        asyncio.run(
            agent._call_tool_with_lock(
                agent.tools["write_record"],
                "write_record",
                "Update record",
                context,
            )
        )

    assert provider.calls == []


def test_completed_write_tool_checkpoint_restores_provider_result_without_replay():
    agent = CallableToolAgent()
    agent.register_tool(
        "write_record",
        FencedProvider(),
        effect="non_idempotent_write",
        provider="test-provider",
        provider_fencing="atomic",
        operation_builder=lambda arguments: {"resource": arguments["record_id"]},
    )
    agent._check_permissions = lambda name, desc, context: None
    agent._reserve_tool_call = lambda context: True
    calls = []

    async def invoke(name, description, context):
        calls.append(context["operation_id"])
        return AgentResult(
            AgentStatus.SUCCESS,
            {"applied": True},
            metadata={"side_effect_state": "committed"},
        )

    agent._invoke_tool = invoke
    checkpoints = []

    async def checkpoint(value):
        checkpoints.append(dict(value))
        return len(checkpoints)

    task_input = {
        "tool_name": "write_record",
        "description": "update record",
        "arguments": {"record_id": "record-1"},
    }
    context = {
        "run_id": "run-1",
        "task_id": "task-1",
        "original_query": "update record",
    }

    first = asyncio.run(
        agent.execute(
            task_input,
            dict(context),
            {"_agent_task_checkpoint": checkpoint},
        )
    )
    restored = asyncio.run(
        agent.execute(
            task_input,
            dict(context),
            {"_agent_task_resume_checkpoint": checkpoints[-1]},
        )
    )

    assert first.status == AgentStatus.SUCCESS
    assert restored.status == AgentStatus.SUCCESS
    assert restored.data == {"applied": True}
    assert calls == [checkpoints[0]["operation_id"]]
    assert checkpoints[0]["phase"] == "tool_execution_started"
    assert checkpoints[0]["tool_checkpoint_schema_version"] == 1
    assert checkpoints[0]["tool_identity_schema_version"] == 1
    assert checkpoints[-1]["phase"] == "tool_execution_completed"
    assert checkpoints[-1]["side_effect_state"] == "committed"
    assert checkpoints[-1]["operation_id"] == checkpoints[0]["operation_id"]


def test_callable_tool_agent_invokes_authoritative_provider_reconciliation_contract():
    from clients.agents.operation_fingerprint import arguments_fingerprint

    class ReconcilingProvider:
        def __init__(self):
            self.calls = []

        async def reconcile_fenced(self, **kwargs):
            self.calls.append(kwargs)
            return {
                "outcome": "not_applied",
                "evidence_ref": "provider-status-1",
            }

    provider = ReconcilingProvider()
    agent = CallableToolAgent()
    agent.register_tool(
        "write_record",
        provider,
        effect="non_idempotent_write",
        provider="test-provider",
        provider_fencing="atomic",
        schema_version="schema-1",
        operation_builder=lambda arguments: {"resource": arguments["record_id"]},
    )
    arguments = {"record_id": "record-1"}
    tool = agent.tools["write_record"]
    checkpoint = {
        "phase": "tool_execution_started",
        "tool_name": "write_record",
        "effect": "non_idempotent_write",
        "provider": "test-provider",
        "tool_schema_version": "schema-1",
        "tool_identity_fingerprint": agent._tool_identity_fingerprint(tool),
        "arguments_fingerprint": arguments_fingerprint(arguments),
        "operation_id": "operation-1",
        "operation": {
            "effect": "non_idempotent_write",
            "arguments_fingerprint": arguments_fingerprint(arguments),
            "tool_schema_version": "schema-1",
        },
    }
    context = {
        "tool_arguments": arguments,
        "agent_fencing": {
            "run_id": "run-1",
            "task_id": "task-1",
            "worker_id": "worker-b",
            "epoch": 7,
            "run_owner_epoch": 3,
        },
    }

    result = asyncio.run(agent.reconcile_tool_operation("write_record", checkpoint, context))

    assert result["outcome"] == "not_applied"
    assert result["evidence_ref"] == "provider-status-1"
    assert provider.calls[0]["operation_id"] == "operation-1"
    assert provider.calls[0]["run_owner_epoch"] == 3
    assert provider.calls[0]["task_epoch"] == 7


def test_committed_write_checkpoint_identity_mismatch_fails_closed_without_replay():
    agent = CallableToolAgent()
    agent.register_tool(
        "write_record",
        FencedProvider(),
        effect="non_idempotent_write",
        provider="test-provider",
        provider_fencing="atomic",
        operation_builder=lambda arguments: {"resource": arguments["record_id"]},
    )
    agent._check_permissions = lambda name, desc, context: None
    reservations = []
    agent._reserve_tool_call = lambda context: reservations.append(context) or True
    calls = []

    async def invoke(name, description, context):
        calls.append(context["operation_id"])
        return AgentResult(
            AgentStatus.SUCCESS,
            {"applied": True},
            metadata={"side_effect_state": "committed"},
        )

    agent._invoke_tool = invoke
    checkpoints = []

    async def checkpoint(value):
        checkpoints.append(dict(value))
        return len(checkpoints)

    task_input = {
        "tool_name": "write_record",
        "description": "update record",
        "arguments": {"record_id": "record-1"},
    }
    context = {
        "run_id": "run-1",
        "task_id": "task-1",
        "original_query": "update record",
    }
    first = asyncio.run(agent.execute(
        task_input,
        dict(context),
        {"_agent_task_checkpoint": checkpoint},
    ))
    stale_checkpoint = dict(checkpoints[-1])
    stale_checkpoint["tool_identity_fingerprint"] = "different-identity"
    resumed = asyncio.run(agent.execute(
        task_input,
        dict(context),
        {"_agent_task_resume_checkpoint": stale_checkpoint},
    ))

    assert first.status == AgentStatus.SUCCESS
    assert resumed.status == AgentStatus.FAILURE
    assert resumed.metadata["side_effect_state"] == "uncertain"
    assert resumed.message == "tool_checkpoint_identity_mismatch"
    assert len(calls) == 1
    assert len(reservations) == 1


def test_interrupted_write_checkpoint_fails_closed_without_tool_replay():
    agent = CallableToolAgent()
    agent.register_tool(
        "write_record",
        FencedProvider(),
        effect="non_idempotent_write",
        provider="test-provider",
        provider_fencing="atomic",
        operation_builder=lambda arguments: {"resource": arguments["record_id"]},
    )
    agent._check_permissions = lambda name, desc, context: None
    reservations = []
    agent._reserve_tool_call = lambda context: reservations.append(context) or True
    calls = []

    async def invoke(name, description, context):
        calls.append(name)
        return AgentResult(AgentStatus.SUCCESS, {"applied": True})

    agent._invoke_tool = invoke
    arguments = {"record_id": "record-1"}
    tool = agent.tools["write_record"]
    checkpoint = {
        "phase": "tool_execution_started",
        "tool_checkpoint_schema_version": 1,
        "tool_identity_schema_version": 1,
        "tool_name": "write_record",
        "effect": "non_idempotent_write",
        "provider": "test-provider",
        "transport": "callable",
        "tool_schema_version": str(tool.get("schema_version") or "1"),
        "tool_identity_fingerprint": agent._tool_identity_fingerprint(tool),
        "arguments_fingerprint": agent._arguments_fingerprint(arguments),
        "operation_id": "operation-1",
        "operation": {"resource": "record-1"},
    }

    result = asyncio.run(agent.execute(
        {
            "tool_name": "write_record",
            "description": "update record",
            "arguments": arguments,
        },
        {
            "run_id": "run-1",
            "task_id": "task-1",
            "operation_id": "operation-1",
        },
        {"_agent_task_resume_checkpoint": checkpoint},
    ))

    assert result.status == AgentStatus.FAILURE
    assert result.metadata["side_effect_state"] == "uncertain"
    assert result.message == "tool_checkpoint_interrupted_write_requires_reconciliation"
    assert calls == []
    assert reservations == []


def test_single_agent_write_requires_resource_lock_and_atomic_provider_fencing():
    agent = CallableToolAgent()
    agent.register_tool(
        "write_record",
        FencedProvider(),
        effect="non_idempotent_write",
        provider="test-provider",
        provider_fencing="atomic",
        operation_builder=lambda arguments: {"resource": arguments["record_id"]},
    )
    agent._check_permissions = lambda name, desc, context: None
    calls = []

    async def invoke(name, description, context):
        calls.append(name)
        return AgentResult(AgentStatus.SUCCESS, {"applied": True})

    agent._invoke_tool = invoke

    result = asyncio.run(agent.execute(
        {
            "tool_name": "write_record",
            "description": "update record",
            "arguments": {"record_id": "record-1"},
        },
        {
            "run_id": "run-1",
            "task_id": "run-1:single-agent:1",
            "task_epoch": 1,
            "run_owner_epoch": 2,
            "single_agent_run": True,
            "single_agent_cross_worker_fencing": True,
        },
        {},
    ))

    assert result.status == AgentStatus.FAILURE
    assert result.message == "single_agent_write_requires_atomic_provider_fencing"
    assert result.metadata["side_effect_state"] == "none"
    assert calls == []


def test_interrupted_single_agent_write_creates_outcome_confirmation_pending():
    agent = CallableToolAgent()
    agent.register_tool(
        "write_record",
        FencedProvider(),
        effect="non_idempotent_write",
        provider="test-provider",
        provider_fencing="atomic",
        operation_builder=lambda arguments: {
            "effect": "non_idempotent_write",
            "resource": arguments["record_id"],
        },
    )
    agent._check_permissions = lambda name, desc, context: None
    agent._reserve_tool_call = lambda context: True
    private = {
        "_agent_task_resume_checkpoint": {
            "phase": "tool_execution_started",
            "tool_checkpoint_schema_version": 1,
            "tool_identity_schema_version": 1,
            "tool_name": "write_record",
            "effect": "non_idempotent_write",
            "provider": "test-provider",
            "transport": "callable",
            "tool_schema_version": "1",
            "tool_identity_fingerprint": agent._tool_identity_fingerprint(agent.tools["write_record"]),
            "arguments_fingerprint": arguments_fingerprint({"record_id": "record-1"}),
            "operation_id": "operation-1",
            "operation": {
                "effect": "non_idempotent_write",
                "resource": "record-1",
            },
            "task_id": "run-1:single-agent:1",
            "task_epoch": 1,
            "run_owner_epoch": 2,
        }
    }

    result = asyncio.run(agent.execute(
        {
            "tool_name": "write_record",
            "description": "update record",
            "arguments": {"record_id": "record-1"},
        },
        {
            "run_id": "run-1",
            "task_id": "run-1:single-agent:1",
            "task_epoch": 1,
            "run_owner_epoch": 2,
            "single_agent_run": True,
            "single_agent_cross_worker_fencing": False,
        },
        private,
    ))

    assert result.status == AgentStatus.NEEDS_HUMAN
    assert result.data["kind"] == "write_outcome_confirmation"
    assert result.data["operation_id"] == "operation-1"
    assert result.data["task_id"] == "run-1:single-agent:1"
    assert result.data["task_epoch"] == 1
    assert result.data["run_owner_epoch"] == 2
