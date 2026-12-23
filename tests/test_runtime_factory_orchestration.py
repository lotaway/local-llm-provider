import asyncio
from datetime import datetime, timezone

from application.conversation.context_snapshot import ContextSnapshot
from application.orchestration.orchestrator import AgentDescriptor, OrchestrationInput, OrchestrationPolicy
from application.orchestration.planning import PlanOutput
from clients.agents.agent_base import AgentResult, AgentStatus
from clients.agents.runtime_factory import RuntimeFactory


class FakeLLM:
    model_id = "fake-llm"


class FakeRAG:
    def __init__(self):
        self.model_router = None
        self.llm_budget = None

    def close(self):
        return None


class FakePermissionManager:
    def __init__(self):
        self.permissions = []

    def register_permission(self, permission):
        self.permissions.append(permission)

    def check_permission(self, name):
        return {"allowed": True, "needs_human": False}


class FakeAgent:
    def __init__(self, answer="answer"):
        self.answer = answer
        self.calls = []

    async def execute(self, input_data, context, private_context, stream_callback=None):
        self.calls.append(dict(input_data))
        return AgentResult(AgentStatus.SUCCESS, self.answer, metadata={"quality_score": 1.0})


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


def _input(run_id="run-1", session_id="sess-1"):
    return OrchestrationInput(
        run_id=run_id,
        session_id=session_id,
        original_query="compare two sources",
        context_snapshot=_snapshot(run_id, session_id),
        available_agents=(
            AgentDescriptor(name="task_llm", description="answer"),
            AgentDescriptor(name="task_rag", description="research"),
        ),
        policy=OrchestrationPolicy(require_parallel_benefit=True),
        metadata={"planning_policy": {"max_tasks": 4}, "capabilities": []},
    )


def test_task_authorization_rechecks_current_permission_and_run_allowlist():
    from clients.agents.runtime_factory import RuntimeFactory

    class PermissionManager:
        def __init__(self, result):
            self.result = result

        def check_permission(self, permission):
            return self.result

    task = type("Task", (), {
        "input": {
            "permission": "file.read",
            "capability_id": "mcp.read_file",
            "tool_name": "read_file",
        }
    })()
    context = {
        "authorized_capabilities": ["file.read"],
        "capabilities": [{
            "id": "mcp.read_file",
            "kind": "mcp",
            "name": "read_file",
            "permission": "file.read",
        }],
    }

    assert RuntimeFactory._task_authorized(task, context, PermissionManager({"allowed": True}))
    assert not RuntimeFactory._task_authorized(task, context, PermissionManager({"allowed": False}))
    assert RuntimeFactory._task_authorized(task, context, PermissionManager({"allowed": False, "needs_human": True}))
    assert not RuntimeFactory._task_authorized(task, {**context, "authorized_capabilities": []}, PermissionManager({"allowed": True}))


def test_runtime_factory_assembles_orchestration_and_can_execute_multi_agent_plan(monkeypatch):
    monkeypatch.setattr(RuntimeFactory, "_ensure_rag", staticmethod(lambda llm, instance=None: FakeRAG()))
    monkeypatch.setattr(RuntimeFactory, "_ensure_permission_manager", staticmethod(lambda pm: FakePermissionManager()))
    monkeypatch.setattr(RuntimeFactory, "_load_mcp", staticmethod(lambda mcp, runtime: runtime.state.context.setdefault("available_mcp_tools", [])))
    monkeypatch.setattr(RuntimeFactory, "_setup_context", staticmethod(lambda runtime, perm: runtime.state.context.update({
        "available_skills": [],
        "capabilities": [],
        "planning_hints": {"capabilities": []},
        "planning_policy": {"max_tasks": 12},
        "runtime_environment_version": "1",
    })))

    runtime = RuntimeFactory.create_with_all_agents(FakeLLM())

    assert runtime.orchestrator is None  # bound on initialize_run
    assert runtime.orchestration_dispatcher is None
    assert runtime.orchestration_result_aggregator is None
    assert callable(getattr(runtime, "_orchestration_binder", None))

    runtime.agents["task_llm"] = FakeAgent("llm-answer")
    runtime.agents["task_rag"] = FakeAgent("rag-answer")
    runtime.initialize_run("run-1", "compare two sources", start_agent="qa", initial_context={"session_id": "sess-1"})

    assert runtime.orchestrator is not None
    assert runtime.orchestration_dispatcher is not None
    assert runtime.orchestration_result_aggregator is not None
    assert runtime.orchestrator.dispatcher is runtime.orchestration_dispatcher
    assert runtime.orchestration_planning_agent.llm_budget is runtime.llm_budget
    assert runtime.orchestration_planning_agent.model_router is runtime.model_router

    runtime.orchestrator._planner = lambda request: PlanOutput({
        "completed": False,
        "plan": [
            {"task_id": "T1", "description": "llm", "agent_type": "llm", "dependencies": [], "timeout_seconds": 60, "output_schema": {"type": "string"}},
            {"task_id": "T2", "description": "rag", "agent_type": "rag", "dependencies": [], "timeout_seconds": 60, "output_schema": {"type": "string"}},
        ],
    })

    data = _input()
    dag = asyncio.run(runtime.orchestrator.plan(data))
    validated = asyncio.run(runtime.orchestrator.validate(data, dag))
    execution = asyncio.run(runtime.orchestrator.dispatch(data, validated))
    report = asyncio.run(runtime.orchestration_result_aggregator.aggregate(execution.dag))

    assert execution.completed is True
    assert set(report.outputs) == {"T1", "T2"}
    assert report.outputs["T1"] == "llm-answer"
    assert report.outputs["T2"] == "rag-answer"
    assert runtime.agents["task_llm"].calls
    assert runtime.agents["task_rag"].calls


def test_runtime_factory_orchestration_policy_is_disabled_by_default(monkeypatch):
    from clients.agents.agent_runtime import AgentRuntime

    monkeypatch.delenv("AGENT_MULTI_AGENT_ORCHESTRATION_ENABLED", raising=False)
    runtime = AgentRuntime(FakeLLM())
    RuntimeFactory._setup_orchestration_policy(runtime)

    assert runtime.state.context["enable_multi_agent_orchestration"] is False
    assert runtime.state.context["orchestration_policy"]["enabled"] is False
    assert runtime.state.context["orchestration_policy"]["max_tasks"] == 12
    assert runtime.state.context["orchestration_policy"]["max_parallel_tasks"] == 4
    assert runtime.state.context["orchestration_policy"]["max_parallel_tasks_per_agent"] == 2
    assert runtime.state.context["orchestration_policy"]["max_validation_repairs"] == 1


def test_runtime_factory_orchestration_policy_reads_bounded_environment(monkeypatch):
    from clients.agents.agent_runtime import AgentRuntime

    monkeypatch.setenv("AGENT_MULTI_AGENT_ORCHESTRATION_ENABLED", "true")
    monkeypatch.setenv("AGENT_ORCHESTRATION_MAX_TASKS", "5")
    monkeypatch.setenv("AGENT_ORCHESTRATION_MAX_PARALLEL_TASKS", "9")
    monkeypatch.setenv("AGENT_ORCHESTRATION_MAX_PARALLEL_PER_AGENT", "3")
    monkeypatch.setenv("AGENT_ORCHESTRATION_ALLOWED_AGENTS", "task_llm, task_rag")
    monkeypatch.setenv("AGENT_ORCHESTRATION_MAX_REPLANS", "20")
    monkeypatch.setenv("AGENT_ORCHESTRATION_MAX_VALIDATION_REPAIRS", "20")
    monkeypatch.setenv("AGENT_ORCHESTRATION_TOTAL_TIMEOUT_SECONDS", "5000")
    runtime = AgentRuntime(FakeLLM())
    RuntimeFactory._setup_orchestration_policy(runtime)

    policy = runtime.state.context["orchestration_policy"]
    assert policy["enabled"] is True
    assert policy["max_tasks"] == 5
    assert policy["max_parallel_tasks"] == 5
    assert policy["max_parallel_tasks_per_agent"] == 3
    assert policy["allowed_agent_names"] == ("task_llm", "task_rag")
    assert policy["max_replans"] == 10
    assert policy["max_validation_repairs"] == 10
    assert policy["total_timeout_seconds"] == 300.0
