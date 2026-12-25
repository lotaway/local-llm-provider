import asyncio
from datetime import datetime, timezone
from types import SimpleNamespace

from application.conversation.context_snapshot import ContextSnapshot
from application.orchestration.orchestrator import AgentDescriptor, OrchestrationInput, OrchestrationPolicy
from application.orchestration.planning import PlanOutput
from clients.agents.agent_base import AgentResult, AgentStatus
from clients.agents.agent_runtime import AgentRuntime
from clients.agents.runtime_factory import RuntimeFactory
from clients.agents.runtime_state import RuntimeStatus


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
        policy=OrchestrationPolicy(),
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


def test_runtime_factory_and_agent_runtime_execute_orchestration_end_to_end(monkeypatch):
    class PlanningAgent:
        llm_budget = None
        model_router = None

        def __init__(self):
            self.calls = 0

        async def execute(self, input_data, context, private_context, stream_callback=None):
            self.calls += 1
            return AgentResult(AgentStatus.SUCCESS, {
                "completed": False,
                "plan": [
                    {
                        "task_id": "T1",
                        "description": "independent language task",
                        "agent_type": "llm",
                        "dependencies": [],
                        "timeout_seconds": 60,
                        "output_schema": {"type": "string"},
                    },
                    {
                        "task_id": "T2",
                        "description": "independent retrieval task",
                        "agent_type": "rag",
                        "dependencies": [],
                        "timeout_seconds": 60,
                        "output_schema": {"type": "string"},
                    },
                ],
            })

    planning = PlanningAgent()
    task_llm = FakeAgent("llm-answer")
    task_rag = FakeAgent("rag-answer")

    monkeypatch.setattr(RuntimeFactory, "_ensure_rag", staticmethod(lambda llm, instance=None: FakeRAG()))
    monkeypatch.setattr(RuntimeFactory, "_ensure_permission_manager", staticmethod(lambda pm: FakePermissionManager()))
    monkeypatch.setattr(
        RuntimeFactory,
        "_build_runtime_instance",
        staticmethod(lambda llm, max_iters, storage, session_id, rag, session_context_service: AgentRuntime(
            llm,
            max_iterations=max_iters,
            context_storage=storage,
            session_id=session_id,
        )),
    )

    def register_agents(runtime, llm, rag, permission_manager):
        runtime.register_agent("qa", FakeAgent("qa-answer"))
        runtime.register_agent("planning", planning)
        runtime.register_agent("task_llm", task_llm)
        runtime.register_agent("task_rag", task_rag)

    monkeypatch.setattr(RuntimeFactory, "_register_agents", staticmethod(register_agents))
    monkeypatch.setattr(
        RuntimeFactory,
        "_setup_llm_runtime",
        staticmethod(lambda runtime, llm, rag, model_registry=None, model_costs=None, max_cost_usd=None, trace_collector=None: setattr(runtime, "model_router", type("Router", (), {"allowed_model_ids": ()})())),
    )

    def setup_context(runtime, permission_manager):
        runtime.state.context.update({
            "authorized_capabilities": [],
            "capabilities": [],
            "planning_hints": {"capabilities": []},
            "planning_policy": {"max_tasks": 4},
            "orchestration_policy": {
                "max_tasks": 4,
                "max_parallel_tasks": 2,
                "max_replans": 1,
                "max_validation_repairs": 1,
                "total_timeout_seconds": 300,
                            },
            "runtime_environment_version": "1",
        })

    monkeypatch.setattr(RuntimeFactory, "_setup_context", staticmethod(setup_context))

    runtime = RuntimeFactory.create_with_all_agents(FakeLLM(), session_id="sess-e2e")
    runtime.initialize_run(
        "run-e2e",
        "compare two sources",
        start_agent="qa",
        initial_context={"session_id": "sess-e2e"},
    )

    async def execute():
        state = await runtime.execute("compare two sources", start_agent="qa")
        results = await runtime.orchestration_dispatcher.result_snapshot()
        return state, results

    state, results = asyncio.run(execute())

    assert state.status == RuntimeStatus.COMPLETED
    assert state.final_result == "llm-answer\n\nrag-answer"
    assert state.final_meta["orchestrated"] is True
    assert state.final_meta["task_count"] == 2
    assert runtime.orchestrator.phase.value == "complete"
    assert planning.calls == 1
    assert len(task_llm.calls) == 1
    assert len(task_rag.calls) == 1
    assert len(results) == 2


def test_runtime_factory_assembles_main_agent_and_child_agent_plan(monkeypatch):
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


def test_runtime_factory_can_enable_shared_budget_verification_agent(monkeypatch):
    monkeypatch.setenv("AGENT_ORCHESTRATION_VERIFICATION_ENABLED", "true")
    monkeypatch.setenv("AGENT_ORCHESTRATION_MIN_QUALITY", "0.8")
    verification_calls = []

    class Verification:
        async def execute(self, input_data, context, private_context, stream_callback=None):
            verification_calls.append((input_data, dict(context)))
            context.setdefault("verifications", []).append({
                "is_valid": True,
                "needs_retry": False,
                "quality_score": 0.92,
            })
            return AgentResult(AgentStatus.SUCCESS, input_data)

    monkeypatch.setattr(RuntimeFactory, "_ensure_rag", staticmethod(lambda llm, instance=None: FakeRAG()))
    monkeypatch.setattr(RuntimeFactory, "_ensure_permission_manager", staticmethod(lambda pm: FakePermissionManager()))
    monkeypatch.setattr(
        RuntimeFactory,
        "_build_runtime_instance",
        staticmethod(lambda llm, max_iters, storage, session_id, rag, session_context_service: AgentRuntime(llm, max_iterations=max_iters, context_storage=storage, session_id=session_id)),
    )

    def register_agents(runtime, llm, rag, permission_manager):
        runtime.register_agent("qa", FakeAgent("qa"))
        runtime.register_agent("planning", FakeAgent("plan"))
        runtime.register_agent("task_llm", FakeAgent("task"))
        runtime.register_agent("task_rag", FakeAgent("rag"))
        runtime.register_agent("verification", Verification())

    monkeypatch.setattr(RuntimeFactory, "_register_agents", staticmethod(register_agents))
    monkeypatch.setattr(
        RuntimeFactory,
        "_setup_llm_runtime",
        staticmethod(lambda runtime, llm, rag, model_registry=None, model_costs=None, max_cost_usd=None, trace_collector=None: setattr(runtime, "model_router", object())),
    )
    monkeypatch.setattr(
        RuntimeFactory,
        "_setup_context",
        staticmethod(lambda runtime, perm: runtime.state.context.update({
            "orchestration_policy": {
                "max_tasks": 4,
                "max_parallel_tasks": 2,
                "max_parallel_tasks_per_agent": 1,
                "max_replans": 1,
            },
            "planning_policy": {"max_tasks": 4},
            "capabilities": [],
            "authorized_capabilities": [],
        })),
    )

    runtime = RuntimeFactory.create_with_all_agents(FakeLLM(), session_id="sess-verify")
    runtime.initialize_run("run-verify", "answer this", start_agent="qa", initial_context={"session_id": "sess-verify"})
    evaluator = runtime.orchestration_result_aggregator._quality_evaluator
    task = SimpleNamespace(
        task_id="T1",
        agent_name="task_llm",
        input={"description": "answer this"},
        output_schema={"type": "string"},
    )

    score = asyncio.run(evaluator("verified answer", task))

    assert score == 0.92
    assert len(verification_calls) == 1
    assert verification_calls[0][1]["original_query"] == "answer this"
    assert runtime.orchestration_result_aggregator._min_quality == 0.8


def test_runtime_factory_verification_is_disabled_by_default(monkeypatch):
    monkeypatch.delenv("AGENT_ORCHESTRATION_VERIFICATION_ENABLED", raising=False)
    monkeypatch.setattr(RuntimeFactory, "_ensure_rag", staticmethod(lambda llm, instance=None: FakeRAG()))
    monkeypatch.setattr(RuntimeFactory, "_ensure_permission_manager", staticmethod(lambda pm: FakePermissionManager()))
    monkeypatch.setattr(RuntimeFactory, "_setup_context", staticmethod(lambda runtime, perm: runtime.state.context.update({
        "orchestration_policy": {"max_tasks": 4, "max_parallel_tasks": 2},
        "planning_policy": {"max_tasks": 4},
        "capabilities": [],
        "authorized_capabilities": [],
    })))

    runtime = RuntimeFactory.create_with_all_agents(FakeLLM(), session_id="sess-no-verify")
    runtime.initialize_run("run-no-verify", "answer this", start_agent="qa", initial_context={"session_id": "sess-no-verify"})

    assert runtime.orchestration_result_aggregator._quality_evaluator is None


def test_runtime_factory_always_configures_main_agent_orchestration(monkeypatch):
    from clients.agents.agent_runtime import AgentRuntime

    runtime = AgentRuntime(FakeLLM(), max_iterations=10)
    RuntimeFactory._setup_orchestration_policy(runtime)

    assert "enable_multi_agent_orchestration" not in runtime.state.context
    assert "enabled" not in runtime.state.context["orchestration_policy"]
    assert runtime.state.context["orchestration_policy"]["max_tasks"] == 12
    assert runtime.state.context["orchestration_policy"]["max_parallel_tasks"] == 4
    assert runtime.state.context["orchestration_policy"]["max_parallel_tasks_per_agent"] == 2
    assert runtime.state.context["orchestration_policy"]["max_validation_repairs"] == 1


def test_runtime_factory_main_agent_policy_reads_bounded_environment(monkeypatch):
    from clients.agents.agent_runtime import AgentRuntime

    monkeypatch.setenv("AGENT_ORCHESTRATION_MAX_TASKS", "5")
    monkeypatch.setenv("AGENT_ORCHESTRATION_MAX_PARALLEL_TASKS", "9")
    monkeypatch.setenv("AGENT_ORCHESTRATION_MAX_PARALLEL_PER_AGENT", "3")
    monkeypatch.setenv("AGENT_ORCHESTRATION_ALLOWED_AGENTS", "task_llm, task_rag")
    monkeypatch.setenv("AGENT_ORCHESTRATION_MAX_REPLANS", "20")
    monkeypatch.setenv("AGENT_ORCHESTRATION_MAX_VALIDATION_REPAIRS", "20")
    monkeypatch.setenv("AGENT_ORCHESTRATION_TOTAL_TIMEOUT_SECONDS", "5000")
    runtime = AgentRuntime(FakeLLM(), max_iterations=10)
    RuntimeFactory._setup_orchestration_policy(runtime)

    policy = runtime.state.context["orchestration_policy"]
    assert "enabled" not in policy
    assert policy["max_tasks"] == 5
    assert policy["max_parallel_tasks"] == 5
    assert policy["max_parallel_tasks_per_agent"] == 3
    assert policy["allowed_agent_names"] == ("task_llm", "task_rag")
    assert policy["max_replans"] == 10
    assert policy["max_validation_repairs"] == 10
    assert policy["total_timeout_seconds"] == 300.0



def test_mcp_capability_execution_metadata_is_exposed_to_planner():
    capability = RuntimeFactory._mcp_to_cap(
        "build_project",
        {
            "description": "Build the current project",
            "input_schema": {"type": "object"},
            "execution_mode": "long_running",
            "requires_wait": True,
            "estimated_duration_seconds": 120,
        },
        None,
    )

    assert capability["execution_mode"] == "long_running"
    assert capability["requires_wait"] is True
    assert capability["estimated_duration_seconds"] == 120



def test_skill_capability_execution_metadata_is_exposed_to_planner():
    from skills.skill_registry import SkillManifest, SkillTool

    tool = SkillTool(
        name="build",
        description="Build the project",
        execution_mode="long_running",
        requires_wait=True,
        estimated_duration_seconds=90,
    )
    skill = SkillManifest(name="Build", description="Build operations", tools=[tool])

    capability = RuntimeFactory._skill_to_cap(skill, tool, authorized_capabilities=["*"])

    assert capability["execution_mode"] == "long_running"
    assert capability["requires_wait"] is True
    assert capability["estimated_duration_seconds"] == 90
