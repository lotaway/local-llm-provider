import asyncio

from application.orchestration.orchestrator import MultiAgentOrchestrator, OrchestrationPolicy
from application.orchestration.planning import PlanOutput
from application.orchestration.task_dispatcher import AgentTaskDispatcher
from application.runtime.task_result_aggregator import TaskResultAggregator
from application.runtime.llm_budget import LLMCallBudget
from application.runtime.tool_call_budget import ToolCallBudget
from clients.agents.agent_base import AgentResult, AgentStatus
from clients.agents.agent_runtime import AgentRuntime
from clients.agents.runtime_state import RuntimeStatus
from domain.runtime.task_dag import AgentTaskStatus


class FakeAgent:
    name = "task_llm"

    def __init__(self, name, answer="answer"):
        self.name = name
        self.answer = answer

    async def execute(self, input_data, context, private_context, stream_callback=None):
        return AgentResult(AgentStatus.SUCCESS, self.answer, metadata={"quality_score": 1.0})


def test_runtime_uses_orchestrator_when_explicitly_enabled():
    runtime = AgentRuntime(None, max_iterations=3)
    runtime.register_agent("qa", FakeAgent("qa", "qa"))
    runtime.register_agent("task_llm", FakeAgent("task_llm", "llm-answer"))
    runtime.register_agent("task_rag", FakeAgent("task_rag", "rag-answer"))
    runtime.initialize({
        "enable_multi_agent_orchestration": True,
        "orchestration_policy": {"enabled": True, "require_parallel_benefit": True},
        "session_id": "sess-1",
    })
    runtime.initialize_run("run-1", "compare two sources", start_agent="qa", initial_context={"session_id": "sess-1"})
    dispatcher = AgentTaskDispatcher("run-1", {"task_llm": runtime.agents["task_llm"], "task_rag": runtime.agents["task_rag"]}, session_id="sess-1", runtime_context=dict(runtime.state.context))
    runtime.orchestrator = MultiAgentOrchestrator(
        OrchestrationPolicy(),
        planner=lambda req: PlanOutput({"completed": False, "plan": [
            {"task_id": "T1", "description": "llm", "agent_type": "llm", "dependencies": [], "timeout_seconds": 60, "output_schema": {"type": "string"}},
            {"task_id": "T2", "description": "rag", "agent_type": "rag", "dependencies": [], "timeout_seconds": 60, "output_schema": {"type": "string"}},
        ]}),
        dispatcher=dispatcher,
        session_id="sess-1",
    )
    runtime.orchestration_dispatcher = dispatcher
    runtime.orchestration_result_aggregator = TaskResultAggregator(dispatcher.result_loader())

    state = asyncio.run(runtime.execute("compare two sources", start_agent="qa"))

    assert state.status == RuntimeStatus.COMPLETED
    assert "llm-answer" in state.final_result
    assert "rag-answer" in state.final_result
    assert state.final_meta["orchestrated"] is True
    assert any(d["mode"] == "multi_agent_completed" for d in state.context["orchestration_decisions"])


def test_runtime_builds_policy_with_per_agent_concurrency_limit():
    runtime = AgentRuntime(None, max_iterations=3)
    runtime.register_agent("qa", FakeAgent("qa", "qa"))
    runtime.register_agent("task_llm", FakeAgent("task_llm", "llm"))
    runtime.register_agent("task_rag", FakeAgent("task_rag", "rag"))
    runtime.initialize({
        "enable_multi_agent_orchestration": True,
        "orchestration_policy": {
            "enabled": True,
            "max_parallel_tasks": 4,
            "max_parallel_tasks_per_agent": 1,
        },
        "session_id": "sess-1",
    })
    runtime.initialize_run("run-policy", "goal", start_agent="qa", initial_context={"session_id": "sess-1"})

    policy = runtime._build_orchestration_input("goal").policy

    assert policy.max_parallel_tasks == 4
    assert policy.max_parallel_tasks_per_agent == 1


def test_runtime_resets_shared_tool_budget_for_each_run():
    from application.runtime.tool_call_budget import ToolCallBudget

    runtime = AgentRuntime(None, max_iterations=3)
    runtime.register_agent("qa", FakeAgent("qa", "qa"))
    runtime.tool_call_budget = ToolCallBudget(3)
    runtime.tool_call_budget.reserve(2)
    runtime.initialize()
    runtime.initialize_run("run-budget-1", "first", start_agent="qa")
    assert runtime.tool_call_budget.remaining == 3

    runtime.tool_call_budget.reserve(3)
    runtime.initialize_run("run-budget-2", "second", start_agent="qa")
    assert runtime.tool_call_budget.remaining == 3


def test_run_request_policy_clamps_limits_and_intersects_agent_allowlist():
    runtime = AgentRuntime(None, max_iterations=3)
    runtime.register_agent("qa", FakeAgent("qa", "qa"))
    runtime.register_agent("task_llm", FakeAgent("task_llm", "llm"))
    runtime.register_agent("task_rag", FakeAgent("task_rag", "rag"))
    runtime.initialize({
        "enable_multi_agent_orchestration": True,
        "orchestration_policy": {
            "enabled": True,
            "max_tasks": 8,
            "max_parallel_tasks": 3,
            "max_parallel_tasks_per_agent": 2,
            "allowed_agent_names": ["task_llm", "task_rag"],
        },
        "orchestration_request_policy": {
            "mode": "auto",
            "allowed_agents": ["task_rag"],
            "max_tasks": 4,
            "max_parallel_tasks": 8,
            "max_parallel_tasks_per_agent": 1,
        },
        "session_id": "sess-policy",
    })
    runtime.initialize_run("run-request-policy", "goal", start_agent="qa", initial_context={"session_id": "sess-policy"})

    orchestration_input = runtime._build_orchestration_input("goal")
    descriptors = {item.name: item for item in orchestration_input.available_agents}

    assert orchestration_input.policy.max_tasks == 4
    assert orchestration_input.policy.max_parallel_tasks == 3
    assert orchestration_input.policy.max_parallel_tasks_per_agent == 1
    assert descriptors["task_llm"].allowed is False
    assert descriptors["task_rag"].allowed is True


def test_run_request_policy_cannot_enable_server_disabled_orchestration():
    runtime = AgentRuntime(None, max_iterations=3)
    runtime.register_agent("qa", FakeAgent("qa", "qa"))
    runtime.register_agent("task_llm", FakeAgent("task_llm", "llm"))
    runtime.register_agent("task_rag", FakeAgent("task_rag", "rag"))
    runtime.initialize({
        "enable_multi_agent_orchestration": False,
        "orchestration_policy": {"enabled": False},
        "orchestration_request_policy": {"mode": "auto", "max_tasks": 12},
        "session_id": "sess-disabled",
    })
    runtime.initialize_run("run-disabled", "goal", start_agent="qa", initial_context={"session_id": "sess-disabled"})

    assert runtime._build_orchestration_input("goal").policy.enabled is False
    assert runtime._orchestration_enabled() is False


def test_run_request_policy_can_select_single_agent_without_overriding_server_default():
    runtime = AgentRuntime(None, max_iterations=3)
    runtime.register_agent("qa", FakeAgent("qa", "qa"))
    runtime.register_agent("task_llm", FakeAgent("task_llm", "llm"))
    runtime.register_agent("task_rag", FakeAgent("task_rag", "rag"))
    runtime.initialize({
        "enable_multi_agent_orchestration": True,
        "orchestration_policy": {"enabled": True},
        "orchestration_request_policy": {"mode": "single_agent"},
        "session_id": "sess-single",
    })
    runtime.initialize_run("run-single", "goal", start_agent="qa", initial_context={"session_id": "sess-single"})

    assert runtime._build_orchestration_input("goal").policy.enabled is False
    assert runtime._orchestration_enabled() is False


def test_runtime_filters_delegation_by_server_allowlist_and_agent_availability():
    runtime = AgentRuntime(None, max_iterations=3)
    runtime.register_agent("qa", FakeAgent("qa", "qa"))
    llm = FakeAgent("task_llm", "llm")
    rag = FakeAgent("task_rag", "rag")
    unavailable = FakeAgent("task_mcp", "mcp")
    unavailable.available = False
    runtime.register_agent("task_llm", llm)
    runtime.register_agent("task_rag", rag)
    runtime.register_agent("task_mcp", unavailable)
    runtime.initialize({
        "enable_multi_agent_orchestration": True,
        "orchestration_policy": {
            "enabled": True,
            "allowed_agent_names": ["task_llm"],
        },
        "session_id": "sess-1",
    })
    runtime.initialize_run("run-allowlist", "goal", start_agent="qa", initial_context={"session_id": "sess-1"})

    descriptors = {item.name: item for item in runtime._build_orchestration_input("goal").available_agents}

    assert descriptors["task_llm"].allowed is True
    assert descriptors["task_rag"].allowed is False
    assert descriptors["task_mcp"].allowed is False


def test_runtime_restores_orchestration_pending_snapshot():
    from dataclasses import replace

    from application.orchestration.orchestrator import OrchestrationPolicy
    from application.runtime.llm_budget import LLMCallBudget
    from application.runtime.tool_call_budget import ToolCallBudget
    from application.orchestration.planning import PlanOutput, serialize_dag
    from application.orchestration.task_dispatcher import AgentTaskDispatcher
    from domain.runtime.task_dag import AgentTaskDAG, AgentTaskStatus

    plan = PlanOutput({"completed": False, "plan": [
        {"task_id": "T1", "description": "llm", "agent_type": "llm", "dependencies": [], "timeout_seconds": 60, "output_schema": {"type": "string"}},
        {"task_id": "T2", "description": "rag", "agent_type": "rag", "dependencies": [], "timeout_seconds": 60, "output_schema": {"type": "string"}},
    ]})

    class TokenCounter:
        def count_messages(self, messages, model_id=None):
            return 5

        def count_text(self, value, model_id=None):
            return 4

    def create_runtime():
        runtime = AgentRuntime(None, max_iterations=3)
        runtime.llm_budget = LLMCallBudget(
            TokenCounter(),
            max_requests=10,
            max_total_tokens=1000,
            max_concurrency=2,
            max_output_tokens=10,
            timeout_seconds=2,
        )
        runtime.tool_call_budget = ToolCallBudget(10)
        runtime.register_agent("qa", FakeAgent("qa", "qa"))
        runtime.register_agent("task_llm", FakeAgent("task_llm", "llm"))
        runtime.register_agent("task_rag", FakeAgent("task_rag", "rag"))
        runtime.initialize({
            "enable_multi_agent_orchestration": True,
            "orchestration_policy": {"enabled": True, "require_parallel_benefit": False},
            "session_id": "sess-restore",
        })
        runtime.initialize_run("run-restore", "goal", start_agent="qa", initial_context={"session_id": "sess-restore"})
        dispatcher = AgentTaskDispatcher(
            "run-restore",
            {"task_llm": runtime.agents["task_llm"], "task_rag": runtime.agents["task_rag"]},
            session_id="sess-restore",
            runtime_context=dict(runtime.state.context),
        )
        runtime.orchestration_dispatcher = dispatcher
        runtime.orchestrator = MultiAgentOrchestrator(
            OrchestrationPolicy(require_parallel_benefit=False),
            planner=lambda request: plan,
            dispatcher=dispatcher,
            pending_registry=runtime.task_pending_registry,
            session_id="sess-restore",
        )
        return runtime, dispatcher

    async def run():
        import json
        import time

        source, source_dispatcher = create_runtime()

        async def invoke():
            return "reply"

        await source.llm_budget.execute([{"role": "user", "content": "prompt"}], invoke, "model")
        assert source.tool_call_budget.reserve(3)
        input_data = source._build_orchestration_input("goal")
        dag = await source.orchestrator.plan(input_data)
        waiting = replace(
            dag.task_map["T1"],
            status=AgentTaskStatus.WAITING_HUMAN,
            pending_id="pending-restore",
            execution_subject="client-restore",
        )
        expired_waiting = replace(
            dag.task_map["T2"],
            status=AgentTaskStatus.WAITING_HUMAN,
            pending_id="pending-expired",
            execution_subject="client-expired",
        )
        dag = AgentTaskDAG(dag.run_id, (waiting, expired_waiting))
        await source.task_pending_registry.register(
            "run-restore",
            "T1",
            "task_llm",
            "pending-restore",
            "client-restore",
            "operation_approval",
            {"tool": "read", "effect": "read"},
        )
        await source.task_pending_registry.register(
            "run-restore",
            "T2",
            "task_rag",
            "pending-expired",
            "client-expired",
            "operation_approval",
            {"tool": "read", "effect": "read"},
            time.time() + 0.01,
        )
        await asyncio.sleep(0.02)
        source.state.context["orchestration_resume_snapshot"] = {
            "schema_version": 2,
            "dag": serialize_dag(dag, 2),
            "plan_version": 2,
            "replan_count": 1,
            "validation_repair_count": 1,
            "task_pending_records": await source.task_pending_registry.snapshot_run("run-restore"),
            "task_result_records": await source_dispatcher.result_snapshot(),
            "budgets": source._orchestration_budget_snapshot(),
            "remaining_timeout_seconds": 42,
        }
        source.state.context["orchestration_resume_snapshot"] = json.loads(
            json.dumps(source.state.context["orchestration_resume_snapshot"])
        )
        source.state.context["pending_human_tool"] = {
            "pending_id": "pending-restore",
            "orchestration_task_id": "T1",
            "execution_subject": "client-restore",
            "agent_name": "task_llm",
            "kind": "orchestration_task_waiting",
        }

        recovered, _ = create_runtime()
        recovered.state.context.update(source.state.context)
        resume = await recovered._restore_orchestration_resume()

        assert resume["dag"].task_map["T1"].status == AgentTaskStatus.WAITING_HUMAN
        assert resume["dag"].task_map["T2"].status == AgentTaskStatus.FAILED
        assert resume["dag"].task_map["T2"].error == "pending_expired"
        assert resume["waiting_pending_id"] == "pending-restore"
        assert (await recovered.task_pending_registry.get("pending-restore")).task_id == "T1"
        assert (await recovered.task_pending_registry.get("pending-expired")).status == "expired"
        assert recovered.orchestrator._run_deadlines["run-restore"] > asyncio.get_running_loop().time()
        assert recovered.llm_budget.snapshot()["requests"] == 1
        assert recovered.llm_budget.snapshot()["used_tokens"] == 9
        assert recovered.tool_call_budget.used == 3
        assert len(recovered.orchestrator.plan_records) == 2
        assert len(recovered.orchestrator.replan_records) == 1
        assert recovered.state.context["orchestration_validation_repair_count"] == 1

    asyncio.run(run())


def test_live_runtime_reconciles_expired_pending_records_before_resume():
    import time

    from application.runtime.task_pending import TaskPendingRegistry

    async def run():
        runtime = AgentRuntime(None, max_iterations=2)
        runtime.task_pending_registry = TaskPendingRegistry()
        await runtime.task_pending_registry.register(
            "run-live",
            "task-expired",
            "task_llm",
            "pending-expired",
            "run-live",
            "operation_approval",
            {},
            time.time() + 0.01,
        )
        await asyncio.sleep(0.02)
        reconciled = []

        class Orchestrator:
            async def reconcile_pending_records(self, input_data, dag, records):
                reconciled.extend(records)
                return dag

        runtime.orchestrator = Orchestrator()
        dag = object()
        runtime._orchestration_resume = {"input_data": object(), "dag": dag}
        runtime.state.context["run_id"] = "run-live"

        resume = await runtime._restore_orchestration_resume()

        assert resume["dag"] is dag
        assert len(reconciled) == 1
        assert reconciled[0]["status"] == "expired"
        assert runtime.state.context["task_pending_records"][0]["status"] == "expired"

    asyncio.run(run())


def test_runtime_resolves_completed_secondary_pending_from_recovery_snapshot():
    from types import SimpleNamespace

    from application.runtime.task_pending import TaskPendingRegistry

    async def run():
        runtime = AgentRuntime(None, max_iterations=2)
        registry = TaskPendingRegistry()
        await registry.register(
            "run-completed",
            "T2",
            "task_rag",
            "pending-secondary",
            "client-secondary",
            "operation_approval",
            {"tool": "read"},
        )
        await registry.claim_decision(
            "run-completed",
            "T2",
            "task_rag",
            "pending-secondary",
            "client-secondary",
            "approve",
            "decision-secondary",
        )
        await registry.complete(
            "pending-secondary",
            "decision-secondary",
            task_outcome={
                "status": "succeeded",
                "result_ref": "result://secondary",
            },
        )
        task = SimpleNamespace(
            task_id="T2",
            agent_name="task_rag",
            pending_id="pending-secondary",
        )
        dag = SimpleNamespace(task_map={"T2": task})

        class Orchestrator:
            _pending_registry = registry

            async def reconcile_pending_records(self, input_data, current_dag, records):
                return current_dag

        runtime.task_pending_registry = registry
        runtime.orchestrator = Orchestrator()
        runtime._orchestration_resume = {
            "input_data": object(),
            "dag": dag,
        }
        runtime.state.context["run_id"] = "run-completed"

        payload = await runtime._orchestration_pending_payload("pending-secondary")

        assert payload["pending_id"] == "pending-secondary"
        assert payload["orchestration_task_id"] == "T2"
        assert payload["agent_name"] == "task_rag"
        assert payload["decision_id"] == "decision-secondary"

    asyncio.run(run())


def test_runtime_replans_failed_required_task_and_preserves_completed_output():
    class ProviderFailureAgent:
        def __init__(self, budget):
            self.calls = 0
            self.budget = budget

        async def execute(self, input_data, context, private_context, stream_callback=None):
            self.calls += 1
            assert self.budget.reserve()
            return AgentResult(
                AgentStatus.FAILURE,
                None,
                "provider timed out",
                metadata={"error_code": "provider_timeout"},
            )

    planner_calls = []
    llm_budget = LLMCallBudget(
        type("TokenCounter", (), {
            "count_messages": lambda self, messages, model_id=None: 5,
            "count_text": lambda self, value, model_id=None: 4,
        })(),
        max_requests=2,
        max_total_tokens=100,
        max_concurrency=2,
        max_output_tokens=10,
        timeout_seconds=2,
        allowed_model_ids=["test-model"],
    )

    async def planner(request):
        async def invoke():
            return "plan"

        await llm_budget.execute([{"role": "user", "content": request.original_query}], invoke, "test-model")
        planner_calls.append(request)
        if len(planner_calls) == 1:
            return PlanOutput({"completed": False, "plan": [
                {
                    "task_id": "T1",
                    "description": "completed work",
                    "agent_type": "llm",
                    "dependencies": [],
                    "retry_policy": {"max_attempts": 1, "backoff_seconds": 0, "max_backoff_seconds": 0},
                    "timeout_seconds": 300,
                    "output_schema": {"type": "string"},
                },
                {
                    "task_id": "T2",
                    "description": "provider failure",
                    "agent_type": "rag",
                    "dependencies": [],
                    "retry_policy": {"max_attempts": 1, "backoff_seconds": 0, "max_backoff_seconds": 0},
                    "timeout_seconds": 200,
                    "output_schema": {"type": "string"},
                },
            ]})
        return PlanOutput({"completed": False, "plan": [
            {
                "task_id": "T3",
                "description": "replacement work",
                "agent_type": "llm",
                "dependencies": [],
                "timeout_seconds": 60,
                "output_schema": {"type": "string"},
            },
        ]})

    runtime = AgentRuntime(None, max_iterations=3)
    runtime.register_agent("qa", FakeAgent("qa", "qa"))
    tool_budget = ToolCallBudget(3)

    class BudgetedAgent(FakeAgent):
        async def execute(self, input_data, context, private_context, stream_callback=None):
            self.calls += 1
            assert tool_budget.reserve()
            return await super().execute(input_data, context, private_context, stream_callback)

    llm = BudgetedAgent("task_llm", "llm-output")
    llm.calls = 0
    rag = ProviderFailureAgent(tool_budget)
    runtime.llm_budget = llm_budget
    runtime.tool_call_budget = tool_budget
    runtime.register_agent("task_llm", llm)
    runtime.register_agent("task_rag", rag)
    runtime.initialize({
        "enable_multi_agent_orchestration": True,
        "orchestration_policy": {
            "enabled": True,
            "max_tasks": 4,
            "max_parallel_tasks": 2,
            "max_replans": 1,
            "total_timeout_seconds": 600,
            "require_parallel_benefit": False,
        },
        "session_id": "sess-replan",
    })
    runtime.initialize_run("run-replan", "goal", start_agent="qa", initial_context={"session_id": "sess-replan"})
    dispatcher = AgentTaskDispatcher(
        "run-replan",
        {"task_llm": llm, "task_rag": rag},
        session_id="sess-replan",
        runtime_context=dict(runtime.state.context),
    )
    runtime.orchestrator = MultiAgentOrchestrator(
        OrchestrationPolicy(
            max_tasks=4,
            max_parallel_tasks=2,
            max_replans=1,
            total_timeout_seconds=600,
            require_parallel_benefit=False,
        ),
        planner=planner,
        dispatcher=dispatcher,
        pending_registry=runtime.task_pending_registry,
        session_id="sess-replan",
    )
    runtime.orchestration_dispatcher = dispatcher
    runtime.orchestration_result_aggregator = TaskResultAggregator(dispatcher.result_loader())

    state = asyncio.run(runtime.execute("goal", start_agent="qa"))

    assert state.status == RuntimeStatus.COMPLETED
    assert "llm-output" in state.final_result
    assert len(planner_calls) == 2
    assert planner_calls[1].runtime_context["replan_context"]["completed_results"][0]["task_id"] == "T1"
    assert planner_calls[1].runtime_context["replan_context"]["unfinished_tasks"][0]["task_id"] == "T2"
    assert llm.calls == 2
    assert rag.calls == 1
    assert tool_budget.used == 3
    assert llm_budget.snapshot()["requests"] == 2
    assert llm_budget.snapshot()["used_tokens"] == 18
    assert any(item["mode"] == "multi_agent_replanning" for item in state.context["orchestration_decisions"])


def test_runtime_replan_can_pause_for_pending_and_resume_with_original_budgets():
    from application.orchestration.orchestrator import OrchestrationPolicy
    from application.orchestration.planning import PlanOutput
    from application.orchestration.task_dispatcher import AgentTaskDispatcher
    from application.runtime.llm_budget import LLMCallBudget
    from application.runtime.tool_call_budget import ToolCallBudget

    planner_calls = []
    tool_budget = ToolCallBudget(4)
    llm_budget = LLMCallBudget(
        type("TokenCounter", (), {
            "count_messages": lambda self, messages, model_id=None: 5,
            "count_text": lambda self, value, model_id=None: 4,
        })(),
        max_requests=2,
        max_total_tokens=100,
        max_concurrency=2,
        max_output_tokens=10,
        timeout_seconds=2,
        allowed_model_ids=["test-model"],
    )

    async def planner(request):
        async def invoke():
            return "plan"

        await llm_budget.execute(
            [{"role": "user", "content": request.original_query}],
            invoke,
            "test-model",
        )
        planner_calls.append(request)
        if len(planner_calls) == 1:
            return PlanOutput({"completed": False, "plan": [
                {
                    "task_id": "T1",
                    "description": "completed branch",
                    "agent_type": "llm",
                    "dependencies": [],
                    "retry_policy": {"max_attempts": 1, "backoff_seconds": 0, "max_backoff_seconds": 0},
                    "timeout_seconds": 60,
                    "output_schema": {"type": "string"},
                },
                {
                    "task_id": "T2",
                    "description": "provider failure branch",
                    "agent_type": "rag",
                    "dependencies": [],
                    "retry_policy": {"max_attempts": 1, "backoff_seconds": 0, "max_backoff_seconds": 0},
                    "timeout_seconds": 60,
                    "output_schema": {"type": "string"},
                },
            ]})
        return PlanOutput({"completed": False, "plan": [
            {
                "task_id": "T3",
                "description": "replacement branch requiring approval",
                "agent_type": "llm",
                "dependencies": [],
                "timeout_seconds": 60,
                "output_schema": {"type": "string"},
            },
        ]})

    class ReplanWaitAgent:
        name = "task_llm"

        def __init__(self):
            self.calls = []

        async def execute(self, input_data, context, private_context, stream_callback=None):
            task_id = context["task_execution_request"]["task_id"]
            self.calls.append((task_id, bool(context.get("human_decision"))))
            assert tool_budget.reserve()
            if task_id == "T3" and not context.get("human_decision"):
                return AgentResult(
                    AgentStatus.NEEDS_HUMAN,
                    {
                        "kind": "tool_approval",
                        "tool": "task_llm.approve",
                        "task": "approve replacement task",
                        "arguments": {},
                        "effect": "read",
                    },
                )
            return AgentResult(AgentStatus.SUCCESS, f"{task_id}-output")

    class ProviderFailureAgent:
        name = "task_rag"

        async def execute(self, input_data, context, private_context, stream_callback=None):
            assert tool_budget.reserve()
            return AgentResult(
                AgentStatus.FAILURE,
                None,
                "provider timed out",
                metadata={"error_code": "provider_timeout"},
            )

    runtime = AgentRuntime(None, max_iterations=3)
    runtime.llm_budget = llm_budget
    runtime.tool_call_budget = tool_budget
    runtime.register_agent("qa", FakeAgent("qa", "qa"))
    llm = ReplanWaitAgent()
    rag = ProviderFailureAgent()
    runtime.register_agent("task_llm", llm)
    runtime.register_agent("task_rag", rag)
    runtime.initialize({
        "enable_multi_agent_orchestration": True,
        "orchestration_policy": {
            "enabled": True,
            "max_tasks": 4,
            "max_parallel_tasks": 2,
            "max_replans": 1,
            "total_timeout_seconds": 600,
            "require_parallel_benefit": False,
        },
        "session_id": "sess-replan-pending",
    })
    runtime.initialize_run(
        "run-replan-pending",
        "goal",
        start_agent="qa",
        initial_context={"session_id": "sess-replan-pending"},
    )
    dispatcher = AgentTaskDispatcher(
        "run-replan-pending",
        {"task_llm": llm, "task_rag": rag},
        session_id="sess-replan-pending",
        runtime_context=dict(runtime.state.context),
        llm_budget=llm_budget,
    )
    runtime.orchestrator = MultiAgentOrchestrator(
        OrchestrationPolicy(
            max_tasks=4,
            max_parallel_tasks=2,
            max_replans=1,
            total_timeout_seconds=600,
            require_parallel_benefit=False,
        ),
        planner=planner,
        dispatcher=dispatcher,
        pending_registry=runtime.task_pending_registry,
        session_id="sess-replan-pending",
    )
    runtime.orchestration_dispatcher = dispatcher
    runtime.orchestration_result_aggregator = TaskResultAggregator(dispatcher.result_loader())

    state = asyncio.run(runtime.execute("goal", start_agent="qa"))

    assert state.status == RuntimeStatus.WAITING_HUMAN
    assert len(planner_calls) == 2
    assert len(runtime.orchestrator.replan_records) == 1
    pending_id = state.context["pending_human_tool"]["pending_id"]
    assert runtime.orchestrator.run_state.waiting_task_ids == ("T3",)
    assert tool_budget.used == 3
    assert llm_budget.snapshot()["requests"] == 2

    resumed = asyncio.run(runtime.handle_decision(
        approved=True,
        pending_id=pending_id,
    ))

    assert resumed.status == RuntimeStatus.COMPLETED
    assert len(planner_calls) == 2
    assert len(runtime.orchestrator.replan_records) == 1
    assert llm_budget.snapshot()["requests"] == 2
    assert tool_budget.used == 4
    assert llm.calls == [("T1", False), ("T3", False), ("T3", True)]


def test_runtime_aclose_bounds_synchronous_mcp_cleanup():
    import threading

    async def run():
        runtime = AgentRuntime(None, max_iterations=2)
        runtime.RESOURCE_CLEANUP_TIMEOUT_SECONDS = 0.01
        released = threading.Event()
        threading.Timer(0.05, released.set).start()

        class BlockingRegistry:
            def close(self):
                released.wait()

        runtime.state.context["mcp_registry"] = BlockingRegistry()

        await runtime.aclose()

        assert runtime._closed is True
        errors = runtime.state.context["runtime_cleanup_errors"]
        assert errors[0]["resource"] == "mcp_registry"
        assert "TimeoutError" in errors[0]["error"]

    asyncio.run(run())


def test_runtime_aclose_bounds_async_skill_cleanup():
    async def run():
        runtime = AgentRuntime(None, max_iterations=2)
        runtime.RESOURCE_CLEANUP_TIMEOUT_SECONDS = 0.01

        class BlockingSkillRegistry:
            async def aclose(self):
                await asyncio.Event().wait()

        runtime.skill_registry = BlockingSkillRegistry()

        await runtime.aclose()

        assert runtime._closed is True
        errors = runtime.state.context["runtime_cleanup_errors"]
        assert errors[0]["resource"] == "skill_registry"
        assert "TimeoutError" in errors[0]["error"]

    asyncio.run(run())


def test_runtime_retries_output_validation_failure_within_repair_budget():
    class RepairAgent:
        def __init__(self):
            self.calls = 0

        async def execute(self, input_data, context, private_context, stream_callback=None):
            self.calls += 1
            value = {"invalid": True} if self.calls == 1 else {"answer": "validated"}
            return AgentResult(AgentStatus.SUCCESS, value)

    planner_calls = []
    llm = RepairAgent()
    rag = FakeAgent("rag-output")

    def planner(request):
        planner_calls.append(request)
        return PlanOutput({"completed": False, "plan": [
            {
                "task_id": "T1",
                "description": "structured answer",
                "agent_type": "llm",
                "input_schema": {"type": "object"},
                "dependencies": [],
                "retry_policy": {"max_attempts": 2, "backoff_seconds": 0, "max_backoff_seconds": 0},
                "timeout_seconds": 60,
                "output_schema": {
                    "type": "object",
                    "properties": {"answer": {"type": "string"}},
                    "required": ["answer"],
                    "additionalProperties": False,
                },
            },
            {
                "task_id": "T2",
                "description": "supporting answer",
                "agent_type": "rag",
                "input_schema": {"type": "object"},
                "dependencies": [],
                "timeout_seconds": 60,
                "output_schema": {"type": "string"},
            },
        ]})

    runtime = AgentRuntime(None, max_iterations=3)
    runtime.register_agent("qa", FakeAgent("qa", "qa"))
    runtime.register_agent("task_llm", llm)
    runtime.register_agent("task_rag", rag)
    runtime.initialize({
        "enable_multi_agent_orchestration": True,
        "orchestration_policy": {
            "enabled": True,
            "max_tasks": 4,
            "max_parallel_tasks": 2,
            "max_validation_repairs": 1,
            "max_replans": 1,
            "total_timeout_seconds": 300,
            "require_parallel_benefit": False,
        },
        "session_id": "sess-validation",
    })
    runtime.initialize_run("run-validation", "validate outputs", start_agent="qa", initial_context={"session_id": "sess-validation"})
    dispatcher = AgentTaskDispatcher(
        "run-validation",
        {"task_llm": llm, "task_rag": rag},
        session_id="sess-validation",
        runtime_context=dict(runtime.state.context),
    )
    runtime.orchestrator = MultiAgentOrchestrator(
        OrchestrationPolicy(
            max_tasks=4,
            max_parallel_tasks=2,
            max_validation_repairs=1,
            max_replans=1,
            total_timeout_seconds=300,
            require_parallel_benefit=False,
        ),
        planner=planner,
        dispatcher=dispatcher,
        pending_registry=runtime.task_pending_registry,
        session_id="sess-validation",
    )
    runtime.orchestration_dispatcher = dispatcher
    runtime.orchestration_result_aggregator = TaskResultAggregator(dispatcher.result_loader(), max_replans=1)

    state = asyncio.run(runtime.execute("validate outputs", start_agent="qa"))

    assert state.status == RuntimeStatus.COMPLETED, {
        "error_message": state.error_message,
        "llm_calls": llm.calls,
        "decisions": state.context.get("orchestration_decisions"),
        "retry_policy": runtime.orchestrator.dag.task_map["T1"].retry_policy.max_attempts,
        "retry_count": runtime.orchestrator.dag.task_map["T1"].retry_count,
        "task_status": runtime.orchestrator.dag.task_map["T1"].status.value,
        "task_error": runtime.orchestrator.dag.task_map["T1"].error,
        "side_effect_state": runtime.orchestrator.dag.task_map["T1"].side_effect_state,
        "task_results": runtime.state.context.get("orchestration_task_results"),
    }
    assert llm.calls == 2
    assert rag.calls == 1
    assert len(planner_calls) == 1
    assert any(item["mode"] == "multi_agent_validation_repair" for item in state.context["orchestration_decisions"])


def test_runtime_tool_permissions_do_not_disable_delegable_agents():
    runtime = AgentRuntime(None, max_iterations=2)
    runtime.register_agent("qa", FakeAgent("qa", "qa"))
    runtime.register_agent("task_mcp", FakeAgent("task_mcp", "mcp"))
    runtime.initialize({"orchestration_policy": {"enabled": True}})
    runtime.initialize_run(
        "run-capability-agent",
        "read a file",
        start_agent="qa",
        initial_context={"authorized_capabilities": ["file.read"]},
    )

    input_data = runtime._build_orchestration_input("read a file")
    descriptor = next(item for item in input_data.available_agents if item.name == "task_mcp")

    assert descriptor.allowed is True


def test_runtime_returns_planner_direct_answer_and_clarification_without_qa_fallback():
    class UnusedAgent:
        name = "unused"

        async def execute(self, input_data, context, private_context, stream_callback=None):
            raise AssertionError("Planner completion must not fall through to QA")

    async def run_case(fallback_reason, answer, expected_action):
        runtime = AgentRuntime(None, max_iterations=2)
        runtime.register_agent("qa", UnusedAgent())
        runtime.register_agent("task_llm", UnusedAgent())
        runtime.register_agent("task_rag", UnusedAgent())
        runtime.initialize({
            "enable_multi_agent_orchestration": True,
            "orchestration_policy": {
                "enabled": True,
                "max_tasks": 4,
                "max_parallel_tasks": 2,
            },
            "session_id": "sess-planner-decision",
        })
        runtime.initialize_run(
            "run-planner-decision",
            "request",
            start_agent="qa",
            initial_context={"session_id": "sess-planner-decision"},
        )
        runtime.orchestrator = MultiAgentOrchestrator(
            OrchestrationPolicy(enabled=True, allow_single_agent_fallback=True),
            planner=lambda request: PlanOutput(
                fallback_reason=fallback_reason,
                final_answer=answer,
            ),
        )

        state = await runtime.execute("request", start_agent="qa")

        assert state.status == RuntimeStatus.COMPLETED
        assert state.final_result == answer
        assert state.current_agent == "planning"
        assert state.context["orchestration_decisions"][-1]["mode"] == expected_action

    async def run():
        await run_case("planner_completed", "Direct answer", "single_agent")
        await run_case(
            "planner_clarification",
            "Which deployment environment should I target?",
            "clarification_requested",
        )

    asyncio.run(run())


def test_runtime_falls_back_to_normal_path_when_orchestration_disabled():
    class QA:
        name = "qa"
        async def execute(self, input_data, context, private_context, stream_callback=None):
            return AgentResult(AgentStatus.COMPLETE, "normal")

    runtime = AgentRuntime(None, max_iterations=3)
    runtime.register_agent("qa", QA())
    runtime.initialize()
    state = asyncio.run(runtime.execute("hello", start_agent="qa"))
    assert state.status == RuntimeStatus.COMPLETED
    assert state.final_result == "normal"


def test_runtime_does_not_use_multi_agent_when_policy_disallows():
    class QA:
        name = "qa"
        async def execute(self, input_data, context, private_context, stream_callback=None):
            return AgentResult(AgentStatus.COMPLETE, "normal")

    runtime = AgentRuntime(None, max_iterations=3)
    runtime.register_agent("qa", QA())
    runtime.register_agent("task_llm", FakeAgent("task_llm", "llm-answer"))
    runtime.register_agent("task_rag", FakeAgent("task_rag", "rag-answer"))
    runtime.initialize({
        "enable_multi_agent_orchestration": True,
        "orchestration_policy": {"enabled": False},
        "session_id": "sess-1",
    })
    runtime.initialize_run("run-1", "hello", start_agent="qa", initial_context={"session_id": "sess-1"})
    dispatcher = AgentTaskDispatcher("run-1", {"task_llm": runtime.agents["task_llm"], "task_rag": runtime.agents["task_rag"]}, session_id="sess-1", runtime_context=dict(runtime.state.context))
    runtime.orchestrator = MultiAgentOrchestrator(OrchestrationPolicy(enabled=False), planner=lambda req: (_ for _ in ()).throw(AssertionError("planner should not run")), dispatcher=dispatcher, session_id="sess-1")
    runtime.orchestration_dispatcher = dispatcher
    runtime.orchestration_result_aggregator = TaskResultAggregator(dispatcher.result_loader())

    state = asyncio.run(runtime.execute("hello", start_agent="qa"))
    assert state.status == RuntimeStatus.COMPLETED
    assert state.final_result == "normal"
    assert any(d["reason"] == "policy_or_availability" for d in state.context.get("orchestration_decisions", []))


def test_runtime_falls_back_when_planner_returns_no_plan():
    class QA:
        name = "qa"
        async def execute(self, input_data, context, private_context, stream_callback=None):
            return AgentResult(AgentStatus.COMPLETE, "normal")

    runtime = AgentRuntime(None, max_iterations=3)
    runtime.register_agent("qa", QA())
    runtime.register_agent("task_llm", FakeAgent("task_llm", "llm-answer"))
    runtime.register_agent("task_rag", FakeAgent("task_rag", "rag-answer"))
    runtime.initialize({
        "enable_multi_agent_orchestration": True,
        "orchestration_policy": {"enabled": True, "require_parallel_benefit": True},
        "session_id": "sess-1",
    })
    runtime.initialize_run("run-1", "hello", start_agent="qa", initial_context={"session_id": "sess-1"})
    dispatcher = AgentTaskDispatcher("run-1", {"task_llm": runtime.agents["task_llm"], "task_rag": runtime.agents["task_rag"]}, session_id="sess-1", runtime_context=dict(runtime.state.context))
    runtime.orchestrator = MultiAgentOrchestrator(
        OrchestrationPolicy(),
        planner=lambda req: PlanOutput({"completed": True, "answer": "just answer"}),
        dispatcher=dispatcher,
        session_id="sess-1",
    )
    runtime.orchestration_dispatcher = dispatcher
    runtime.orchestration_result_aggregator = TaskResultAggregator(dispatcher.result_loader())

    state = asyncio.run(runtime.execute("hello", start_agent="qa"))
    assert state.status == RuntimeStatus.COMPLETED
    assert state.final_result == "normal"
    assert any(d["mode"] == "single_agent" for d in state.context.get("orchestration_decisions", []))


def test_runtime_orchestration_uses_original_query_and_records_audit():
    captured = {}

    class QA:
        name = "qa"
        async def execute(self, input_data, context, private_context, stream_callback=None):
            return AgentResult(AgentStatus.COMPLETE, "normal")

    runtime = AgentRuntime(None, max_iterations=3)
    runtime.register_agent("qa", QA())
    runtime.register_agent("task_llm", FakeAgent("task_llm", "llm-answer"))
    runtime.register_agent("task_rag", FakeAgent("task_rag", "rag-answer"))
    runtime.initialize({
        "enable_multi_agent_orchestration": True,
        "orchestration_policy": {"enabled": True, "require_parallel_benefit": True},
        "session_id": "sess-1",
    })
    runtime.initialize_run("run-1", "original goal", start_agent="qa", initial_context={"session_id": "sess-1"})

    def planner(req):
        captured["original_query"] = req.original_query
        captured["session_id"] = req.session_id
        return PlanOutput({"completed": False, "plan": [
            {"task_id": "T1", "description": "llm", "agent_type": "llm", "dependencies": [], "timeout_seconds": 60, "output_schema": {"type": "string"}},
            {"task_id": "T2", "description": "rag", "agent_type": "rag", "dependencies": [], "timeout_seconds": 60, "output_schema": {"type": "string"}},
        ]})

    dispatcher = AgentTaskDispatcher("run-1", {"task_llm": runtime.agents["task_llm"], "task_rag": runtime.agents["task_rag"]}, session_id="sess-1", runtime_context=dict(runtime.state.context))
    runtime.orchestrator = MultiAgentOrchestrator(OrchestrationPolicy(), planner=planner, dispatcher=dispatcher, session_id="sess-1")
    runtime.orchestration_dispatcher = dispatcher
    runtime.orchestration_result_aggregator = TaskResultAggregator(dispatcher.result_loader())

    state = asyncio.run(runtime.execute("original goal", start_agent="qa"))

    assert captured["original_query"] == "original goal"
    assert captured["session_id"] == "sess-1"
    assert state.status == RuntimeStatus.COMPLETED
    assert state.context["orchestration_decisions"][0]["reason"] == "policy_allows"


def test_runtime_orchestration_waits_and_resumes_single_human_task():
    class HumanThenSuccess:
        name = "task_rag"
        def __init__(self):
            self.calls = 0
        async def execute(self, input_data, context, private_context, stream_callback=None):
            self.calls += 1
            if context.get("human_decision", {}).get("approved"):
                return AgentResult(AgentStatus.SUCCESS, "rag-approved", metadata={"quality_score": 1.0})
            return AgentResult(
                AgentStatus.NEEDS_HUMAN,
                {"kind": "tool_approval", "tool": "rag.search", "task": "search", "arguments": {"q": "x"}},
                metadata={"quality_score": 0.0},
            )

    runtime = AgentRuntime(None, max_iterations=3)
    runtime.register_agent("qa", FakeAgent("qa", "qa"))
    runtime.register_agent("task_llm", FakeAgent("task_llm", "llm-answer"))
    rag = HumanThenSuccess()
    runtime.register_agent("task_rag", rag)
    runtime.initialize({
        "enable_multi_agent_orchestration": True,
        "orchestration_policy": {"enabled": True, "require_parallel_benefit": False},
        "session_id": "sess-1",
    })
    runtime.initialize_run("run-1", "goal", start_agent="qa", initial_context={"session_id": "sess-1"})
    dispatcher = AgentTaskDispatcher("run-1", {"task_llm": runtime.agents["task_llm"], "task_rag": runtime.agents["task_rag"]}, session_id="sess-1", runtime_context=dict(runtime.state.context))
    runtime.orchestrator = MultiAgentOrchestrator(
        OrchestrationPolicy(require_parallel_benefit=False),
        planner=lambda req: PlanOutput({"completed": False, "plan": [
            {"task_id": "T1", "description": "llm", "agent_type": "llm", "dependencies": [], "timeout_seconds": 60, "output_schema": {"type": "string"}},
            {"task_id": "T2", "description": "rag", "agent_type": "rag", "dependencies": ["T1"], "timeout_seconds": 60, "output_schema": {"type": "string"}},
        ]}),
        dispatcher=dispatcher,
        session_id="sess-1",
    )
    runtime.orchestration_dispatcher = dispatcher
    runtime.orchestration_result_aggregator = TaskResultAggregator(dispatcher.result_loader())

    state = asyncio.run(runtime.execute("goal", start_agent="qa"))
    assert state.status == RuntimeStatus.WAITING_HUMAN
    pending = state.context.get("pending_human_tool")
    assert pending["orchestration"] is True
    assert pending["orchestration_task_id"] == "T2"

    resumed = asyncio.run(runtime.handle_decision(True, "ok", pending_id=pending["pending_id"]))
    assert resumed.status == RuntimeStatus.COMPLETED
    assert "rag-approved" in str(resumed.final_result)


def test_runtime_does_not_fallback_after_dispatch_side_effects():
    class QA:
        name = "qa"
        async def execute(self, input_data, context, private_context, stream_callback=None):
            return AgentResult(AgentStatus.COMPLETE, "should-not-run")

    class BadAgent:
        name = "task_rag"
        async def execute(self, input_data, context, private_context, stream_callback=None):
            return AgentResult(AgentStatus.FAILURE, "boom", error_code="bad")

    runtime = AgentRuntime(None, max_iterations=3)
    runtime.register_agent("qa", QA())
    runtime.register_agent("task_llm", FakeAgent("task_llm", "llm-answer"))
    runtime.register_agent("task_rag", BadAgent())
    runtime.initialize({
        "enable_multi_agent_orchestration": True,
        "orchestration_policy": {"enabled": True, "require_parallel_benefit": True, "allow_single_agent_fallback": True},
        "session_id": "sess-1",
    })
    runtime.initialize_run("run-1", "goal", start_agent="qa", initial_context={"session_id": "sess-1"})
    dispatcher = AgentTaskDispatcher("run-1", {"task_llm": runtime.agents["task_llm"], "task_rag": runtime.agents["task_rag"]}, session_id="sess-1", runtime_context=dict(runtime.state.context))
    runtime.orchestrator = MultiAgentOrchestrator(
        OrchestrationPolicy(),
        planner=lambda req: PlanOutput({"completed": False, "plan": [
            {"task_id": "T1", "description": "llm", "agent_type": "llm", "dependencies": [], "timeout_seconds": 60, "output_schema": {"type": "string"}},
            {"task_id": "T2", "description": "rag", "agent_type": "rag", "dependencies": [], "timeout_seconds": 60, "output_schema": {"type": "string"}},
        ]}),
        dispatcher=dispatcher,
        session_id="sess-1",
    )
    runtime.orchestration_dispatcher = dispatcher
    runtime.orchestration_result_aggregator = TaskResultAggregator(dispatcher.result_loader())

    state = asyncio.run(runtime.execute("goal", start_agent="qa"))
    assert state.status == RuntimeStatus.FAILED
    assert state.final_result is None
    assert any(d["mode"] == "multi_agent_failed" for d in state.context.get("orchestration_decisions", []))


def test_runtime_keeps_independent_progress_while_dependency_task_waits_for_human():
    class HumanGateAgent:
        def __init__(self):
            self.calls = []
            self.dependency_results = None

        async def execute(self, input_data, context, private_context, stream_callback=None):
            task_id = context["task_execution_request"]["task_id"]
            self.calls.append(task_id)
            if task_id == "T1" and not context.get("human_decision", {}).get("approved"):
                return AgentResult(
                    AgentStatus.NEEDS_HUMAN,
                    {"kind": "tool_approval", "tool": "search", "task": "search", "arguments": {"q": "x"}},
                )
            if task_id == "T3":
                self.dependency_results = context.get("dependency_results")
            return AgentResult(AgentStatus.SUCCESS, f"{task_id}-done", metadata={"quality_score": 1.0})

    class CountingAgent:
        def __init__(self):
            self.calls = []
            self.dependency_results = None

        async def execute(self, input_data, context, private_context, stream_callback=None):
            task_id = context["task_execution_request"]["task_id"]
            self.calls.append(task_id)
            if task_id == "T4":
                self.dependency_results = context.get("dependency_results")
            return AgentResult(AgentStatus.SUCCESS, f"{task_id}-done", metadata={"quality_score": 1.0})

    runtime = AgentRuntime(None, max_iterations=4)
    runtime.register_agent("qa", FakeAgent("qa", "qa"))
    llm = HumanGateAgent()
    rag = CountingAgent()
    runtime.register_agent("task_llm", llm)
    runtime.register_agent("task_rag", rag)
    runtime.initialize({
        "enable_multi_agent_orchestration": True,
        "orchestration_policy": {
            "enabled": True,
            "max_tasks": 6,
            "max_parallel_tasks": 2,
            "max_parallel_tasks_per_agent": 1,
            "max_replans": 1,
            "require_parallel_benefit": False,
        },
        "session_id": "sess-partial-progress",
    })
    runtime.initialize_run(
        "run-partial-progress",
        "complete independent and dependent tasks",
        start_agent="qa",
        initial_context={"session_id": "sess-partial-progress"},
    )
    dispatcher = AgentTaskDispatcher(
        "run-partial-progress",
        {"task_llm": llm, "task_rag": rag},
        session_id="sess-partial-progress",
        runtime_context=dict(runtime.state.context),
    )
    runtime.orchestrator = MultiAgentOrchestrator(
        OrchestrationPolicy(
            max_tasks=6,
            max_parallel_tasks=2,
            max_parallel_tasks_per_agent=1,
            max_replans=1,
            require_parallel_benefit=False,
        ),
        planner=lambda request: PlanOutput({"completed": False, "plan": [
            {"task_id": "T1", "description": "approval-gated task", "agent_type": "llm", "dependencies": [], "timeout_seconds": 60, "output_schema": {"type": "string"}},
            {"task_id": "T2", "description": "independent task", "agent_type": "rag", "dependencies": [], "timeout_seconds": 60, "output_schema": {"type": "string"}},
            {"task_id": "T3", "description": "blocked dependent task", "agent_type": "llm", "dependencies": ["T1"], "timeout_seconds": 60, "output_schema": {"type": "string"}},
            {"task_id": "T4", "description": "independent downstream task", "agent_type": "rag", "dependencies": ["T2"], "timeout_seconds": 60, "output_schema": {"type": "string"}},
        ]}),
        dispatcher=dispatcher,
        pending_registry=runtime.task_pending_registry,
        session_id="sess-partial-progress",
    )
    runtime.orchestration_dispatcher = dispatcher
    runtime.orchestration_result_aggregator = TaskResultAggregator(dispatcher.result_loader())

    state = asyncio.run(runtime.execute("complete independent and dependent tasks", start_agent="qa"))

    assert state.status == RuntimeStatus.WAITING_HUMAN
    pending = state.context["pending_human_tool"]
    assert llm.calls == ["T1"]
    assert rag.calls == ["T2", "T4"]
    assert llm.dependency_results is None
    assert rag.dependency_results == {"T2": "T2-done"}
    assert runtime.orchestrator._dag.task_map["T3"].status != AgentTaskStatus.SUCCEEDED

    state = asyncio.run(runtime.handle_decision(True, "approved", pending_id=pending["pending_id"]))

    assert state.status == RuntimeStatus.COMPLETED
    assert llm.calls == ["T1", "T1", "T3"]
    assert rag.calls == ["T2", "T4"]
    assert llm.dependency_results == {"T1": "T1-done"}
    assert "T3-done" in state.final_result
    assert "T4-done" in state.final_result


def test_runtime_resumes_multiple_independent_human_pending_tasks_one_at_a_time():
    class HumanThenSuccess:
        def __init__(self, name):
            self.name = name
            self.calls = 0

        async def execute(self, input_data, context, private_context, stream_callback=None):
            self.calls += 1
            if context.get("human_decision", {}).get("approved"):
                return AgentResult(AgentStatus.SUCCESS, f"{self.name}-approved", metadata={"quality_score": 1.0})
            return AgentResult(
                AgentStatus.NEEDS_HUMAN,
                {"kind": "tool_approval", "tool": f"{self.name}.search", "task": f"search {self.name}", "arguments": {"q": self.name}},
                metadata={"quality_score": 0.0},
            )

    runtime = AgentRuntime(None, max_iterations=3)
    runtime.register_agent("qa", FakeAgent("qa", "qa"))
    llm = HumanThenSuccess("llm")
    rag = HumanThenSuccess("rag")
    runtime.register_agent("task_llm", llm)
    runtime.register_agent("task_rag", rag)
    runtime.initialize({
        "enable_multi_agent_orchestration": True,
        "orchestration_policy": {"enabled": True, "require_parallel_benefit": False},
        "session_id": "sess-1",
    })
    runtime.initialize_run("run-multi-pending", "goal", start_agent="qa", initial_context={"session_id": "sess-1"})
    dispatcher = AgentTaskDispatcher(
        "run-multi-pending",
        {"task_llm": llm, "task_rag": rag},
        session_id="sess-1",
        runtime_context=dict(runtime.state.context),
    )
    runtime.orchestrator = MultiAgentOrchestrator(
        OrchestrationPolicy(require_parallel_benefit=False),
        planner=lambda req: PlanOutput({"completed": False, "plan": [
            {"task_id": "T1", "description": "llm", "agent_type": "llm", "dependencies": [], "timeout_seconds": 60, "output_schema": {"type": "string"}},
            {"task_id": "T2", "description": "rag", "agent_type": "rag", "dependencies": [], "timeout_seconds": 60, "output_schema": {"type": "string"}},
        ]}),
        dispatcher=dispatcher,
        pending_registry=runtime.task_pending_registry,
        session_id="sess-1",
    )
    runtime.orchestration_dispatcher = dispatcher
    runtime.orchestration_result_aggregator = TaskResultAggregator(dispatcher.result_loader())

    state = asyncio.run(runtime.execute("goal", start_agent="qa"))
    assert state.status == RuntimeStatus.WAITING_HUMAN
    first = state.context["pending_human_tool"]
    waiting_ids = state.context["orchestration_waiting_task_ids"]
    assert len(waiting_ids) == 2

    pending_records = asyncio.run(runtime.task_pending_registry.list_pending("run-multi-pending"))
    second_record = next(item for item in pending_records if item.pending_id != first["pending_id"])

    state = asyncio.run(runtime.handle_decision(True, "approved", pending_id=second_record.pending_id))
    assert state.status == RuntimeStatus.WAITING_HUMAN
    current = state.context["pending_human_tool"]
    assert current["pending_id"] == first["pending_id"]
    assert current["orchestration_task_id"] == first["orchestration_task_id"]

    state = asyncio.run(runtime.handle_decision(True, "approved", pending_id=first["pending_id"]))
    assert state.status == RuntimeStatus.COMPLETED
    assert "llm-approved" in state.final_result
    assert "rag-approved" in state.final_result


def test_runtime_bridges_structured_orchestration_events_to_stream_objects():
    runtime = AgentRuntime(None, max_iterations=2)
    received = []

    class Stream:
        def emit_event(self, event):
            received.append(event)

    runtime._bind_orchestration_stream(Stream())

    async def run():
        await runtime.task_observability.emit_run(
            "plan_created",
            "run-1",
            "session-1",
            plan_version=1,
            task_count=2,
        )
        await runtime.task_observability.flush()

    asyncio.run(run())

    assert received[0]["type"] == "plan_created"
    assert received[0]["run_id"] == "run-1"
    assert received[0]["metadata"]["task_count"] == 2


def test_runtime_resumes_multiple_client_pending_tasks_independently():
    class ClientAgent(FakeAgent):
        async def execute(self, input_data, context, private_context, stream_callback=None):
            client_result = context.get("last_client_execution")
            if isinstance(client_result, dict):
                return AgentResult(
                    AgentStatus.SUCCESS,
                    f"{self.name}:{client_result.get('data')}",
                    metadata={"quality_score": 1.0},
                )
            return AgentResult(
                AgentStatus.NEEDS_CLIENT_EXECUTION,
                {"kind": "client_execution_required", "task": self.name},
                "client execution is required",
            )

    runtime = AgentRuntime(None, max_iterations=3, session_id="sess-multi-pending")
    runtime.register_agent("qa", FakeAgent("qa", "qa"))
    runtime.register_agent("task_llm", ClientAgent("task_llm", ""))
    runtime.register_agent("task_rag", ClientAgent("task_rag", ""))
    runtime.initialize({
        "enable_multi_agent_orchestration": True,
        "orchestration_policy": {"enabled": True, "require_parallel_benefit": True},
        "session_id": "sess-multi-pending",
    })
    runtime.initialize_run(
        "run-multi-pending",
        "complete two client tasks",
        start_agent="qa",
        initial_context={
            "session_id": "sess-multi-pending",
            "owner_id": "owner-1",
            "client_id": "client-1",
        },
    )
    dispatcher = AgentTaskDispatcher(
        "run-multi-pending",
        {
            "task_llm": runtime.agents["task_llm"],
            "task_rag": runtime.agents["task_rag"],
        },
        session_id="sess-multi-pending",
        runtime_context=dict(runtime.state.context),
        private_contexts=runtime.state.private_contexts,
    )
    runtime.orchestrator = MultiAgentOrchestrator(
        OrchestrationPolicy(require_parallel_benefit=True),
        planner=lambda req: PlanOutput({"completed": False, "plan": [
            {"task_id": "T1", "description": "client llm", "agent_type": "llm", "dependencies": [], "timeout_seconds": 60, "output_schema": {"type": "string"}},
            {"task_id": "T2", "description": "client rag", "agent_type": "rag", "dependencies": [], "timeout_seconds": 60, "output_schema": {"type": "string"}},
        ]}),
        dispatcher=dispatcher,
        pending_registry=runtime.task_pending_registry,
        session_id="sess-multi-pending",
    )
    runtime.orchestration_dispatcher = dispatcher
    runtime.orchestration_result_aggregator = TaskResultAggregator(dispatcher.result_loader())

    state = asyncio.run(runtime.execute("complete two client tasks", start_agent="qa"))

    assert state.status == RuntimeStatus.WAITING_CLIENT
    pending = list(state.context["pending_tasks"])
    assert len(pending) == 2

    first = asyncio.run(runtime.handle_client_result(
        {"value": "first"},
        success=True,
        execution_id=pending[0]["execution_id"],
        session_id="sess-multi-pending",
    ))
    assert first.status == RuntimeStatus.WAITING_CLIENT
    assert len(first.context["pending_tasks"]) == 1

    second_pending = first.context["pending_tasks"][0]
    completed = asyncio.run(runtime.handle_client_result(
        {"value": "second"},
        success=True,
        execution_id=second_pending["execution_id"],
        session_id="sess-multi-pending",
    ))

    assert completed.status == RuntimeStatus.COMPLETED
    assert "first" in completed.final_result
    assert "second" in completed.final_result


def test_runtime_cancel_propagates_to_orchestration_pending_tasks():
    class WaitingAgent(FakeAgent):
        async def execute(self, input_data, context, private_context, stream_callback=None):
            return AgentResult(
                AgentStatus.NEEDS_CLIENT_EXECUTION,
                {"kind": "client_execution_required", "task": self.name},
                "client execution is required",
            )

    runtime = AgentRuntime(None, max_iterations=3, session_id="sess-cancel")
    runtime.register_agent("qa", FakeAgent("qa", "qa"))
    runtime.register_agent("task_llm", WaitingAgent("task_llm", ""))
    runtime.register_agent("task_rag", FakeAgent("task_rag", "rag"))
    runtime.initialize({
        "enable_multi_agent_orchestration": True,
        "orchestration_policy": {"enabled": True, "require_parallel_benefit": True},
        "session_id": "sess-cancel",
    })
    runtime.initialize_run(
        "run-cancel",
        "cancel this run",
        start_agent="qa",
        initial_context={"session_id": "sess-cancel", "owner_id": "owner-1", "client_id": "client-1"},
    )
    dispatcher = AgentTaskDispatcher(
        "run-cancel",
        {"task_llm": runtime.agents["task_llm"], "task_rag": runtime.agents["task_rag"]},
        session_id="sess-cancel",
        runtime_context=dict(runtime.state.context),
        private_contexts=runtime.state.private_contexts,
    )
    runtime.orchestrator = MultiAgentOrchestrator(
        OrchestrationPolicy(),
        planner=lambda req: PlanOutput({"completed": False, "plan": [
            {"task_id": "T1", "description": "client", "agent_type": "llm", "dependencies": [], "timeout_seconds": 60, "output_schema": {"type": "string"}},
            {"task_id": "T2", "description": "rag", "agent_type": "rag", "dependencies": [], "timeout_seconds": 60, "output_schema": {"type": "string"}},
        ]}),
        dispatcher=dispatcher,
        pending_registry=runtime.task_pending_registry,
        session_id="sess-cancel",
    )
    runtime.orchestration_dispatcher = dispatcher
    runtime.orchestration_result_aggregator = TaskResultAggregator(dispatcher.result_loader())

    waiting = asyncio.run(runtime.execute("cancel this run", start_agent="qa"))
    assert waiting.status == RuntimeStatus.WAITING_CLIENT

    cancelled = asyncio.run(runtime.cancel())

    assert cancelled.status == RuntimeStatus.CANCELLED
    assert cancelled.context["pending_tasks"] == []
    assert asyncio.run(runtime.task_pending_registry.list_pending("run-cancel")) == ()


def test_runtime_task_deadline_cancels_active_tasks():
    class HangingAgent:
        def __init__(self):
            self.calls = 0

        async def execute(self, input_data, context, private_context, stream_callback=None):
            self.calls += 1
            await asyncio.Event().wait()

    runtime = AgentRuntime(None, max_iterations=3)
    runtime.register_agent("qa", FakeAgent("qa", "qa"))
    hanging = HangingAgent()
    runtime.register_agent("task_llm", hanging)
    runtime.register_agent("task_rag", FakeAgent("task_rag", "rag"))
    runtime.initialize({
        "enable_multi_agent_orchestration": True,
        "orchestration_policy": {
            "enabled": True,
            "max_tasks": 4,
            "max_parallel_tasks": 2,
            "max_replans": 0,
            "max_validation_repairs": 0,
            "total_timeout_seconds": 0.2,
            "require_parallel_benefit": False,
        },
        "session_id": "sess-timeout",
    })
    runtime.initialize_run("run-timeout", "deadline test", start_agent="qa", initial_context={"session_id": "sess-timeout"})
    dispatcher = AgentTaskDispatcher(
        "run-timeout",
        {"task_llm": hanging, "task_rag": runtime.agents["task_rag"]},
        session_id="sess-timeout",
        runtime_context=dict(runtime.state.context),
    )
    planner_calls = []

    async def planner(request):
        planner_calls.append(request)
        return PlanOutput({"completed": False, "plan": [
            {
                "task_id": "T1",
                "description": "hang",
                "agent_type": "llm",
                "dependencies": [],
                "retry_policy": {"max_attempts": 1, "backoff_seconds": 0, "max_backoff_seconds": 0},
                "timeout_seconds": 0.1,
                "output_schema": {"type": "string"},
            },
            {"task_id": "T2", "description": "other", "agent_type": "rag", "dependencies": [], "timeout_seconds": 0.1, "output_schema": {"type": "string"}},
        ]})

    runtime.orchestrator = MultiAgentOrchestrator(
        OrchestrationPolicy(
            max_tasks=4,
            max_parallel_tasks=2,
            max_replans=0,
            max_validation_repairs=0,
            total_timeout_seconds=0.2,
            require_parallel_benefit=False,
        ),
        planner=planner,
        dispatcher=dispatcher,
        pending_registry=runtime.task_pending_registry,
        session_id="sess-timeout",
    )
    runtime.orchestration_dispatcher = dispatcher
    runtime.orchestration_result_aggregator = TaskResultAggregator(dispatcher.result_loader(), max_replans=0)

    assert runtime._orchestration_enabled()
    assert runtime.state.iteration_count == 0
    input_data = runtime._build_orchestration_input("deadline test")
    assert set(input_data.allowed_agent_names) == {"task_llm", "task_rag"}
    assert runtime.orchestrator.select_execution_mode(input_data, input_data.policy.min_tasks_for_orchestration) == "multi_agent"
    state = asyncio.run(runtime.execute("deadline test", start_agent="qa"))
    assert len(planner_calls) == 1

    assert state.status == RuntimeStatus.FAILED
    assert state.error_message == "orchestration_aggregation_incomplete"
    assert hanging.calls == 1





def _build_replan_pending_runtime(pending_ttl=None):
    import time

    from application.orchestration.orchestrator import OrchestrationPolicy
    from application.orchestration.planning import PlanOutput
    from application.orchestration.task_dispatcher import AgentTaskDispatcher
    from application.runtime.llm_budget import LLMCallBudget
    from application.runtime.tool_call_budget import ToolCallBudget

    planner_calls = []
    tool_budget = ToolCallBudget(4)
    llm_budget = LLMCallBudget(
        type("TokenCounter", (), {
            "count_messages": lambda self, messages, model_id=None: 5,
            "count_text": lambda self, value, model_id=None: 4,
        })(),
        max_requests=2,
        max_total_tokens=100,
        max_concurrency=2,
        max_output_tokens=10,
        timeout_seconds=2,
        allowed_model_ids=["test-model"],
    )

    async def planner(request):
        async def invoke():
            return "plan"

        await llm_budget.execute(
            [{"role": "user", "content": request.original_query}],
            invoke,
            "test-model",
        )
        planner_calls.append(request)
        if len(planner_calls) == 1:
            return PlanOutput({"completed": False, "plan": [
                {
                    "task_id": "T1",
                    "description": "completed branch",
                    "agent_type": "llm",
                    "dependencies": [],
                    "retry_policy": {"max_attempts": 1, "backoff_seconds": 0, "max_backoff_seconds": 0},
                    "timeout_seconds": 60,
                    "output_schema": {"type": "string"},
                },
                {
                    "task_id": "T2",
                    "description": "provider failure branch",
                    "agent_type": "rag",
                    "dependencies": [],
                    "retry_policy": {"max_attempts": 1, "backoff_seconds": 0, "max_backoff_seconds": 0},
                    "timeout_seconds": 60,
                    "output_schema": {"type": "string"},
                },
            ]})
        return PlanOutput({"completed": False, "plan": [
            {
                "task_id": "T3",
                "description": "replacement branch requiring approval",
                "agent_type": "llm",
                "dependencies": [],
                "timeout_seconds": 60,
                "output_schema": {"type": "string"},
            },
        ]})

    class ReplanWaitAgent:
        name = "task_llm"

        def __init__(self):
            self.calls = []

        async def execute(self, input_data, context, private_context, stream_callback=None):
            task_id = context["task_execution_request"]["task_id"]
            self.calls.append((task_id, bool(context.get("human_decision"))))
            assert tool_budget.reserve()
            if task_id == "T3" and not context.get("human_decision"):
                pending = {
                    "kind": "tool_approval",
                    "tool": "task_llm.approve",
                    "task": "approve replacement task",
                    "arguments": {},
                    "effect": "read",
                }
                if pending_ttl is not None:
                    pending["expires_at"] = time.time() + pending_ttl
                return AgentResult(AgentStatus.NEEDS_HUMAN, pending)
            return AgentResult(AgentStatus.SUCCESS, f"{task_id}-output")

    class ProviderFailureAgent:
        name = "task_rag"

        async def execute(self, input_data, context, private_context, stream_callback=None):
            assert tool_budget.reserve()
            return AgentResult(
                AgentStatus.FAILURE,
                None,
                "provider timed out",
                metadata={"error_code": "provider_timeout"},
            )

    runtime = AgentRuntime(None, max_iterations=3)
    runtime.llm_budget = llm_budget
    runtime.tool_call_budget = tool_budget
    runtime.register_agent("qa", FakeAgent("qa", "qa"))
    llm = ReplanWaitAgent()
    rag = ProviderFailureAgent()
    runtime.register_agent("task_llm", llm)
    runtime.register_agent("task_rag", rag)
    runtime.initialize({
        "enable_multi_agent_orchestration": True,
        "orchestration_policy": {
            "enabled": True,
            "max_tasks": 4,
            "max_parallel_tasks": 2,
            "max_replans": 1,
            "total_timeout_seconds": 600,
            "require_parallel_benefit": False,
        },
        "session_id": "sess-replan-interleaving",
    })
    runtime.initialize_run(
        "run-replan-interleaving",
        "goal",
        start_agent="qa",
        initial_context={"session_id": "sess-replan-interleaving"},
    )
    dispatcher = AgentTaskDispatcher(
        "run-replan-interleaving",
        {"task_llm": llm, "task_rag": rag},
        session_id="sess-replan-interleaving",
        runtime_context=dict(runtime.state.context),
        llm_budget=llm_budget,
    )
    runtime.orchestrator = MultiAgentOrchestrator(
        OrchestrationPolicy(
            max_tasks=4,
            max_parallel_tasks=2,
            max_replans=1,
            total_timeout_seconds=600,
            require_parallel_benefit=False,
        ),
        planner=planner,
        dispatcher=dispatcher,
        pending_registry=runtime.task_pending_registry,
        session_id="sess-replan-interleaving",
    )
    runtime.orchestration_dispatcher = dispatcher
    runtime.orchestration_result_aggregator = TaskResultAggregator(dispatcher.result_loader())
    return runtime, llm, planner_calls, tool_budget, llm_budget


def test_replan_pending_cancellation_cancels_only_unfinished_work_and_preserves_budgets():
    runtime, llm, planner_calls, tool_budget, llm_budget = _build_replan_pending_runtime()

    async def run():
        waiting = await runtime.execute("goal", start_agent="qa")
        waiting_status = waiting.status
        pending_before = await runtime.task_pending_registry.list_pending("run-replan-interleaving")
        cancelled = await runtime.cancel("cancel_during_replan_pending")
        pending_after = await runtime.task_pending_registry.list_pending("run-replan-interleaving")
        return waiting_status, pending_before, cancelled, pending_after

    waiting_status, pending_before, cancelled, pending_after = asyncio.run(run())

    assert waiting_status == RuntimeStatus.WAITING_HUMAN
    assert len(pending_before) == 1
    assert cancelled.status == RuntimeStatus.CANCELLED
    assert pending_after == ()
    assert runtime.state.context.get("pending_human_tool") is None
    assert runtime.state.context["orchestration_pending_tasks"] == []
    assert len(planner_calls) == 2
    assert llm.calls == [("T1", False), ("T3", False)]
    assert tool_budget.used == 3
    assert llm_budget.snapshot()["requests"] == 2


def test_replan_pending_expiry_fails_run_without_restarting_completed_branches():
    runtime, llm, planner_calls, tool_budget, llm_budget = _build_replan_pending_runtime(0.05)

    async def run():
        waiting = await runtime.execute("goal", start_agent="qa")
        waiting_status = waiting.status
        pending_id = waiting.context["pending_human_tool"]["pending_id"]
        await asyncio.sleep(0.1)
        try:
            await runtime.handle_decision(approved=True, pending_id=pending_id)
        except ValueError:
            pass
        active_pending = await runtime.task_pending_registry.list_pending("run-replan-interleaving")
        return waiting_status, active_pending

    waiting_status, active_pending = asyncio.run(run())

    assert waiting_status == RuntimeStatus.WAITING_HUMAN
    assert active_pending == ()
    assert runtime.state.status == RuntimeStatus.FAILED
    assert runtime.state.context.get("pending_human_tool") is None
    assert runtime.state.context["orchestration_pending_tasks"] == []
    assert len(planner_calls) == 2
    assert llm.calls == [("T1", False), ("T3", False)]
    assert tool_budget.used == 3
    assert llm_budget.snapshot()["requests"] == 2


def test_runtime_records_multi_agent_failure_when_resumed_dag_fails():
    from types import SimpleNamespace

    runtime = AgentRuntime(None, max_iterations=3)
    runtime.register_agent("qa", FakeAgent("qa", "qa"))
    runtime.initialize({"session_id": "session-resume-error"})
    runtime.initialize_run(
        "run-resume-error",
        "resume task",
        start_agent="qa",
        initial_context={"session_id": "session-resume-error"},
    )

    class FailingOrchestrator:
        def __init__(self):
            self.phase = SimpleNamespace(value="running")

        async def continue_dispatch(self, input_data, dag):
            raise RuntimeError("dispatch failed")

        async def _await_run_deadline(self, input_data, awaitable, dag):
            return await awaitable

        def fail(self, *args, **kwargs):
            self.phase = SimpleNamespace(value="fail")

    runtime.orchestrator = FailingOrchestrator()

    state = asyncio.run(runtime._continue_orchestration_dag(object(), object()))

    assert state.status == RuntimeStatus.FAILED
    assert any(
        decision["mode"] == "multi_agent_failed"
        and decision["reason"] == "orchestration_resume_error:RuntimeError"
        for decision in state.context["orchestration_decisions"]
    )
