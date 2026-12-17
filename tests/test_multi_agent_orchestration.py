import asyncio

from application.runtime.agent_task_dispatcher import AgentTaskDispatcher
from application.runtime.multi_agent_orchestrator import MultiAgentOrchestrator
from application.runtime.task_dag_scheduler import TaskDAGScheduler, TaskExecutionOutcome
from application.runtime.task_result_aggregator import AggregationStatus, TaskResultAggregator
from application.runtime.task_pending import TaskPendingRegistry
from clients.agents.agent_base import AgentResult, AgentStatus
from clients.agents.runtime_state import RuntimeStatus
from domain.runtime.task_dag import AgentTask, AgentTaskDAG, AgentTaskStatus


def task(task_id, agent_name, dependencies=()):
    return AgentTask(
        task_id=task_id,
        run_id="run-1",
        agent_name=agent_name,
        input={"task_id": task_id, "description": task_id, "agent_type": "llm", "dependencies": list(dependencies)},
        dependencies=dependencies,
        input_schema={"type": "object"},
        output_schema={"type": "string"},
    )


class StaticAgent:
    def __init__(self, name, value, delay=0):
        self.name = name
        self.value = value
        self.delay = delay

    async def execute(self, input_data, context, private_context, stream_callback=None):
        if self.delay:
            await asyncio.sleep(self.delay)
        return AgentResult(AgentStatus.SUCCESS, self.value)


class WaitingAgent:
    async def execute(self, input_data, context, private_context, stream_callback=None):
        return AgentResult(
            AgentStatus.NEEDS_HUMAN,
            {"kind": "operation_approval", "tool": "write", "arguments": {"value": 1}},
        )


def runtime_context():
    return {
        "run_id": "run-1",
        "session_id": "session-1",
        "owner_id": "owner-1",
        "client_id": "client-1",
        "original_query": "Run independent tasks",
        "context_snapshot": {"conversation_version": 1},
    }


def test_dispatcher_runs_registered_agent_and_stores_scoped_output():
    contexts = runtime_context()
    private_contexts = {}
    dispatcher = AgentTaskDispatcher(
        {"agent_a": StaticAgent("agent_a", "result")},
        lambda: contexts,
        lambda: private_contexts,
    )

    outcome = asyncio.run(dispatcher.execute(task("task-a", "agent_a")))

    assert outcome.status == AgentTaskStatus.SUCCEEDED
    output = dispatcher.load_output(outcome.result_ref)
    assert output.run_id == "run-1"
    assert output.task_id == "task-a"
    assert output.value == "result"


def test_dispatcher_rejects_unregistered_agent():
    dispatcher = AgentTaskDispatcher({}, runtime_context, dict)

    try:
        asyncio.run(dispatcher.execute(task("task-a", "missing")))
    except ValueError as error:
        assert "not registered" in str(error)
    else:
        raise AssertionError("unregistered Agent must be rejected")


def test_dispatcher_maps_human_approval_to_task_pending():
    registry = TaskPendingRegistry()
    scheduler = TaskDAGScheduler(pending_registry=registry)
    dispatcher = AgentTaskDispatcher(
        {"agent_a": WaitingAgent()},
        runtime_context,
        dict,
    )

    execution = asyncio.run(scheduler.execute(
        AgentTaskDAG("run-1", (task("task-a", "agent_a"),)),
        dispatcher.execute,
    ))

    pending_task = execution.dag.task_map["task-a"]
    assert pending_task.status == AgentTaskStatus.WAITING_HUMAN
    assert pending_task.pending_id
    pending = asyncio.run(registry.get(pending_task.pending_id))
    assert pending.task_id == "task-a"
    assert pending.execution_subject == "client-1"


def test_orchestrator_executes_independent_agents_concurrently_and_finalizes_once():
    active = 0
    peak = 0

    class ConcurrentAgent:
        def __init__(self, value):
            self.value = value

        async def execute(self, input_data, context, private_context, stream_callback=None):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0.03)
            active -= 1
            return AgentResult(AgentStatus.SUCCESS, self.value)

    agents = {
        "agent_a": ConcurrentAgent("alpha"),
        "agent_b": ConcurrentAgent("beta"),
    }
    dispatcher = AgentTaskDispatcher(agents, runtime_context, dict)
    aggregator = TaskResultAggregator(dispatcher.load_output)
    orchestrator = MultiAgentOrchestrator(TaskDAGScheduler(max_concurrency=2), dispatcher, aggregator)
    dag = AgentTaskDAG("run-1", (
        task("task-a", "agent_a"),
        task("task-b", "agent_b"),
    ))

    async def run():
        return await orchestrator.execute(
            dag,
            lambda report: f"{report.outputs['task-a']}:{report.outputs['task-b']}",
        )

    result = asyncio.run(run())

    assert peak == 2
    assert result.aggregation.status == AggregationStatus.READY
    assert result.final_result.final_answer == "alpha:beta"
    assert result.final_result.idempotency_key == "run-1:final:v1"


def test_orchestrator_does_not_finalize_while_a_task_is_waiting():
    dispatcher = AgentTaskDispatcher(
        {"agent_a": WaitingAgent()},
        runtime_context,
        dict,
    )
    orchestrator = MultiAgentOrchestrator(
        TaskDAGScheduler(),
        dispatcher,
        TaskResultAggregator(dispatcher.load_output),
    )

    result = asyncio.run(orchestrator.execute(
        AgentTaskDAG("run-1", (task("task-a", "agent_a"),)),
        lambda report: "must not be finalized",
    ))

    assert result.aggregation.status == AggregationStatus.WAITING
    assert result.final_result is None

def test_runtime_factory_assembles_run_scoped_orchestration_services():
    from types import SimpleNamespace

    from clients.agents.runtime_factory import RuntimeFactory

    from application.runtime.tool_call_budget import RunToolCallBudget

    runtime = SimpleNamespace(
        agents={
            "agent_a": StaticAgent("agent_a", "result"),
            "planning": StaticAgent("planning", "result"),
            "task_llm": StaticAgent("task_llm", "result"),
        },
        state=SimpleNamespace(context=runtime_context(), private_contexts={}),
        task_pending_registry=TaskPendingRegistry(),
        task_observability=None,
        context_storage=None,
        tool_call_budget=RunToolCallBudget(max_calls=10),
        _resume_task_pending=lambda *args: None,
        _persist_task_dag=lambda dag: None,
        _persist_task_pending_records=lambda run_id: True,
        _cancel_event=asyncio.Event(),
        session_id="session-1",
    )

    runtime.state.context["planning_policy"] = {
        "max_run_timeout_seconds": 120,
        "allowed_model_ids": ["test-model"],
    }
    RuntimeFactory._setup_orchestrator(runtime)

    assert runtime.state.context["planning_policy"]["max_run_timeout_seconds"] == 120
    assert runtime.state.context["planning_policy"]["allowed_model_ids"] == ["test-model"]
    assert isinstance(runtime.task_scheduler, TaskDAGScheduler)
    assert runtime.task_dispatcher is not None
    assert isinstance(runtime.orchestrator, MultiAgentOrchestrator)
    assert runtime.state.context["planning_policy"]["allowed_agent_types"] == ["llm"]

def test_orchestrator_uses_planner_and_restores_validated_dag():
    from datetime import datetime, timezone

    class Planner:
        async def execute(self, input_data, context, private_context, stream_callback=None):
            context["current_plan"] = {
                "run_id": "run-1",
                "version": 1,
                "tasks": [{
                    "task_id": "planned-a",
                    "run_id": "run-1",
                    "agent_name": "agent_a",
                    "input": {"description": "planned task"},
                    "dependencies": [],
                    "status": "pending",
                    "result_ref": None,
                    "error": None,
                    "retry_count": 0,
                    "priority": 1,
                    "timeout_seconds": 30,
                    "retry_policy": {"max_attempts": 1, "backoff_seconds": 0, "max_backoff_seconds": 60},
                    "resource_tags": [],
                    "input_schema": {"type": "object"},
                    "output_schema": {"type": "string"},
                    "model_id": None,
                    "created_at": datetime.now(timezone.utc).isoformat(),
                }],
            }
            return AgentResult(AgentStatus.SUCCESS, {"task_id": "planned-a"})

    from application.runtime.multi_agent_orchestrator import OrchestrationPhase, OrchestrationRequest

    context = runtime_context()
    private_contexts = {}
    dispatcher = AgentTaskDispatcher(
        {"agent_a": StaticAgent("agent_a", "result")},
        lambda: context,
        lambda: private_contexts,
    )
    orchestrator = MultiAgentOrchestrator(
        TaskDAGScheduler(),
        dispatcher,
        TaskResultAggregator(dispatcher.load_output),
        planner=Planner(),
        context_provider=lambda: context,
        private_contexts_provider=lambda: private_contexts,
    )
    llm_budget = object()
    cancel_event = asyncio.Event()
    request = OrchestrationRequest(
        "run-1",
        "session-1",
        "do the task",
        context_snapshot={"conversation_version": 1},
        available_agents=orchestrator.available_agents,
        execution_policy={"allowed_agent_types": ["llm"]},
        llm_budget=llm_budget,
        cancel_event=cancel_event,
    )

    planned = asyncio.run(orchestrator.create_plan(request))

    assert planned.dag.run_id == "run-1"
    assert planned.dag.tasks[0].task_id == "planned-a"
    assert planned.dag.tasks[0].agent_name == "agent_a"
    assert context["available_agents"][0]["agent_name"] == "agent_a"
    assert context["planning_policy"]["allowed_agent_types"] == ["llm"]
    assert orchestrator._llm_budgets["run-1"] is llm_budget
    assert orchestrator._cancel_events["run-1"] is cancel_event
    assert orchestrator.state_snapshot("run-1")["phase"] == OrchestrationPhase.VALIDATING.value


def test_orchestrator_rejects_planner_agent_outside_runtime_registry():
    from datetime import datetime, timezone

    class Planner:
        async def execute(self, input_data, context, private_context, stream_callback=None):
            context["current_plan"] = {
                "run_id": "run-1",
                "version": 1,
                "tasks": [{
                    "task_id": "planned-a",
                    "run_id": "run-1",
                    "agent_name": "not-registered",
                    "input": {"description": "planned task"},
                    "dependencies": [],
                    "status": "pending",
                    "retry_count": 0,
                    "priority": 0,
                    "timeout_seconds": 30,
                    "retry_policy": {"max_attempts": 1},
                    "resource_tags": [],
                    "input_schema": {"type": "object"},
                    "output_schema": {"type": "string"},
                    "created_at": datetime.now(timezone.utc).isoformat(),
                }],
            }
            return AgentResult(AgentStatus.SUCCESS, {})

    dispatcher = AgentTaskDispatcher({"agent_a": StaticAgent("agent_a", "result")}, runtime_context, dict)
    orchestrator = MultiAgentOrchestrator(
        TaskDAGScheduler(),
        dispatcher,
        TaskResultAggregator(dispatcher.load_output),
        planner=Planner(),
        context_provider=runtime_context,
        private_contexts_provider=dict,
    )

    try:
        asyncio.run(orchestrator.create_plan("do the task"))
    except ValueError as error:
        assert "delegation allowlist" in str(error)
    else:
        raise AssertionError("unregistered planned Agents must be rejected")


def test_waiting_task_does_not_block_independent_ready_tasks():
    dispatcher = AgentTaskDispatcher(
        {
            "agent_a": WaitingAgent(),
            "agent_b": StaticAgent("agent_b", "independent result"),
        },
        runtime_context,
        dict,
    )
    orchestrator = MultiAgentOrchestrator(
        TaskDAGScheduler(max_concurrency=2),
        dispatcher,
        TaskResultAggregator(dispatcher.load_output),
    )
    dag = AgentTaskDAG("run-1", (
        task("task-waiting", "agent_a"),
        task("task-independent", "agent_b"),
        task("task-dependent", "agent_b", ("task-waiting",)),
    ))

    result = asyncio.run(orchestrator.execute(dag))

    states = result.execution.dag.task_map
    assert states["task-waiting"].status == AgentTaskStatus.WAITING_HUMAN
    assert states["task-independent"].status == AgentTaskStatus.SUCCEEDED
    assert states["task-dependent"].status == AgentTaskStatus.PENDING
    assert result.aggregation.status == AggregationStatus.WAITING


def test_agent_runtime_executes_planned_parallel_tasks_and_commits_one_answer():
    from datetime import datetime, timezone

    from application.runtime.agent_task_dispatcher import AgentTaskDispatcher
    from application.runtime.multi_agent_orchestrator import MultiAgentOrchestrator
    from application.runtime.task_dag_scheduler import TaskDAGScheduler
    from application.runtime.task_result_aggregator import TaskResultAggregator
    from clients.agents.agent_runtime import AgentRuntime

    active = 0
    peak = 0

    class PlannedAgent:
        async def execute(self, input_data, context, private_context, stream_callback=None):
            tasks = []
            for task_id, agent_name in (("task-a", "agent_a"), ("task-b", "agent_b")):
                tasks.append({
                    "task_id": task_id,
                    "run_id": "run-runtime",
                    "agent_name": agent_name,
                    "input": {
                        "task_id": task_id,
                        "description": task_id,
                        "agent_type": "llm",
                        "dependencies": [],
                    },
                    "dependencies": [],
                    "status": "pending",
                    "result_ref": None,
                    "error": None,
                    "retry_count": 0,
                    "priority": 0,
                    "timeout_seconds": 30,
                    "retry_policy": {"max_attempts": 1, "backoff_seconds": 0, "max_backoff_seconds": 60},
                    "resource_tags": [],
                    "input_schema": {"type": "object"},
                    "output_schema": {"type": "string"},
                    "model_id": None,
                    "created_at": datetime.now(timezone.utc).isoformat(),
                })
            context["current_plan"] = {"run_id": "run-runtime", "version": 1, "tasks": tasks}
            return AgentResult(AgentStatus.SUCCESS, {"planned": True})

    class ParallelAgent:
        def __init__(self, value):
            self.value = value

        async def execute(self, input_data, context, private_context, stream_callback=None):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0.03)
            active -= 1
            return AgentResult(AgentStatus.SUCCESS, self.value)

    class FinalAgent:
        async def execute(self, input_data, context, private_context, stream_callback=None):
            values = input_data["task_results"]
            return AgentResult(AgentStatus.SUCCESS, f"{values['task-a']}:{values['task-b']}")

    runtime = AgentRuntime(None, max_iterations=10)
    runtime.register_agent("planning", PlannedAgent())
    runtime.register_agent("agent_a", ParallelAgent("alpha"))
    runtime.register_agent("agent_b", ParallelAgent("beta"))
    runtime.register_agent("task_llm", FinalAgent())
    runtime.initialize()
    dispatcher = AgentTaskDispatcher(runtime.agents, lambda: runtime.state.context, lambda: runtime.state.private_contexts)
    runtime.orchestrator = MultiAgentOrchestrator(
        TaskDAGScheduler(max_concurrency=2),
        dispatcher,
        TaskResultAggregator(dispatcher.load_output),
        planner=runtime.agents["planning"],
        context_provider=lambda: runtime.state.context,
        private_contexts_provider=lambda: runtime.state.private_contexts,
    )
    runtime.initialize_run(
        "run-runtime",
        "answer the request",
        start_agent="planning",
        initial_context={
            "run_id": "run-runtime",
            "session_id": "session-runtime",
            "owner_id": "owner-runtime",
            "client_id": "client-runtime",
        },
    )

    result = asyncio.run(runtime.execute("answer the request"))

    assert peak == 2
    assert result.status.value == "completed"
    assert result.final_result == "alpha:beta"
    assert len([item for item in result.history if item["agent"] == "task_aggregator"]) == 1


def test_orchestrator_resumes_one_human_task_and_dispatches_its_dependents():
    registry = TaskPendingRegistry()
    runtime_context_value = runtime_context()
    private_contexts = {}
    dispatcher = None

    def resume(task_value, pending, decision, result):
        return dispatcher._outcome(
            task_value,
            AgentResult(AgentStatus.SUCCESS, "approved result"),
        )

    dispatcher = AgentTaskDispatcher(
        {
            "agent_a": WaitingAgent(),
            "agent_b": StaticAgent("agent_b", "dependent result"),
        },
        lambda: runtime_context_value,
        lambda: private_contexts,
        pending_executor=resume,
    )
    orchestrator = MultiAgentOrchestrator(
        TaskDAGScheduler(pending_registry=registry),
        dispatcher,
        TaskResultAggregator(dispatcher.load_output),
    )
    dag = AgentTaskDAG("run-1", (
        task("task-a", "agent_a"),
        task("task-b", "agent_b", ("task-a",)),
    ))

    async def run():
        waiting = await orchestrator.execute(dag)
        pending = await registry.get(waiting.execution.dag.task_map["task-a"].pending_id)
        runtime_context_value["replan_history"] = [{
            "from_plan_version": 1,
            "to_plan_version": 2,
            "task_ids": ["previous-task"],
            "mode": "planner_replan",
        }]
        runtime_context_value["orchestration_attempt_usage"] = {"previous-task": 2}
        orchestrator.restore_state({
            "run_id": "run-1",
            "phase": "waiting",
            "plan_version": 2,
            "replan_count": 1,
        })
        resumed = await orchestrator.resume_pending(
            waiting.execution.dag,
            pending.pending_id,
            pending.execution_subject,
            "approve",
            "decision-1",
            {"approved": True},
            finalizer=lambda report: f"{report.outputs['task-a']}:{report.outputs['task-b']}",
            plan_version=2,
            replan_count=1,
        )
        return waiting, resumed

    waiting, resumed = asyncio.run(run())

    assert waiting.execution.waiting_task_ids == ("task-a",)
    assert resumed.execution.dag.task_map["task-a"].status == AgentTaskStatus.SUCCEEDED
    assert resumed.execution.dag.task_map["task-b"].status == AgentTaskStatus.SUCCEEDED
    assert resumed.final_result.final_answer == "approved result:dependent result"
    assert resumed.replan_history[0]["to_plan_version"] == 2


def test_orchestrator_resumes_client_execution_into_the_waiting_task():
    registry = TaskPendingRegistry()
    contexts = runtime_context()
    private_contexts = {}

    class ClientAgent:
        async def execute(self, input_data, context, private_context, stream_callback=None):
            result = context.get("last_client_execution")
            if result is None:
                return AgentResult(
                    AgentStatus.NEEDS_CLIENT_EXECUTION,
                    {
                        "kind": "client_execution_required",
                        "required_capability": "filesystem",
                        "tool": "read_file",
                        "description": "Read a local file",
                        "arguments": {"path": "example.txt"},
                    },
                )
            if result["success"]:
                return AgentResult(AgentStatus.SUCCESS, result["data"])
            return AgentResult(AgentStatus.FAILURE, None, result["error"])

    dispatcher = AgentTaskDispatcher(
        {"agent_a": ClientAgent()},
        lambda: contexts,
        lambda: private_contexts,
    )
    orchestrator = MultiAgentOrchestrator(
        TaskDAGScheduler(pending_registry=registry),
        dispatcher,
        TaskResultAggregator(dispatcher.load_output),
    )
    dag = AgentTaskDAG("run-1", (task("task-a", "agent_a"),))

    async def run():
        waiting = await orchestrator.execute(dag)
        pending_task = waiting.execution.dag.task_map["task-a"]
        pending = await registry.get(pending_task.pending_id)
        resumed = await orchestrator.resume_pending(
            waiting.execution.dag,
            pending.pending_id,
            pending.execution_subject,
            "client_result",
            "client-result-1",
            {"success": True, "data": "file contents", "error": ""},
            finalizer=lambda report: report.outputs["task-a"],
        )
        return waiting, resumed

    waiting, resumed = asyncio.run(run())

    assert waiting.execution.waiting_task_ids == ("task-a",)
    assert resumed.execution.dag.task_map["task-a"].status == AgentTaskStatus.SUCCEEDED
    assert resumed.final_result.final_answer == "file contents"


def test_agent_runtime_decision_resumes_the_matching_pending_dag_task():
    from datetime import datetime, timezone

    from application.runtime.agent_task_dispatcher import AgentTaskDispatcher
    from application.runtime.multi_agent_orchestrator import MultiAgentOrchestrator
    from application.runtime.task_dag_scheduler import TaskDAGScheduler
    from application.runtime.task_result_aggregator import TaskResultAggregator
    from clients.agents.agent_runtime import AgentRuntime

    class PlannedAgent:
        async def execute(self, input_data, context, private_context, stream_callback=None):
            tasks = []
            for task_id, agent_name in (("task-a", "agent_a"), ("task-b", "agent_b")):
                tasks.append({
                    "task_id": task_id,
                    "run_id": "run-pending",
                    "agent_name": agent_name,
                    "input": {
                        "task_id": task_id,
                        "description": task_id,
                        "agent_type": "llm",
                        "dependencies": [],
                    },
                    "dependencies": [],
                    "status": "pending",
                    "result_ref": None,
                    "error": None,
                    "retry_count": 0,
                    "priority": 0,
                    "timeout_seconds": 30,
                    "retry_policy": {"max_attempts": 1, "backoff_seconds": 0, "max_backoff_seconds": 60},
                    "resource_tags": [],
                    "input_schema": {"type": "object"},
                    "output_schema": {"type": "string"},
                    "model_id": None,
                    "created_at": datetime.now(timezone.utc).isoformat(),
                })
            context["current_plan"] = {"run_id": "run-pending", "version": 1, "tasks": tasks}
            return AgentResult(AgentStatus.SUCCESS, {"planned": True})

    class PendingAgent:
        name = "agent_a"
        tools = {"write": {"effect": "read", "schema_version": "1"}}

        def _tool_identity_fingerprint(self, tool):
            return "registered-tool-fingerprint"

        async def execute(self, input_data, context, private_context, stream_callback=None):
            return AgentResult(
                AgentStatus.NEEDS_HUMAN,
                {"kind": "tool_approval", "tool": "write", "arguments": {"value": 1}},
            )

    class FinalAgent:
        async def execute(self, input_data, context, private_context, stream_callback=None):
            values = input_data["task_results"]
            return AgentResult(AgentStatus.SUCCESS, f"{values['task-a']}:{values['task-b']}")

    runtime = AgentRuntime(None, max_iterations=10, session_id="session-pending")
    runtime.register_agent("planning", PlannedAgent())
    runtime.register_agent("agent_a", PendingAgent())
    runtime.register_agent("agent_b", StaticAgent("agent_b", "independent"))
    runtime.register_agent("task_llm", FinalAgent())
    runtime.initialize()
    dispatcher = AgentTaskDispatcher(
        runtime.agents,
        lambda: runtime.state.context,
        lambda: runtime.state.private_contexts,
        pending_executor=runtime._resume_task_pending,
    )
    runtime.orchestrator = MultiAgentOrchestrator(
        TaskDAGScheduler(pending_registry=runtime.task_pending_registry),
        dispatcher,
        TaskResultAggregator(dispatcher.load_output),
        planner=runtime.agents["planning"],
        context_provider=lambda: runtime.state.context,
        private_contexts_provider=lambda: runtime.state.private_contexts,
    )

    async def execute_pending(pending, data, approval_required=False):
        return "approved"

    runtime._execute_pending = execute_pending
    runtime.initialize_run(
        "run-pending",
        "complete the task",
        start_agent="planning",
        initial_context={
            "run_id": "run-pending",
            "session_id": "session-pending",
            "owner_id": "owner-pending",
            "client_id": "client-pending",
        },
    )

    waiting = asyncio.run(runtime.execute("complete the task"))
    pending_id = waiting.context["pending_human_tool"]["pending_id"]
    completed = asyncio.run(runtime.handle_decision(
        decision="approve",
        pending_id=pending_id,
        decision_id="decision-pending-1",
    ))

    assert waiting.status.value == "waiting_human"
    assert completed.status.value == "completed"
    assert completed.final_result == "approved:independent"


def test_dispatcher_restores_safe_task_outputs_from_run_storage():
    from clients.agents.context_storage import MemoryContextStorage

    storage = MemoryContextStorage()
    contexts = runtime_context()
    private_contexts = {}
    first = AgentTaskDispatcher(
        {"agent_a": StaticAgent("agent_a", "persisted result")},
        lambda: contexts,
        lambda: private_contexts,
        result_storage=storage,
    )
    outcome = asyncio.run(first.execute(task("task-a", "agent_a")))
    second = AgentTaskDispatcher(
        {"agent_a": StaticAgent("agent_a", "unused")},
        lambda: contexts,
        lambda: private_contexts,
        result_storage=storage,
    )

    restored = second.load_output(outcome.result_ref)

    assert restored.run_id == "run-1"
    assert restored.task_id == "task-a"
    assert restored.value == "persisted result"


def test_dispatcher_never_restores_task_outputs_after_sensitive_data_redaction():
    from clients.agents.context_storage import MemoryContextStorage

    class SensitiveAgent:
        async def execute(self, input_data, context, private_context, stream_callback=None):
            return AgentResult(AgentStatus.SUCCESS, {"api_key": "secret-value"})

    storage = MemoryContextStorage()
    contexts = runtime_context()
    dispatcher = AgentTaskDispatcher(
        {"agent_a": SensitiveAgent()},
        lambda: contexts,
        dict,
        result_storage=storage,
    )
    outcome = asyncio.run(dispatcher.execute(task("task-a", "agent_a")))
    restored = AgentTaskDispatcher(
        {"agent_a": SensitiveAgent()},
        lambda: contexts,
        dict,
        result_storage=storage,
    )

    try:
        restored.load_output(outcome.result_ref)
    except ValueError as error:
        assert "sensitive-data redaction" in str(error)
    else:
        raise AssertionError("redacted task output must not be restored as a valid result")


def test_tool_call_budget_is_shared_across_delegated_agents():
    from application.runtime.tool_call_budget import RunToolCallBudget
    from clients.agents.callable_tool_agent import CallableToolAgent

    budget = RunToolCallBudget(max_calls=2)

    assert CallableToolAgent._reserve_tool_call({"_tool_call_budget": budget})
    assert CallableToolAgent._reserve_tool_call({"_tool_call_budget": budget})
    assert not CallableToolAgent._reserve_tool_call({"_tool_call_budget": budget})
    assert budget.used == 2
    assert budget.remaining == 0


def test_agent_runtime_client_result_resumes_the_matching_task_and_finalizes():
    from datetime import datetime, timezone

    from application.runtime.agent_task_dispatcher import AgentTaskDispatcher
    from application.runtime.multi_agent_orchestrator import MultiAgentOrchestrator
    from application.runtime.task_dag_scheduler import TaskDAGScheduler
    from application.runtime.task_result_aggregator import TaskResultAggregator
    from clients.agents.agent_runtime import AgentRuntime

    class PlannedAgent:
        async def execute(self, input_data, context, private_context, stream_callback=None):
            tasks = []
            for task_id, agent_name in (("task-client", "agent_a"), ("task-independent", "agent_b")):
                tasks.append({
                    "task_id": task_id,
                    "run_id": "run-client",
                    "agent_name": agent_name,
                    "input": {
                        "task_id": task_id,
                        "description": task_id,
                        "agent_type": "llm",
                        "dependencies": [],
                    },
                    "dependencies": [],
                    "status": "pending",
                    "result_ref": None,
                    "error": None,
                    "retry_count": 0,
                    "priority": 0,
                    "timeout_seconds": 30,
                    "retry_policy": {"max_attempts": 1, "backoff_seconds": 0, "max_backoff_seconds": 60},
                    "resource_tags": [],
                    "input_schema": {"type": "object"},
                    "output_schema": {"type": "string"},
                    "model_id": None,
                    "created_at": datetime.now(timezone.utc).isoformat(),
                })
            context["current_plan"] = {"run_id": "run-client", "version": 1, "tasks": tasks}
            return AgentResult(AgentStatus.SUCCESS, {"planned": True})

    class ClientAgent:
        async def execute(self, input_data, context, private_context, stream_callback=None):
            result = context.get("last_client_execution")
            if result is None:
                return AgentResult(
                    AgentStatus.NEEDS_CLIENT_EXECUTION,
                    {
                        "kind": "client_execution_required",
                        "required_capability": "filesystem",
                        "tool": "read_file",
                        "description": "Read a local file",
                        "arguments": {"path": "example.txt"},
                    },
                )
            return AgentResult(AgentStatus.SUCCESS, result["data"])

    class FinalAgent:
        async def execute(self, input_data, context, private_context, stream_callback=None):
            values = input_data["task_results"]
            return AgentResult(AgentStatus.SUCCESS, f"{values['task-client']}:{values['task-independent']}")

    runtime = AgentRuntime(None, max_iterations=10, session_id="session-client")
    runtime.register_agent("planning", PlannedAgent())
    runtime.register_agent("agent_a", ClientAgent())
    runtime.register_agent("agent_b", StaticAgent("agent_b", "independent"))
    runtime.register_agent("task_llm", FinalAgent())
    runtime.initialize()
    dispatcher = AgentTaskDispatcher(
        runtime.agents,
        lambda: runtime.state.context,
        lambda: runtime.state.private_contexts,
        pending_executor=runtime._resume_task_pending,
        tool_call_budget=runtime.tool_call_budget,
    )
    runtime.orchestrator = MultiAgentOrchestrator(
        TaskDAGScheduler(pending_registry=runtime.task_pending_registry),
        dispatcher,
        TaskResultAggregator(dispatcher.load_output),
        planner=runtime.agents["planning"],
        context_provider=lambda: runtime.state.context,
        private_contexts_provider=lambda: runtime.state.private_contexts,
    )
    runtime.initialize_run(
        "run-client",
        "read a local file",
        start_agent="planning",
        initial_context={
            "run_id": "run-client",
            "session_id": "session-client",
            "owner_id": "owner-client",
            "client_id": "client-client",
            "client_capabilities": ["filesystem"],
            "authorized_capabilities": ["filesystem"],
        },
    )

    waiting = asyncio.run(runtime.execute("read a local file"))
    execution_id = waiting.context["pending_client_execution"]["execution_id"]
    completed = asyncio.run(runtime.handle_client_result(
        "file contents",
        success=True,
        execution_id=execution_id,
        session_id="session-client",
    ))

    assert waiting.status.value == "waiting_client"
    assert completed.status.value == "completed"
    assert completed.final_result == "file contents:independent"


def test_dispatcher_rejects_task_input_that_violates_its_schema():
    from dataclasses import replace

    dispatcher = AgentTaskDispatcher(
        {"agent_a": StaticAgent("agent_a", "result")},
        runtime_context,
        dict,
    )
    invalid = replace(
        task("task-a", "agent_a"),
        input_schema={
            "type": "object",
            "required": ["missing"],
            "properties": {"missing": {"type": "string"}},
        },
    )

    try:
        asyncio.run(dispatcher.execute(invalid))
    except ValueError as error:
        assert "missing required fields" in str(error)
    else:
        raise AssertionError("task input schema violations must be rejected")


def test_orchestrator_rejects_registered_agents_outside_server_delegation_allowlist():
    from clients.agents.planning_agent import PlanningAgent

    class Planner:
        async def execute(self, input_data, context, private_context, stream_callback=None):
            context["current_plan"] = {
                "run_id": "run-1",
                "version": 1,
                "tasks": [PlanningAgent._serialize_task(task("task-b", "agent_b"))],
            }
            return AgentResult(AgentStatus.SUCCESS, {})

    dispatcher = AgentTaskDispatcher(
        {
            "agent_a": StaticAgent("agent_a", "alpha"),
            "agent_b": StaticAgent("agent_b", "beta"),
        },
        runtime_context,
        dict,
    )
    orchestrator = MultiAgentOrchestrator(
        TaskDAGScheduler(),
        dispatcher,
        TaskResultAggregator(dispatcher.load_output),
        planner=Planner(),
        context_provider=runtime_context,
        private_contexts_provider=dict,
        allowed_agent_names={"agent_a"},
    )

    try:
        asyncio.run(orchestrator.create_plan("do the task"))
    except ValueError as error:
        assert "delegation allowlist" in str(error)
    else:
        raise AssertionError("registered Agents outside the allowlist must be rejected")


def test_agent_runtime_restores_pending_dag_and_completed_task_outputs_after_restart():
    from datetime import datetime, timezone

    from application.runtime.agent_task_dispatcher import AgentTaskDispatcher
    from application.runtime.multi_agent_orchestrator import MultiAgentOrchestrator
    from application.runtime.task_dag_scheduler import TaskDAGScheduler
    from application.runtime.task_result_aggregator import TaskResultAggregator
    from clients.agents.agent_runtime import AgentRuntime
    from clients.agents.context_storage import MemoryContextStorage
    from clients.agents.runtime_state import RuntimeState

    class PlannedAgent:
        async def execute(self, input_data, context, private_context, stream_callback=None):
            tasks = []
            for task_id, agent_name in (("task-a", "agent_a"), ("task-b", "agent_b")):
                tasks.append({
                    "task_id": task_id,
                    "run_id": "run-restore",
                    "agent_name": agent_name,
                    "input": {
                        "task_id": task_id,
                        "description": task_id,
                        "agent_type": "llm",
                        "dependencies": [],
                    },
                    "dependencies": [],
                    "status": "pending",
                    "result_ref": None,
                    "error": None,
                    "retry_count": 0,
                    "priority": 0,
                    "timeout_seconds": 30,
                    "retry_policy": {"max_attempts": 1, "backoff_seconds": 0, "max_backoff_seconds": 60},
                    "resource_tags": [],
                    "input_schema": {"type": "object"},
                    "output_schema": {"type": "string"},
                    "model_id": None,
                    "created_at": datetime.now(timezone.utc).isoformat(),
                })
            context["current_plan"] = {"run_id": "run-restore", "version": 1, "tasks": tasks}
            return AgentResult(AgentStatus.SUCCESS, {"planned": True})

    class PendingAgent:
        name = "agent_a"
        tools = {"write": {"effect": "read", "schema_version": "1"}}

        def _tool_identity_fingerprint(self, tool):
            return "registered-tool-fingerprint"

        async def execute(self, input_data, context, private_context, stream_callback=None):
            return AgentResult(
                AgentStatus.NEEDS_HUMAN,
                {"kind": "tool_approval", "tool": "write", "arguments": {"value": 1}},
            )

    class FinalAgent:
        async def execute(self, input_data, context, private_context, stream_callback=None):
            values = input_data["task_results"]
            return AgentResult(AgentStatus.SUCCESS, f"{values['task-a']}:{values['task-b']}")

    storage = MemoryContextStorage()

    def build_runtime():
        runtime = AgentRuntime(None, max_iterations=10, context_storage=storage, session_id="session-restore")
        runtime.register_agent("planning", PlannedAgent())
        runtime.register_agent("agent_a", PendingAgent())
        runtime.register_agent("agent_b", StaticAgent("agent_b", "independent"))
        runtime.register_agent("task_llm", FinalAgent())
        runtime.initialize()
        dispatcher = AgentTaskDispatcher(
            runtime.agents,
            lambda: runtime.state.context,
            lambda: runtime.state.private_contexts,
            pending_executor=runtime._resume_task_pending,
            result_storage=storage,
            tool_call_budget=runtime.tool_call_budget,
        )
        scheduler = TaskDAGScheduler(pending_registry=runtime.task_pending_registry)
        scheduler.set_state_persister(runtime._persist_task_dag)
        runtime.task_scheduler = scheduler
        runtime.task_dispatcher = dispatcher
        runtime.orchestrator = MultiAgentOrchestrator(
            scheduler,
            dispatcher,
            TaskResultAggregator(dispatcher.load_output),
            planner=runtime.agents["planning"],
            context_provider=lambda: runtime.state.context,
            private_contexts_provider=lambda: runtime.state.private_contexts,
        )
        async def execute_pending(pending, data, approval_required=False):
            return "approved"
        runtime._execute_pending = execute_pending
        return runtime

    first = build_runtime()
    first.initialize_run(
        "run-restore",
        "complete the task",
        start_agent="planning",
        initial_context={
            "run_id": "run-restore",
            "session_id": "session-restore",
            "owner_id": "owner-restore",
            "client_id": "client-restore",
        },
    )
    waiting = asyncio.run(first.execute("complete the task"))
    snapshot = storage.load("run-restore")

    restored = build_runtime()
    restored.state = RuntimeState.from_dict(snapshot)
    pending_id = restored.state.context["pending_human_tool"]["pending_id"]
    completed = asyncio.run(restored.handle_decision(
        decision="approve",
        pending_id=pending_id,
        decision_id="decision-after-restart",
    ))

    assert waiting.status.value == "waiting_human"
    assert completed.status.value == "completed"
    assert completed.final_result == "approved:independent"


def test_final_synthesis_retries_once_when_verification_requests_changes():
    from types import SimpleNamespace

    from clients.agents.agent_runtime import AgentRuntime

    class FinalAgent:
        def __init__(self):
            self.calls = 0

        async def execute(self, input_data, context, private_context, stream_callback=None):
            self.calls += 1
            if stream_callback is not None:
                await stream_callback(f"chunk-{self.calls}")
            return AgentResult(AgentStatus.SUCCESS, f"answer-{self.calls}")

    class VerificationAgent:
        def __init__(self):
            self.calls = 0

        async def execute(self, input_data, context, private_context, stream_callback=None):
            self.calls += 1
            if self.calls == 1:
                return AgentResult(AgentStatus.NEEDS_RETRY, None, "Retry: missing detail")
            context["verifications"] = [{
                "is_valid": True,
                "confidence": 0.95,
                "quality_score": 0.95,
                "issues": [],
                "needs_retry": False,
            }]
            return AgentResult(AgentStatus.SUCCESS, input_data, "Verified")

    runtime = AgentRuntime(None, max_iterations=10)
    final_agent = FinalAgent()
    verification_agent = VerificationAgent()
    runtime.register_agent("task_llm", final_agent)
    runtime.register_agent("verification", verification_agent)
    runtime.initialize()
    runtime.state.context["original_query"] = "answer the question"
    report = SimpleNamespace(
        outputs={"task-a": "source result"},
        optional_failures={"task-optional": "task_failed"},
    )

    chunks = []
    answer = asyncio.run(runtime._finalize_task_outputs(report, chunks.append))

    assert answer == "answer-2"
    assert chunks == ["chunk-2"]
    assert final_agent.calls == 2
    assert verification_agent.calls == 2
    assert runtime.state.context["task_verification"]["is_valid"] is True


def test_agent_runtime_enforces_persisted_run_deadline_before_planning():
    import time

    from application.runtime.agent_task_dispatcher import AgentTaskDispatcher
    from application.runtime.multi_agent_orchestrator import MultiAgentOrchestrator
    from application.runtime.task_dag_scheduler import TaskDAGScheduler
    from application.runtime.task_result_aggregator import TaskResultAggregator
    from clients.agents.agent_runtime import AgentRuntime

    class Planner:
        def __init__(self):
            self.calls = 0

        async def execute(self, input_data, context, private_context, stream_callback=None):
            self.calls += 1
            return AgentResult(AgentStatus.FAILURE, None, "unexpected")

    runtime = AgentRuntime(None, max_iterations=10)
    planner = Planner()
    runtime.register_agent("planning", planner)
    runtime.register_agent("task_llm", StaticAgent("task_llm", "unused"))
    runtime.initialize()
    dispatcher = AgentTaskDispatcher(runtime.agents, lambda: runtime.state.context, dict)
    runtime.orchestrator = MultiAgentOrchestrator(
        TaskDAGScheduler(),
        dispatcher,
        TaskResultAggregator(dispatcher.load_output),
        planner=planner,
        context_provider=lambda: runtime.state.context,
        private_contexts_provider=lambda: runtime.state.private_contexts,
    )
    runtime.initialize_run("run-expired", "do work", start_agent="planning")
    runtime.state.context["run_deadline_at"] = time.time() - 1

    result = asyncio.run(runtime.execute("do work"))

    assert result.status.value == "failed"
    assert result.error_message == "RunDeadlineExceeded"
    assert planner.calls == 0


def test_agent_runtime_cancel_marks_waiting_dag_tasks_and_pending_records_cancelled():
    import time
    from datetime import datetime, timezone

    from application.runtime.agent_task_dispatcher import AgentTaskDispatcher
    from application.runtime.multi_agent_orchestrator import MultiAgentOrchestrator
    from application.runtime.task_dag_scheduler import TaskDAGScheduler
    from application.runtime.task_result_aggregator import TaskResultAggregator
    from clients.agents.agent_runtime import AgentRuntime
    from clients.agents.runtime_state import RuntimeStatus
    from domain.runtime.task_dag import AgentTask, AgentTaskDAG, AgentTaskStatus

    runtime = AgentRuntime(None, max_iterations=10)
    runtime.register_agent("task_llm", StaticAgent("task_llm", "unused"))
    runtime.initialize()
    dispatcher = AgentTaskDispatcher(runtime.agents, lambda: runtime.state.context, dict)
    scheduler = TaskDAGScheduler(pending_registry=runtime.task_pending_registry)
    runtime.orchestrator = MultiAgentOrchestrator(
        scheduler,
        dispatcher,
        TaskResultAggregator(dispatcher.load_output),
    )
    now = datetime.now(timezone.utc)
    dag = AgentTaskDAG("run-cancel", (
        AgentTask(
            "task-a",
            "run-cancel",
            "task_llm",
            {"task_id": "task-a", "description": "wait", "agent_type": "llm"},
            status=AgentTaskStatus.WAITING_HUMAN,
            pending_id="pending-cancel",
            execution_subject="owner-cancel",
            created_at=now,
            started_at=now,
            input_schema={"type": "object"},
        ),
    ))
    asyncio.run(runtime.task_pending_registry.register(
        "run-cancel",
        "task-a",
        "task_llm",
        "pending-cancel",
        "owner-cancel",
        "tool_approval",
        {"tool": "write"},
        time.time() + 60,
    ))
    runtime.state.context.update({
        "run_id": "run-cancel",
        "task_dag": runtime._serialize_task_dag(dag),
    })
    runtime.state.status = RuntimeStatus.WAITING_HUMAN

    result = asyncio.run(runtime.cancel())
    pending = asyncio.run(runtime.task_pending_registry.get("pending-cancel"))
    restored_dag = runtime.orchestrator.restore_dag(result.context["task_dag"])

    assert result.status == RuntimeStatus.CANCELLED
    assert restored_dag.task_map["task-a"].status == AgentTaskStatus.CANCELLED
    assert pending.status == "cancelled"


def test_runtime_projects_every_concurrent_pending_task_without_arguments():
    import time

    from clients.agents.agent_runtime import AgentRuntime
    from clients.agents.runtime_state import RuntimeStatus

    runtime = AgentRuntime(None, max_iterations=10)
    runtime.state.context.update({
        "run_id": "run-many-pending",
        "session_id": "session-many-pending",
        "client_id": "client-many-pending",
        "owner_id": "owner-many-pending",
    })

    async def register():
        await runtime.task_pending_registry.register(
            "run-many-pending",
            "task-human-a",
            "task_mcp",
            "pending-human-a",
            "owner-many-pending",
            "tool_approval",
            {"tool": "write_file", "description": "Write a file", "arguments": {"path": "/private/file"}},
            time.time() + 60,
        )
        await runtime.task_pending_registry.register(
            "run-many-pending",
            "task-human-b",
            "task_skill",
            "pending-human-b",
            "owner-many-pending",
            "tool_approval",
            {"action": "publish", "description": "Publish a report"},
            time.time() + 60,
        )
        await runtime.task_pending_registry.register(
            "run-many-pending",
            "task-client",
            "task_mcp",
            "pending-client",
            "client-many-pending",
            "client_execution_required",
            {
                "client_id": "client-many-pending",
                "execution_id": "pending-client",
                "required_capability": "filesystem",
                "description": "Read a local file",
            },
            time.time() + 60,
        )

    asyncio.run(register())
    asyncio.run(runtime._project_task_pending())

    assert runtime.state.status == RuntimeStatus.WAITING_HUMAN
    assert len(runtime.state.context["pending_tasks"]) == 3
    assert runtime.state.context["pending_human_tool"]["pending_id"] == "pending-human-a"
    assert runtime.state.context["pending_client_execution"]["execution_id"] == "pending-client"
    assert "arguments" not in runtime.state.context["pending_tasks"][0]


def test_dispatcher_reuses_persisted_attempt_and_uses_new_reference_for_retry():
    from dataclasses import replace

    from clients.agents.context_storage import MemoryContextStorage

    class NeverAgent:
        def __init__(self):
            self.calls = 0

        async def execute(self, input_data, context, private_context, stream_callback=None):
            self.calls += 1
            return AgentResult(AgentStatus.SUCCESS, "unexpected")

    storage = MemoryContextStorage()
    first = AgentTaskDispatcher(
        {"agent_a": StaticAgent("agent_a", "attempt-zero")},
        runtime_context,
        dict,
        result_storage=storage,
    )
    original = task("task-a", "agent_a")
    first_outcome = asyncio.run(first.execute(original))
    never = NeverAgent()
    restored = AgentTaskDispatcher(
        {"agent_a": never},
        runtime_context,
        dict,
        result_storage=storage,
    )

    recovered_outcome = asyncio.run(restored.execute(original))
    retry_outcome = asyncio.run(restored.execute(replace(original, retry_count=1)))

    assert first_outcome.result_ref.endswith("?attempt=0")
    assert recovered_outcome.result_ref == first_outcome.result_ref
    assert retry_outcome.result_ref.endswith("?attempt=1")
    assert never.calls == 1


def test_runtime_factory_feature_flag_disables_orchestration_without_partial_setup(monkeypatch):
    from types import SimpleNamespace

    from clients.agents.runtime_factory import RuntimeFactory

    monkeypatch.setenv("AGENT_ORCHESTRATION_ENABLED", "false")
    runtime = SimpleNamespace()

    RuntimeFactory._setup_orchestrator(runtime)

    assert runtime.orchestrator is None
    assert runtime.task_scheduler is None
    assert runtime.task_dispatcher is None
    assert runtime.orchestration_mode == "single_agent_disabled"


def test_orchestrator_replans_unfinished_required_tasks_with_a_new_agent():
    from dataclasses import replace

    from clients.agents.planning_agent import PlanningAgent
    from domain.runtime.task_dag import TaskRetryPolicy

    class ReplanningPlanner:
        def __init__(self):
            self.calls = 0

        async def execute(self, input_data, context, private_context, stream_callback=None):
            self.calls += 1
            replacement = replace(
                task("replacement", "agent_b"),
                retry_policy=TaskRetryPolicy(max_attempts=1),
            )
            context["current_plan"] = {
                "run_id": "run-1",
                "version": context["plan_version"] + 1,
                "tasks": [PlanningAgent._serialize_task(replacement)],
            }
            return AgentResult(AgentStatus.SUCCESS, {"accepted": True})

    context = runtime_context()
    private_contexts = {}
    dispatcher = AgentTaskDispatcher(
        {
            "agent_a": StaticAgent("agent_a", "unused"),
            "agent_b": StaticAgent("agent_b", "replanned"),
        },
        lambda: context,
        lambda: private_contexts,
    )
    planner = ReplanningPlanner()
    orchestrator = MultiAgentOrchestrator(
        TaskDAGScheduler(),
        dispatcher,
        TaskResultAggregator(dispatcher.load_output, max_replans=1),
        planner=planner,
        context_provider=lambda: context,
        private_contexts_provider=lambda: private_contexts,
        allowed_agent_names={"agent_a", "agent_b"},
    )
    failed = replace(
        task("failed", "agent_a"),
        status=AgentTaskStatus.FAILED,
        error="agent_execution_failed",
        retry_count=2,
        retry_policy=TaskRetryPolicy(max_attempts=2),
    )

    result = asyncio.run(orchestrator.execute(
        AgentTaskDAG("run-1", (failed,)),
        lambda report: report.outputs["replan2-replacement"],
    ))

    assert planner.calls == 1
    assert result.aggregation.status == AggregationStatus.READY
    assert result.final_result.final_answer == "replanned"
    assert result.replan_history[0]["mode"] == "planner_replan"
    assert result.execution.dag.tasks[0].task_id == "replan2-replacement"
    assert orchestrator.state_snapshot("run-1")["phase"] == "completed"


def test_orchestration_state_rejects_invalid_lifecycle_transition():
    from application.runtime.multi_agent_orchestrator import OrchestrationPhase, OrchestrationState

    state = OrchestrationState("run-state")
    state.transition(OrchestrationPhase.PLANNING)
    state.transition(OrchestrationPhase.VALIDATING)

    try:
        state.transition(OrchestrationPhase.COMPLETED)
    except ValueError:
        pass
    else:
        raise AssertionError("validation cannot skip execution and finalization")


def test_runtime_marks_interrupted_claimed_write_as_uncertain_after_restart():
    from datetime import datetime, timezone

    from application.runtime.multi_agent_orchestrator import MultiAgentOrchestrator
    from application.runtime.task_pending import TaskPendingRegistry
    from clients.agents.agent_runtime import AgentRuntime
    from domain.runtime.task_dag import AgentTaskDAG, AgentTaskStatus

    async def create_snapshot():
        registry = TaskPendingRegistry()
        await registry.register(
            "run-1",
            "task-write",
            "task_mcp",
            "pending-write",
            "client-1",
            "tool_approval",
            {"effect": "write", "tool": "write_file", "session_id": "session-1"},
        )
        await registry.claim_decision(
            "run-1",
            "task-write",
            "task_mcp",
            "pending-write",
            "client-1",
            "approve",
            "decision-1",
        )
        return await registry.snapshot_run("run-1")

    snapshot = asyncio.run(create_snapshot())
    runtime = AgentRuntime(None, max_iterations=5)
    runtime.session_id = "session-1"
    now = datetime.now(timezone.utc)
    pending_task = AgentTask(
        "task-write",
        "run-1",
        "task_mcp",
        {"task_id": "task-write", "description": "write a file", "agent_type": "mcp", "effect": "write", "tool_name": "write_file"},
        status=AgentTaskStatus.WAITING_HUMAN,
        pending_id="pending-write",
        execution_subject="client-1",
        pending_kind="tool_approval",
        pending_payload={"effect": "write", "tool": "write_file"},
        created_at=now,
        started_at=now,
        input_schema={"type": "object"},
    )
    dag = AgentTaskDAG("run-1", (pending_task,))
    dispatcher = AgentTaskDispatcher(
        {"task_mcp": StaticAgent("task_mcp", "unused")},
        lambda: runtime.state.context,
        lambda: runtime.state.private_contexts,
    )
    scheduler = TaskDAGScheduler(pending_registry=runtime.task_pending_registry)
    runtime.task_dispatcher = dispatcher
    runtime.task_scheduler = scheduler
    runtime.orchestrator = MultiAgentOrchestrator(
        scheduler,
        dispatcher,
        TaskResultAggregator(dispatcher.load_output),
        allowed_agent_names={"task_mcp"},
    )
    runtime.state.status = RuntimeStatus.WAITING_HUMAN
    runtime.state.context.update({
        "run_id": "run-1",
        "task_dag": runtime._serialize_task_dag(dag),
        "task_pending_records": snapshot,
    })

    asyncio.run(runtime._restore_task_pending_registry())

    restored = runtime.orchestrator.restore_dag(runtime.state.context["task_dag"])
    assert runtime.state.status == RuntimeStatus.FAILED
    assert restored.tasks[0].status == AgentTaskStatus.FAILED
    assert restored.tasks[0].side_effect_state == "uncertain"


def test_agent_runtime_resumes_planning_after_user_clarification():
    from clients.agents.agent_runtime import AgentRuntime

    class ClarifyingPlanner:
        def __init__(self):
            self.calls = 0

        async def execute(self, input_data, context, private_context, stream_callback=None):
            self.calls += 1
            if self.calls == 1:
                return AgentResult(AgentStatus.NEEDS_HUMAN, {"question": "Which region should be used?"})
            return AgentResult(AgentStatus.COMPLETE, "final answer")

    runtime = AgentRuntime(None, max_iterations=5)
    runtime.session_id = "session-1"
    planner = ClarifyingPlanner()
    dispatcher = AgentTaskDispatcher(
        {
            "planning": planner,
            "task_llm": StaticAgent("task_llm", "unused"),
        },
        lambda: runtime.state.context,
        lambda: runtime.state.private_contexts,
    )
    scheduler = TaskDAGScheduler(pending_registry=runtime.task_pending_registry)
    runtime.task_dispatcher = dispatcher
    runtime.task_scheduler = scheduler
    runtime.orchestrator = MultiAgentOrchestrator(
        scheduler,
        dispatcher,
        TaskResultAggregator(dispatcher.load_output),
        planner=planner,
        context_provider=lambda: runtime.state.context,
        private_contexts_provider=lambda: runtime.state.private_contexts,
        allowed_agent_names={"task_llm"},
        cancel_event_provider=lambda: runtime._cancel_event,
    )
    runtime.state.status = RuntimeStatus.RUNNING
    runtime.state.context.update({
        "run_id": "run-clarification",
        "session_id": "session-1",
        "original_query": "Find the best provider",
        "planning_policy": {"allowed_agent_types": ["llm"]},
        "execution_mode": "multi_agent",
    })

    asyncio.run(runtime._run_loop("Find the best provider"))
    pending = runtime.state.context["pending_human_tool"]
    assert runtime.state.status == RuntimeStatus.WAITING_HUMAN
    assert pending["kind"] == "clarification_required"

    asyncio.run(runtime.handle_decision(
        approved=True,
        feedback="United States",
        pending_id=pending["pending_id"],
    ))

    assert planner.calls == 2
    assert runtime.state.status == RuntimeStatus.COMPLETED
    assert runtime.state.final_result == "final answer"
    assert "United States" in runtime.state.context["original_query"]
    assert runtime.state.context["orchestration_state"]["phase"] == "completed"


def test_planning_agent_returns_structured_clarification_instead_of_guessing():
    import json

    from clients.agents.planning_agent import PlanningAgent

    planner = object.__new__(PlanningAgent)
    result = planner._handle_response(
        {
            "response": json.dumps({
                "needs_clarification": True,
                "question": "Which region should be used?",
            }),
            "thought": "internal",
        },
        {"run_id": "run-1"},
    )

    assert result.status == AgentStatus.NEEDS_HUMAN
    assert result.data == {
        "kind": "clarification_required",
        "question": "Which region should be used?",
    }


def test_dispatcher_injects_only_verified_upstream_task_outputs():
    contexts = runtime_context()
    private_contexts = {}

    observed = {}

    class Consumer:
        name = "agent_b"

        async def execute(self, input_data, context, private_context, stream_callback=None):
            observed.update({
                "dependency_result_refs": context["dependency_result_refs"],
                "task_output_schema": context["task_output_schema"],
                "task_attempt": context["task_attempt"],
                "resolved_argument": input_data["arguments"]["file_id"],
                "input_bindings_removed": "input_bindings" not in input_data,
            })
            return AgentResult(
                AgentStatus.SUCCESS,
                context["dependency_results"]["task-a"],
            )

    dispatcher = AgentTaskDispatcher(
        {
            "agent_a": StaticAgent("agent_a", {"answer": "verified", "id": "file-123"}),
            "agent_b": Consumer(),
        },
        lambda: contexts,
        lambda: private_contexts,
    )
    upstream = asyncio.run(dispatcher.execute(task("task-a", "agent_a")))
    contexts["task_dag"] = {
        "run_id": "run-1",
        "tasks": [
            {
                "task_id": "task-a",
                "status": AgentTaskStatus.SUCCEEDED.value,
                "result_ref": upstream.result_ref,
            },
            {
                "task_id": "task-b",
                "status": AgentTaskStatus.RUNNING.value,
                "result_ref": None,
            },
        ],
    }

    from dataclasses import replace

    downstream_task = task("task-b", "agent_b", ("task-a",))
    downstream_task = replace(
        downstream_task,
        input={
            **dict(downstream_task.input),
            "arguments": {"file_id": None},
            "input_bindings": [{
                "target": "arguments.file_id",
                "source_task_id": "task-a",
                "source_path": "/id",
            }],
        },
    )
    asyncio.run(dispatcher.execute(task("task-a", "agent_a")))
    downstream = asyncio.run(dispatcher.execute(downstream_task))

    assert dispatcher.load_output(downstream.result_ref).value == {"answer": "verified", "id": "file-123"}
    assert observed["dependency_result_refs"] == {"task-a": upstream.result_ref}
    assert observed["task_output_schema"] == {"type": "string"}
    assert observed["task_attempt"] == 1
    assert observed["resolved_argument"] == "file-123"
    assert observed["input_bindings_removed"] is True


def test_runtime_defaults_to_planner_when_orchestration_is_available():
    from clients.agents.agent_runtime import AgentRuntime

    runtime = AgentRuntime(None, max_iterations=5)
    runtime.orchestrator = object()

    async def stop(current_input, stream_callback=None):
        return runtime.state

    runtime._run_loop = stop
    result = asyncio.run(runtime.execute("decompose this request"))

    assert result.current_agent == "planning"


def test_runtime_keeps_qa_default_when_orchestration_is_unavailable():
    from clients.agents.agent_runtime import AgentRuntime

    runtime = AgentRuntime(None, max_iterations=5)

    async def stop(current_input, stream_callback=None):
        return runtime.state

    runtime._run_loop = stop
    result = asyncio.run(runtime.execute("answer directly"))

    assert result.current_agent == "qa"


def test_agent_runtime_restores_both_run_budgets_from_persisted_context():
    from application.runtime.llm_budget import LLMCallBudget
    from clients.agents.agent_runtime import AgentRuntime

    class Counter:
        def count_messages(self, messages, model_id=None):
            return 1

        def count_text(self, value, model_id=None):
            return 1

    original = AgentRuntime(None)
    original.state.context["run_id"] = "run-budget"
    original._run_prepared = True
    original.llm_budget = LLMCallBudget(Counter(), max_requests=3, max_total_tokens=100)
    original.llm_budget.restore_usage({
        "requests": 2,
        "used_tokens": 20,
        "reserved_tokens": 0,
        "estimated_cost": 0,
        "reserved_cost": 0,
        "unpriced_calls": 0,
    })
    original.tool_call_budget.reserve()
    original._persist_budget_usage()
    snapshot = dict(original.state.context)

    restored = AgentRuntime(None)
    restored.state.context.update(snapshot)
    restored.llm_budget = LLMCallBudget(Counter(), max_requests=3, max_total_tokens=100)
    restored._restore_run_budgets()

    assert restored.llm_budget.usage_snapshot()["requests"] == 2
    assert restored.llm_budget.usage_snapshot()["used_tokens"] == 20
    assert restored.tool_call_budget.used == 1


def test_runtime_recovers_pending_record_created_before_dag_checkpoint():
    from datetime import datetime, timezone

    from application.runtime.multi_agent_orchestrator import MultiAgentOrchestrator
    from application.runtime.task_pending import TaskPendingRegistry
    from clients.agents.agent_runtime import AgentRuntime

    async def create_snapshot():
        registry = TaskPendingRegistry()
        await registry.register(
            "run-orphan-pending",
            "task-a",
            "task_mcp",
            "pending-a",
            "owner-a",
            "tool_approval",
            {"tool": "write_file", "effect": "write"},
        )
        return await registry.snapshot_run("run-orphan-pending")

    snapshot = asyncio.run(create_snapshot())
    runtime = AgentRuntime(None, max_iterations=5)
    runtime.session_id = "session-a"
    dispatcher = AgentTaskDispatcher(
        {"task_mcp": StaticAgent("task_mcp", "unused")},
        lambda: runtime.state.context,
        lambda: runtime.state.private_contexts,
    )
    scheduler = TaskDAGScheduler(pending_registry=runtime.task_pending_registry)
    runtime.task_dispatcher = dispatcher
    runtime.task_scheduler = scheduler
    runtime.orchestrator = MultiAgentOrchestrator(
        scheduler,
        dispatcher,
        TaskResultAggregator(dispatcher.load_output),
        allowed_agent_names={"task_mcp"},
    )
    now = datetime.now(timezone.utc)
    dag = AgentTaskDAG("run-orphan-pending", (
        AgentTask(
            "task-a",
            "run-orphan-pending",
            "task_mcp",
            {"task_id": "task-a", "description": "write a file", "agent_type": "mcp", "effect": "write"},
            status=AgentTaskStatus.RUNNING,
            created_at=now,
            started_at=now,
            input_schema={"type": "object"},
        ),
    ))
    runtime.state.context.update({
        "run_id": "run-orphan-pending",
        "task_dag": runtime._serialize_task_dag(dag),
        "task_pending_records": snapshot,
    })

    asyncio.run(runtime._restore_task_pending_registry())

    restored = runtime.orchestrator.restore_dag(runtime.state.context["task_dag"])
    assert restored.tasks[0].status == AgentTaskStatus.WAITING_HUMAN
    assert restored.tasks[0].pending_id == "pending-a"
    assert runtime.state.status == RuntimeStatus.WAITING_HUMAN


def test_runtime_marks_uncheckpointed_running_write_uncertain_after_restart():
    from datetime import datetime, timezone

    from application.runtime.multi_agent_orchestrator import MultiAgentOrchestrator
    from clients.agents.agent_runtime import AgentRuntime

    runtime = AgentRuntime(None, max_iterations=5)
    dispatcher = AgentTaskDispatcher(
        {"task_mcp": StaticAgent("task_mcp", "unused")},
        lambda: runtime.state.context,
        lambda: runtime.state.private_contexts,
    )
    scheduler = TaskDAGScheduler(pending_registry=runtime.task_pending_registry)
    runtime.task_dispatcher = dispatcher
    runtime.task_scheduler = scheduler
    runtime.orchestrator = MultiAgentOrchestrator(
        scheduler,
        dispatcher,
        TaskResultAggregator(dispatcher.load_output),
        allowed_agent_names={"task_mcp"},
    )
    now = datetime.now(timezone.utc)
    dag = AgentTaskDAG("run-interrupted-write", (
        AgentTask(
            "task-a",
            "run-interrupted-write",
            "task_mcp",
            {"task_id": "task-a", "description": "write a file", "agent_type": "mcp", "effect": "non_idempotent_write"},
            status=AgentTaskStatus.RUNNING,
            created_at=now,
            started_at=now,
            input_schema={"type": "object"},
        ),
    ))
    runtime.state.context.update({
        "run_id": "run-interrupted-write",
        "task_dag": runtime._serialize_task_dag(dag),
    })

    asyncio.run(runtime._restore_task_pending_registry())

    restored = runtime.orchestrator.restore_dag(runtime.state.context["task_dag"])
    assert restored.tasks[0].status == AgentTaskStatus.FAILED
    assert restored.tasks[0].side_effect_state == "uncertain"


def test_scheduler_persists_pending_registry_before_committing_waiting_task():
    registry = TaskPendingRegistry()
    dispatcher = AgentTaskDispatcher(
        {"agent_a": WaitingAgent()},
        runtime_context,
        lambda: {},
    )
    scheduler = TaskDAGScheduler(pending_registry=registry)
    checkpoints = []

    async def persist_pending(run_id):
        records = await registry.snapshot_run(run_id)
        checkpoints.append(records)
        return True

    scheduler.set_pending_persister(persist_pending)
    result = asyncio.run(scheduler.execute(
        AgentTaskDAG("run-1", (task("task-a", "agent_a"),)),
        dispatcher.execute,
    ))

    assert result.dag.task_map["task-a"].status == AgentTaskStatus.WAITING_HUMAN
    assert len(checkpoints) == 1
    assert checkpoints[0][0]["pending_id"] == result.dag.task_map["task-a"].pending_id


def test_orchestration_lifecycle_covers_dispatch_resume_aggregation_and_verification():
    from application.runtime.multi_agent_orchestrator import OrchestrationPhase, OrchestrationState

    state = OrchestrationState("run-lifecycle")
    for phase in (
        OrchestrationPhase.PLANNING,
        OrchestrationPhase.VALIDATING,
        OrchestrationPhase.DISPATCHING,
        OrchestrationPhase.EXECUTING,
        OrchestrationPhase.WAITING,
        OrchestrationPhase.RESUMING,
        OrchestrationPhase.DISPATCHING,
        OrchestrationPhase.EXECUTING,
        OrchestrationPhase.AGGREGATING,
        OrchestrationPhase.FINALIZING,
        OrchestrationPhase.VERIFYING,
        OrchestrationPhase.COMPLETED,
    ):
        state.transition(phase)

    assert state.phase == OrchestrationPhase.COMPLETED


def test_single_agent_fallback_completes_orchestration_lifecycle():
    from application.runtime.multi_agent_orchestrator import MultiAgentOrchestrator, OrchestrationPhase
    from clients.agents.agent_runtime import AgentRuntime

    runtime = AgentRuntime(None)
    dispatcher = AgentTaskDispatcher({}, lambda: runtime.state.context, lambda: {})
    scheduler = TaskDAGScheduler()
    runtime.orchestrator = MultiAgentOrchestrator(
        scheduler,
        dispatcher,
        TaskResultAggregator(dispatcher.load_output),
        allowed_agent_names={"task_llm"},
    )
    runtime.state.context.update({
        "run_id": "run-fallback",
        "execution_mode": "single_agent_fallback",
    })
    runtime.orchestrator._set_phase("run-fallback", OrchestrationPhase.PLANNING)
    runtime.orchestrator._set_phase("run-fallback", OrchestrationPhase.VALIDATING)
    runtime.orchestrator.mark_single_agent_fallback("run-fallback")

    asyncio.run(runtime._process_result(AgentResult(AgentStatus.COMPLETE, "done")))

    assert runtime.state.status == RuntimeStatus.COMPLETED
    assert runtime.state.context["orchestration_state"]["phase"] == "completed"


def test_agent_runtime_executes_planned_dependency_chain_and_commits_one_final_result():
    from clients.agents.agent_runtime import AgentRuntime

    class Planner:
        name = "planning"

        async def execute(self, input_data, context, private_context, stream_callback=None):
            context["current_plan"] = {
                "plan_id": "plan-e2e",
                "run_id": context["run_id"],
                "version": 1,
                "tasks": [
                    {
                        "task_id": "task-a",
                        "run_id": context["run_id"],
                        "agent_name": "task_llm",
                        "input": {
                            "task_id": "task-a",
                            "description": "Resolve the file identifier",
                            "agent_type": "llm",
                            "dependencies": [],
                        },
                        "dependencies": [],
                        "input_schema": {"type": "object"},
                        "output_schema": {"type": "object", "required": ["id"]},
                    },
                    {
                        "task_id": "task-b",
                        "run_id": context["run_id"],
                        "agent_name": "task_rag",
                        "input": {
                            "task_id": "task-b",
                            "description": "Use the resolved file identifier",
                            "agent_type": "rag",
                            "dependencies": ["task-a"],
                            "arguments": {"file_id": None},
                            "input_bindings": [{
                                "target": "arguments.file_id",
                                "source_task_id": "task-a",
                                "source_path": "/id",
                            }],
                        },
                        "dependencies": ["task-a"],
                        "input_schema": {"type": "object"},
                        "output_schema": {"type": "object", "required": ["result"]},
                    },
                ],
            }
            return AgentResult(AgentStatus.SUCCESS, {"plan_id": "plan-e2e"})

    class FileResolver:
        name = "task_llm"

        async def execute(self, input_data, context, private_context, stream_callback=None):
            return AgentResult(AgentStatus.SUCCESS, {"id": "file-123"})

    class FileConsumer:
        name = "task_rag"

        async def execute(self, input_data, context, private_context, stream_callback=None):
            return AgentResult(AgentStatus.SUCCESS, {"result": input_data["arguments"]["file_id"]})

    agents = {
        "planning": Planner(),
        "task_llm": FileResolver(),
        "task_rag": FileConsumer(),
    }
    runtime = AgentRuntime(agents, max_iterations=8)
    scheduler = TaskDAGScheduler(pending_registry=runtime.task_pending_registry)

    async def persist_dag(dag):
        runtime.state.context["task_dag"] = runtime._serialize_task_dag(dag)
        return True

    async def persist_pending(run_id):
        runtime.state.context["task_pending_records"] = await runtime.task_pending_registry.snapshot_run(run_id)
        return True

    scheduler.set_state_persister(persist_dag)
    scheduler.set_pending_persister(persist_pending)
    dispatcher = AgentTaskDispatcher(
        agents,
        lambda: runtime.state.context,
        lambda: runtime.state.private_contexts,
        result_storage=runtime.context_storage,
    )
    runtime.task_scheduler = scheduler
    runtime.task_dispatcher = dispatcher
    runtime.orchestrator = MultiAgentOrchestrator(
        scheduler,
        dispatcher,
        TaskResultAggregator(dispatcher.load_output, max_replans=0),
        planner=agents["planning"],
        context_provider=lambda: runtime.state.context,
        private_contexts_provider=lambda: runtime.state.private_contexts,
        allowed_agent_names={"task_llm", "task_rag"},
        cancel_event_provider=lambda: runtime._cancel_event,
    )

    async def finalize(report):
        return f"Final result: {report.outputs['task-b'].value['result']}"

    runtime._finalize_task_outputs = finalize
    state = asyncio.run(runtime.execute("Find the relevant file and use it"))

    assert state.status == RuntimeStatus.COMPLETED
    assert state.final_result == "Final result: file-123"
    assert state.context["execution_mode"] == "multi_agent"
    assert state.context["orchestration_state"]["phase"] == "completed"
    assert len(state.context["task_dag"]["tasks"]) == 2


def test_runtime_factory_enforces_server_configured_delegation_allowlist(monkeypatch):
    from types import SimpleNamespace

    from application.runtime.tool_call_budget import RunToolCallBudget
    from clients.agents.runtime_factory import RuntimeFactory

    runtime = SimpleNamespace(
        agents={
            "planning": StaticAgent("planning", "unused"),
            "task_llm": StaticAgent("task_llm", "unused"),
            "task_rag": StaticAgent("task_rag", "unused"),
        },
        state=SimpleNamespace(context=runtime_context(), private_contexts={}),
        task_pending_registry=TaskPendingRegistry(),
        task_observability=None,
        context_storage=None,
        tool_call_budget=RunToolCallBudget(max_calls=10),
        _resume_task_pending=lambda *args: None,
        _persist_task_dag=lambda dag: None,
        _persist_task_pending_records=lambda run_id: True,
        _cancel_event=asyncio.Event(),
        session_id="session-1",
    )
    monkeypatch.setenv("AGENT_ORCHESTRATION_ALLOWED_AGENT_TYPES", "rag")

    RuntimeFactory._setup_orchestrator(runtime)

    assert runtime.orchestrator._allowed_agent_names == {"task_rag"}
    assert runtime.state.context["planning_policy"]["allowed_agent_types"] == ["rag"]


def test_orchestrator_keeps_sequential_tasks_when_they_share_one_agent():
    dag = AgentTaskDAG("run-serial", (
        task("task-a", "task_llm"),
        task("task-b", "task_llm", ("task-a",)),
    ))

    decision = MultiAgentOrchestrator.delegation_decision(dag)

    assert decision == {
        "execution_mode": "multi_agent",
        "reason_code": "same_agent_tasks_serialized",
    }


def test_orchestrator_selects_multi_agent_for_distinct_registered_agents():
    dag = AgentTaskDAG("run-parallel", (
        task("task-a", "task_llm"),
        task("task-b", "task_rag"),
    ))

    decision = MultiAgentOrchestrator.delegation_decision(dag)

    assert decision == {
        "execution_mode": "multi_agent",
        "reason_code": "multi_agent_task_graph",
    }


def test_direct_agent_steps_receive_the_same_run_tool_budget():
    from clients.agents.agent_runtime import AgentRuntime

    class BudgetAwareAgent:
        name = "qa"

        async def execute(self, input_data, context, private_context, stream_callback=None):
            assert context["_tool_call_budget"].reserve()
            return AgentResult(AgentStatus.COMPLETE, "done")

    runtime = AgentRuntime({"qa": BudgetAwareAgent()})
    runtime.state.context["run_id"] = "run-direct-budget"
    runtime.state.current_agent = "qa"

    asyncio.run(runtime._step_agent(
        runtime.agents["qa"],
        "goal",
        None,
    ))

    assert runtime.tool_call_budget.used == 1
    assert "_tool_call_budget" not in runtime.state.context


def test_dispatcher_forwards_child_agent_stream_chunks():
    chunks = []

    class StreamingAgent:
        async def execute(self, input_data, context, private_context, stream_callback=None):
            await stream_callback("child-agent-output")
            return AgentResult(AgentStatus.SUCCESS, "complete")

    async def run():
        dispatcher = AgentTaskDispatcher(
            {"agent_a": StreamingAgent()},
            runtime_context,
            lambda: {},
        )
        dispatcher.set_stream_callback(chunks.append)
        outcome = await dispatcher.execute(task("streaming", "agent_a"))
        assert outcome.status == AgentTaskStatus.SUCCEEDED

    asyncio.run(run())
    assert chunks == ["child-agent-output"]


def test_pending_resumes_are_serialized_across_different_agents():
    from types import SimpleNamespace

    active = 0
    peak = 0

    async def pending_executor(item, pending, decision, result):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.01)
        active -= 1
        return TaskExecutionOutcome(AgentTaskStatus.SUCCEEDED, result_ref=f"result://{item.task_id}")

    dispatcher = AgentTaskDispatcher(
        {"agent_a": StaticAgent("agent_a", "a"), "agent_b": StaticAgent("agent_b", "b")},
        runtime_context,
        lambda: {},
        pending_executor=pending_executor,
    )

    async def run():
        await asyncio.gather(
            dispatcher.resume(task("a", "agent_a"), SimpleNamespace(kind="operation_approval"), "approve", {}),
            dispatcher.resume(task("b", "agent_b"), SimpleNamespace(kind="operation_approval"), "approve", {}),
        )

    asyncio.run(run())
    assert peak == 1


def test_pending_projection_keeps_run_active_when_independent_tasks_are_ready():
    from clients.agents.agent_runtime import AgentRuntime

    runtime = AgentRuntime(None)
    runtime.register_agent("agent_a", StaticAgent("agent_a", "ok"))
    runtime.initialize()
    runtime.state.context.update({
        "run_id": "run-projection",
        "session_id": "session-projection",
        "task_dag": {
            "run_id": "run-projection",
            "tasks": [
                {
                    "task_id": "waiting",
                    "agent_name": "agent_a",
                    "status": "waiting_human",
                    "dependencies": [],
                    "pending_id": "pending-waiting",
                },
                {
                    "task_id": "ready",
                    "agent_name": "agent_a",
                    "status": "pending",
                    "dependencies": [],
                },
            ],
        },
    })

    async def run():
        await runtime.task_pending_registry.register(
            "run-projection",
            "waiting",
            "agent_a",
            "pending-waiting",
            "owner-projection",
            "operation_approval",
            {"session_id": "session-projection", "owner_id": "owner-projection"},
        )
        await runtime._project_task_pending()

    asyncio.run(run())
    assert runtime.state.status == RuntimeStatus.RUNNING


def test_pending_projection_waits_when_only_blocked_dependents_remain():
    from clients.agents.agent_runtime import AgentRuntime

    runtime = AgentRuntime(None)
    runtime.register_agent("agent_a", StaticAgent("agent_a", "ok"))
    runtime.initialize()
    runtime.state.context.update({
        "run_id": "run-blocked-projection",
        "session_id": "session-projection",
        "task_dag": {
            "run_id": "run-blocked-projection",
            "tasks": [
                {
                    "task_id": "waiting",
                    "agent_name": "agent_a",
                    "status": "waiting_human",
                    "dependencies": [],
                    "pending_id": "pending-waiting",
                },
                {
                    "task_id": "blocked",
                    "agent_name": "agent_a",
                    "status": "pending",
                    "dependencies": ["waiting"],
                },
            ],
        },
    })

    async def run():
        await runtime.task_pending_registry.register(
            "run-blocked-projection",
            "waiting",
            "agent_a",
            "pending-waiting",
            "owner-projection",
            "operation_approval",
            {"session_id": "session-projection", "owner_id": "owner-projection"},
        )
        await runtime._project_task_pending()

    asyncio.run(run())
    assert runtime.state.status == RuntimeStatus.WAITING_HUMAN


def test_replanning_rejects_replay_of_completed_side_effect_operations():
    from dataclasses import replace

    completed = replace(
        task("completed", "agent_a"),
        input={
            "effect": "non_idempotent_write",
            "tool_name": "create_record",
            "arguments": {"name": "record"},
        },
        status=AgentTaskStatus.SUCCEEDED,
        result_ref="result://completed",
        side_effect_state="committed",
    )
    duplicate = replace(
        task("replacement", "agent_a"),
        input={
            "effect": "non_idempotent_write",
            "tool_name": "create_record",
            "arguments": {"name": "record"},
        },
    )
    distinct = replace(
        duplicate,
        input={
            "effect": "non_idempotent_write",
            "tool_name": "create_record",
            "arguments": {"name": "different"},
        },
    )

    try:
        MultiAgentOrchestrator._assert_no_completed_side_effect_replay([completed], [duplicate])
    except ValueError as error:
        assert "repeats a completed side-effect" in str(error)
    else:
        raise AssertionError("replanning must not repeat a completed side effect")

    MultiAgentOrchestrator._assert_no_completed_side_effect_replay([completed], [distinct])


def test_dispatcher_revalidates_schema_after_dependency_bindings():
    from dataclasses import replace

    contexts = runtime_context()
    dispatcher = AgentTaskDispatcher(
        {"agent_a": StaticAgent("agent_a", {"value": 1}), "agent_b": StaticAgent("agent_b", "unused")},
        lambda: contexts,
        lambda: {},
    )
    upstream = asyncio.run(dispatcher.execute(task("source", "agent_a")))
    contexts["task_dag"] = {
        "run_id": "run-1",
        "tasks": [{
            "task_id": "source",
            "status": AgentTaskStatus.SUCCEEDED.value,
            "result_ref": upstream.result_ref,
        }],
    }
    downstream = replace(
        task("consumer", "agent_b", ("source",)),
        input={
            "description": "consume upstream value",
            "arguments": {"value": "placeholder"},
            "input_bindings": [{
                "target": "arguments.value",
                "source_task_id": "source",
                "source_path": "/value",
            }],
        },
        input_schema={
            "type": "object",
            "properties": {
                "description": {"type": "string"},
                "arguments": {
                    "type": "object",
                    "properties": {"value": {"type": "string"}},
                    "required": ["value"],
                },
            },
            "required": ["arguments"],
        },
    )

    try:
        asyncio.run(dispatcher.execute(downstream))
    except ValueError as error:
        assert "schema" in str(error).lower()
    else:
        raise AssertionError("dependency binding must not bypass task input schema validation")


def test_dispatcher_rejects_registered_agents_outside_run_allowlist():
    dispatcher = AgentTaskDispatcher(
        {
            "agent_a": StaticAgent("agent_a", "allowed"),
            "agent_b": StaticAgent("agent_b", "blocked"),
        },
        runtime_context,
        lambda: {},
        allowed_agent_names={"agent_a"},
    )

    async def run():
        try:
            await dispatcher.execute(task("blocked", "agent_b"))
        except PermissionError as error:
            assert "allowlist" in str(error)
        else:
            raise AssertionError("registered Agents outside the Run allowlist must be rejected")

    asyncio.run(run())


def test_planner_provider_failure_falls_back_to_single_agent():
    from clients.agents.agent_runtime import AgentRuntime

    class Planner:
        name = "planning"

        async def execute(self, input_data, context, private_context, stream_callback=None):
            return AgentResult(AgentStatus.FAILURE, None, "PlanningError: provider_unavailable")

    class QAAgent:
        name = "qa"

        async def execute(self, input_data, context, private_context, stream_callback=None):
            return AgentResult(AgentStatus.COMPLETE, "single-agent fallback answer")

    runtime = AgentRuntime(None, max_iterations=5)
    runtime.register_agent("planning", Planner())
    runtime.register_agent("qa", QAAgent())
    runtime.register_agent("task_llm", StaticAgent("task_llm", "unused"))
    runtime.initialize()
    dispatcher = AgentTaskDispatcher(
        {"task_llm": runtime.agents["task_llm"]},
        lambda: runtime.state.context,
        lambda: runtime.state.private_contexts,
        allowed_agent_names={"task_llm"},
    )
    runtime.task_dispatcher = dispatcher
    runtime.orchestrator = MultiAgentOrchestrator(
        TaskDAGScheduler(),
        dispatcher,
        TaskResultAggregator(dispatcher.load_output),
        planner=runtime.agents["planning"],
        context_provider=lambda: runtime.state.context,
        private_contexts_provider=lambda: runtime.state.private_contexts,
        allowed_agent_names={"task_llm"},
    )

    result = asyncio.run(runtime.execute(
        "answer this",
        initial_context={"run_id": "run-fallback", "session_id": "session-fallback"},
    ))

    assert result.status == RuntimeStatus.COMPLETED
    assert result.final_result == "single-agent fallback answer"
    assert result.context["execution_mode"] == "single_agent_fallback"
    assert result.context["orchestration_state"]["phase"] == "completed"


def test_planner_schema_or_permission_failures_never_fall_back():
    from clients.agents.agent_runtime import AgentRuntime

    class Planner:
        name = "planning"

        async def execute(self, input_data, context, private_context, stream_callback=None):
            return AgentResult(AgentStatus.FAILURE, None, "InvalidPlan: schema validation failed")

    class QAAgent:
        name = "qa"
        calls = 0

        async def execute(self, input_data, context, private_context, stream_callback=None):
            self.calls += 1
            return AgentResult(AgentStatus.COMPLETE, "must not run")

    runtime = AgentRuntime(None, max_iterations=5)
    qa = QAAgent()
    runtime.register_agent("planning", Planner())
    runtime.register_agent("qa", qa)
    runtime.register_agent("task_llm", StaticAgent("task_llm", "unused"))
    runtime.initialize()
    dispatcher = AgentTaskDispatcher(
        {"task_llm": runtime.agents["task_llm"]},
        lambda: runtime.state.context,
        lambda: runtime.state.private_contexts,
        allowed_agent_names={"task_llm"},
    )
    runtime.task_dispatcher = dispatcher
    runtime.orchestrator = MultiAgentOrchestrator(
        TaskDAGScheduler(),
        dispatcher,
        TaskResultAggregator(dispatcher.load_output),
        planner=runtime.agents["planning"],
        context_provider=lambda: runtime.state.context,
        private_contexts_provider=lambda: runtime.state.private_contexts,
        allowed_agent_names={"task_llm"},
    )

    result = asyncio.run(runtime.execute(
        "answer this",
        initial_context={"run_id": "run-no-fallback", "session_id": "session-no-fallback"},
    ))

    assert result.status == RuntimeStatus.FAILED
    assert qa.calls == 0


def test_runtime_falls_back_to_qa_when_planner_is_not_registered():
    from clients.agents.agent_runtime import AgentRuntime

    class QAAgent:
        name = "qa"

        async def execute(self, input_data, context, private_context, stream_callback=None):
            return AgentResult(AgentStatus.COMPLETE, "qa fallback")

    runtime = AgentRuntime(None, max_iterations=5)
    runtime.register_agent("qa", QAAgent())
    runtime.initialize()

    result = asyncio.run(runtime.execute(
        "answer this",
        start_agent="planning",
        initial_context={"run_id": "run-no-planner", "session_id": "session-no-planner"},
    ))

    assert result.status == RuntimeStatus.COMPLETED
    assert result.final_result == "qa fallback"
    assert result.context["execution_mode"] == "single_agent_fallback"
    assert result.current_agent == "qa"
