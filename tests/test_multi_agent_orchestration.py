import asyncio

from application.runtime.agent_task_dispatcher import AgentTaskDispatcher
from application.runtime.multi_agent_orchestrator import MultiAgentOrchestrator
from application.runtime.task_dag_scheduler import TaskDAGScheduler
from application.runtime.task_result_aggregator import AggregationStatus, TaskResultAggregator
from application.runtime.task_pending import TaskPendingRegistry
from clients.agents.agent_base import AgentResult, AgentStatus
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

    runtime = SimpleNamespace(
        agents={"agent_a": StaticAgent("agent_a", "result")},
        state=SimpleNamespace(context=runtime_context(), private_contexts={}),
        task_pending_registry=TaskPendingRegistry(),
        task_observability=None,
        session_id="session-1",
    )

    RuntimeFactory._setup_orchestrator(runtime)

    assert isinstance(runtime.task_scheduler, TaskDAGScheduler)
    assert runtime.task_dispatcher is not None
    assert isinstance(runtime.orchestrator, MultiAgentOrchestrator)
