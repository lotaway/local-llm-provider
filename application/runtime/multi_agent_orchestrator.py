import asyncio
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from enum import Enum
from types import MappingProxyType
from typing import Any, Callable, ClassVar, Mapping

from application.runtime.task_dag_scheduler import TaskDAGScheduler, TaskDAGExecution
from application.runtime.task_result_aggregator import (
    AggregationReport,
    AggregationStatus,
    RunFinalResult,
    TaskResultAggregator,
)
from clients.agents.agent_base import AgentStatus
from domain.runtime.task_dag import AgentTask, AgentTaskDAG, AgentTaskStatus, TaskRetryPolicy


class OrchestrationPhase(str, Enum):
    CREATED = "created"
    PLANNING = "planning"
    VALIDATING = "validating"
    SINGLE_AGENT_FALLBACK = "single_agent_fallback"
    EXECUTING = "executing"
    WAITING = "waiting"
    AGGREGATING = "aggregating"
    REPLANNING = "replanning"
    FINALIZING = "finalizing"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass(frozen=True, slots=True)
class OrchestrationRequest:
    run_id: str
    session_id: str
    original_query: str
    context_snapshot: Any = None
    available_agents: tuple[Mapping[str, Any], ...] = ()
    execution_policy: Mapping[str, Any] = field(default_factory=dict)
    llm_budget: Any = None
    cancel_event: Any = None

    def __post_init__(self):
        if not isinstance(self.run_id, str) or not self.run_id.strip():
            raise ValueError("orchestration request run_id is required")
        if not isinstance(self.original_query, str) or not self.original_query.strip():
            raise ValueError("orchestration request query is required")
        object.__setattr__(self, "available_agents", tuple(
            MappingProxyType(dict(item)) for item in self.available_agents
        ))
        object.__setattr__(self, "execution_policy", MappingProxyType(dict(self.execution_policy)))


@dataclass(slots=True)
class OrchestrationState:
    run_id: str
    phase: OrchestrationPhase = OrchestrationPhase.CREATED
    plan_version: int = 1
    replan_count: int = 0
    error_code: str | None = None
    updated_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    _TRANSITIONS: ClassVar[dict] = {
        OrchestrationPhase.CREATED: {OrchestrationPhase.PLANNING, OrchestrationPhase.CANCELLED, OrchestrationPhase.FAILED},
        OrchestrationPhase.PLANNING: {OrchestrationPhase.VALIDATING, OrchestrationPhase.COMPLETED, OrchestrationPhase.CANCELLED, OrchestrationPhase.FAILED},
        OrchestrationPhase.VALIDATING: {OrchestrationPhase.SINGLE_AGENT_FALLBACK, OrchestrationPhase.EXECUTING, OrchestrationPhase.CANCELLED, OrchestrationPhase.FAILED},
        OrchestrationPhase.SINGLE_AGENT_FALLBACK: {OrchestrationPhase.COMPLETED, OrchestrationPhase.CANCELLED, OrchestrationPhase.FAILED},
        OrchestrationPhase.EXECUTING: {OrchestrationPhase.WAITING, OrchestrationPhase.AGGREGATING, OrchestrationPhase.CANCELLED, OrchestrationPhase.FAILED},
        OrchestrationPhase.WAITING: {OrchestrationPhase.EXECUTING, OrchestrationPhase.CANCELLED, OrchestrationPhase.FAILED},
        OrchestrationPhase.AGGREGATING: {OrchestrationPhase.REPLANNING, OrchestrationPhase.FINALIZING, OrchestrationPhase.WAITING, OrchestrationPhase.COMPLETED, OrchestrationPhase.CANCELLED, OrchestrationPhase.FAILED},
        OrchestrationPhase.REPLANNING: {OrchestrationPhase.EXECUTING, OrchestrationPhase.CANCELLED, OrchestrationPhase.FAILED},
        OrchestrationPhase.FINALIZING: {OrchestrationPhase.COMPLETED, OrchestrationPhase.CANCELLED, OrchestrationPhase.FAILED},
        OrchestrationPhase.COMPLETED: set(),
        OrchestrationPhase.FAILED: set(),
        OrchestrationPhase.CANCELLED: set(),
    }

    def transition(self, phase, plan_version=None, replan_count=None, error_code=None):
        phase = phase if isinstance(phase, OrchestrationPhase) else OrchestrationPhase(phase)
        if phase != self.phase and phase not in self._TRANSITIONS[self.phase]:
            raise ValueError(f"invalid orchestration phase transition: {self.phase.value} -> {phase.value}")
        self.phase = phase
        if plan_version is not None:
            self.plan_version = int(plan_version)
        if replan_count is not None:
            self.replan_count = int(replan_count)
        self.error_code = error_code
        self.updated_at = datetime.now(timezone.utc).isoformat()
        return self

    def to_dict(self):
        return {
            "run_id": self.run_id,
            "phase": self.phase.value,
            "plan_version": self.plan_version,
            "replan_count": self.replan_count,
            "error_code": self.error_code,
            "updated_at": self.updated_at,
        }


@dataclass(frozen=True, slots=True)
class PlannedTaskGraph:
    dag: AgentTaskDAG | None
    planner_result: Any
    final_answer: str | None = None


@dataclass(frozen=True, slots=True)
class OrchestrationResult:
    execution: TaskDAGExecution
    aggregation: AggregationReport
    final_result: RunFinalResult | None = None
    replan_history: tuple[dict, ...] = ()


class MultiAgentOrchestrator:
    def __init__(
        self,
        scheduler: TaskDAGScheduler,
        dispatcher,
        aggregator: TaskResultAggregator,
        planner=None,
        context_provider: Callable[[], dict] | None = None,
        private_contexts_provider: Callable[[], dict] | None = None,
        allowed_agent_names=None,
    ):
        if not isinstance(scheduler, TaskDAGScheduler):
            raise TypeError("scheduler must be a TaskDAGScheduler")
        if not callable(getattr(dispatcher, "execute", None)):
            raise TypeError("dispatcher must provide an execute method")
        if not isinstance(aggregator, TaskResultAggregator):
            raise TypeError("aggregator must be a TaskResultAggregator")
        if planner is not None and not callable(getattr(planner, "execute", None)):
            raise TypeError("planner must provide an execute method")
        if planner is not None and (not callable(context_provider) or not callable(private_contexts_provider)):
            raise TypeError("planner context providers must be callable")
        self.scheduler = scheduler
        self.dispatcher = dispatcher
        self.aggregator = aggregator
        self.planner = planner
        self._context_provider = context_provider
        self._private_contexts_provider = private_contexts_provider
        self._allowed_agent_names = frozenset(
            allowed_agent_names if allowed_agent_names is not None else dispatcher.agent_names
        )
        if not self._allowed_agent_names.issubset(dispatcher.agent_names):
            raise ValueError("delegation allowlist contains an unregistered Agent")

    async def create_plan(self, original_query: Any, stream_callback=None) -> PlannedTaskGraph:
        if self.planner is None:
            raise RuntimeError("Planner is not configured")
        context = self._context_provider()
        run_id = str(context.get("run_id") or "")
        if not run_id:
            raise ValueError("run_id is required before planning")
        private_contexts = self._private_contexts_provider()
        private_context = private_contexts.setdefault("planning", {})
        result = await self.planner.execute(original_query, context, private_context, stream_callback)
        if result.private_data:
            private_context.update(result.private_data)
        if result.status == AgentStatus.COMPLETE:
            answer = result.data if isinstance(result.data, str) and result.data.strip() else None
            return PlannedTaskGraph(None, result, answer)
        if result.status != AgentStatus.SUCCESS:
            return PlannedTaskGraph(None, result)
        plan = context.get("current_plan")
        if not isinstance(plan, dict) or plan.get("run_id") != run_id:
            raise ValueError("Planner did not persist a valid Run-scoped plan")
        version = plan.get("version")
        tasks = plan.get("tasks")
        if isinstance(version, bool) or not isinstance(version, int) or version < 1:
            raise ValueError("Planner plan version is invalid")
        if not isinstance(tasks, list) or not tasks:
            raise ValueError("Planner plan contains no tasks")
        normalized = tuple(self._restore_task(item, run_id) for item in tasks)
        dag = AgentTaskDAG(run_id, normalized)
        missing = sorted({task.agent_name for task in dag.tasks} - self._allowed_agent_names)
        if missing:
            raise ValueError(f"Planner selected Agents outside the delegation allowlist: {', '.join(missing)}")
        dag.validate(self._allowed_agent_names, lambda agent_name, value, schema: True)
        from clients.agents.plan_validator import AgentPlanValidator
        for task in dag.tasks:
            AgentPlanValidator._validate_json_schema(dict(task.input), task.input_schema)
        return PlannedTaskGraph(dag, result)

    @staticmethod
    def _restore_task(value, run_id):
        if not isinstance(value, dict) or value.get("run_id") != run_id:
            raise ValueError("serialized plan task identity is invalid")
        retry = value.get("retry_policy") or {}
        created_at = value.get("created_at")
        if not isinstance(created_at, str):
            raise ValueError("serialized plan task timestamp is invalid")
        try:
            created = datetime.fromisoformat(created_at)
        except ValueError as error:
            raise ValueError("serialized plan task timestamp is invalid") from error
        return AgentTask(
            task_id=value.get("task_id"),
            run_id=run_id,
            agent_name=value.get("agent_name"),
            input=value.get("input"),
            dependencies=tuple(value.get("dependencies") or ()),
            status=AgentTaskStatus(value.get("status", AgentTaskStatus.PENDING.value)),
            result_ref=value.get("result_ref"),
            error=value.get("error"),
            retry_count=value.get("retry_count", 0),
            priority=value.get("priority", 0),
            timeout_seconds=value.get("timeout_seconds", 300),
            retry_policy=TaskRetryPolicy(
                max_attempts=retry.get("max_attempts", 1),
                backoff_seconds=retry.get("backoff_seconds", 0),
                max_backoff_seconds=retry.get("max_backoff_seconds", 60),
            ),
            resource_tags=tuple(value.get("resource_tags") or ()),
            input_schema=value.get("input_schema") or {},
            output_schema=value.get("output_schema") or {},
            model_id=value.get("model_id"),
            pending_id=value.get("pending_id"),
            execution_subject=value.get("execution_subject"),
            side_effect_state=value.get("side_effect_state", "none"),
            created_at=created,
            started_at=datetime.fromisoformat(value["started_at"]) if value.get("started_at") else None,
            finished_at=datetime.fromisoformat(value["finished_at"]) if value.get("finished_at") else None,
            required=value.get("required", True),
        )

    @staticmethod
    def restore_dag(value):
        if not isinstance(value, dict) or not isinstance(value.get("tasks"), list):
            raise ValueError("serialized Run task DAG is invalid")
        run_id = value.get("run_id")
        tasks = tuple(
            MultiAgentOrchestrator._recover_interrupted_task(
                MultiAgentOrchestrator._restore_task(item, run_id)
            )
            for item in value["tasks"]
        )
        return AgentTaskDAG(run_id, tasks)

    @staticmethod
    def _recover_interrupted_task(task):
        if task.status == AgentTaskStatus.READY:
            return replace(task, status=AgentTaskStatus.PENDING, started_at=None, finished_at=None)
        if task.status != AgentTaskStatus.RUNNING:
            return task
        effect = task.input.get("effect")
        idempotent = effect == "idempotent_write" and bool(task.input.get("idempotency_key"))
        if effect in {"idempotent_write", "non_idempotent_write"} and not idempotent:
            return replace(
                task,
                status=AgentTaskStatus.FAILED,
                error="interrupted_write_requires_reconciliation",
                side_effect_state="uncertain",
                finished_at=datetime.now(timezone.utc),
            )
        return replace(
            task,
            status=AgentTaskStatus.PENDING,
            side_effect_state="not_started" if effect == "idempotent_write" else task.side_effect_state,
            started_at=None,
            finished_at=None,
        )

    async def resume_pending(
        self,
        dag: AgentTaskDAG,
        pending_id: str,
        subject: str,
        decision: str,
        decision_id: str,
        result: Any = None,
        finalizer: Callable[[AggregationReport], Any] | None = None,
        plan_version: int = 1,
    ) -> OrchestrationResult:
        resumed = await self.scheduler.resume_pending(
            dag,
            pending_id,
            subject,
            decision,
            decision_id,
            self.dispatcher.resume,
            result,
        )
        execution, aggregation, history, _final_plan_version = await self._execute_with_replanning(
            resumed.dag,
            plan_version,
        )
        final_result = None
        if aggregation.status == AggregationStatus.READY and finalizer is not None:
            final_result = await self.aggregator.finalize(aggregation, finalizer)
        return OrchestrationResult(execution, aggregation, final_result, history)

    async def execute(
        self,
        dag: AgentTaskDAG,
        finalizer: Callable[[AggregationReport], Any] | None = None,
        plan_version: int = 1,
        replan_count: int = 0,
    ) -> OrchestrationResult:
        if not isinstance(dag, AgentTaskDAG):
            raise TypeError("dag must be an AgentTaskDAG")
        execution, aggregation, history, _final_plan_version = await self._execute_with_replanning(
            dag,
            plan_version,
            replan_count,
        )
        final_result = None
        if aggregation.status == AggregationStatus.READY and finalizer is not None:
            final_result = await self.aggregator.finalize(aggregation, finalizer)
        return OrchestrationResult(execution, aggregation, final_result, history)

    async def _execute_with_replanning(self, dag, plan_version, replan_count=0):
        current_dag = dag
        current_version = plan_version
        current_replan_count = replan_count
        history = []
        while True:
            execution = await self.scheduler.execute(current_dag, self.dispatcher.execute)
            aggregation = await self.aggregator.aggregate(
                execution.dag,
                plan_version=current_version,
                replan_count=current_replan_count,
            )
            if (
                aggregation.status != AggregationStatus.INCOMPLETE
                or not aggregation.can_replan
                or not aggregation.retryable_task_ids
                or current_replan_count >= self.aggregator.max_replans
            ):
                return execution, aggregation, tuple(history), current_version
            next_dag = self.scheduler.retry_validation_failures(
                execution.dag,
                aggregation.retryable_task_ids,
                aggregation.failures,
            )
            history.append({
                "from_plan_version": current_version,
                "to_plan_version": current_version + 1,
                "task_ids": list(aggregation.retryable_task_ids),
                "reason": dict(aggregation.failures),
            })
            current_dag = next_dag
            current_version += 1
            current_replan_count += 1

    async def cancel(self, run_id: str, dag: AgentTaskDAG | None = None):
        return await self.scheduler.cancel_run(run_id, dag)

    def load_output(self, result_ref: str):
        loader = getattr(self.dispatcher, "load_output", None)
        if not callable(loader):
            raise RuntimeError("dispatcher does not provide a result loader")
        return loader(result_ref)
