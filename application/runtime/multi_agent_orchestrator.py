import json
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
    DISPATCHING = "dispatching"
    RESUMING = "resuming"
    SINGLE_AGENT_FALLBACK = "single_agent_fallback"
    EXECUTING = "executing"
    WAITING = "waiting"
    AGGREGATING = "aggregating"
    REPLANNING = "replanning"
    FINALIZING = "finalizing"
    VERIFYING = "verifying"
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
        OrchestrationPhase.CREATED: {OrchestrationPhase.PLANNING, OrchestrationPhase.DISPATCHING, OrchestrationPhase.EXECUTING, OrchestrationPhase.SINGLE_AGENT_FALLBACK, OrchestrationPhase.CANCELLED, OrchestrationPhase.FAILED},
        OrchestrationPhase.PLANNING: {OrchestrationPhase.VALIDATING, OrchestrationPhase.WAITING, OrchestrationPhase.SINGLE_AGENT_FALLBACK, OrchestrationPhase.COMPLETED, OrchestrationPhase.CANCELLED, OrchestrationPhase.FAILED},
        OrchestrationPhase.VALIDATING: {OrchestrationPhase.SINGLE_AGENT_FALLBACK, OrchestrationPhase.DISPATCHING, OrchestrationPhase.CANCELLED, OrchestrationPhase.FAILED},
        OrchestrationPhase.DISPATCHING: {OrchestrationPhase.EXECUTING, OrchestrationPhase.WAITING, OrchestrationPhase.CANCELLED, OrchestrationPhase.FAILED},
        OrchestrationPhase.SINGLE_AGENT_FALLBACK: {OrchestrationPhase.WAITING, OrchestrationPhase.COMPLETED, OrchestrationPhase.CANCELLED, OrchestrationPhase.FAILED},
        OrchestrationPhase.EXECUTING: {OrchestrationPhase.DISPATCHING, OrchestrationPhase.WAITING, OrchestrationPhase.AGGREGATING, OrchestrationPhase.CANCELLED, OrchestrationPhase.FAILED},
        OrchestrationPhase.WAITING: {OrchestrationPhase.PLANNING, OrchestrationPhase.SINGLE_AGENT_FALLBACK, OrchestrationPhase.RESUMING, OrchestrationPhase.DISPATCHING, OrchestrationPhase.EXECUTING, OrchestrationPhase.COMPLETED, OrchestrationPhase.CANCELLED, OrchestrationPhase.FAILED},
        OrchestrationPhase.RESUMING: {OrchestrationPhase.DISPATCHING, OrchestrationPhase.EXECUTING, OrchestrationPhase.WAITING, OrchestrationPhase.AGGREGATING, OrchestrationPhase.CANCELLED, OrchestrationPhase.FAILED},
        OrchestrationPhase.AGGREGATING: {OrchestrationPhase.DISPATCHING, OrchestrationPhase.EXECUTING, OrchestrationPhase.REPLANNING, OrchestrationPhase.FINALIZING, OrchestrationPhase.WAITING, OrchestrationPhase.COMPLETED, OrchestrationPhase.CANCELLED, OrchestrationPhase.FAILED},
        OrchestrationPhase.REPLANNING: {OrchestrationPhase.VALIDATING, OrchestrationPhase.DISPATCHING, OrchestrationPhase.EXECUTING, OrchestrationPhase.CANCELLED, OrchestrationPhase.FAILED},
        OrchestrationPhase.FINALIZING: {OrchestrationPhase.DISPATCHING, OrchestrationPhase.EXECUTING, OrchestrationPhase.VERIFYING, OrchestrationPhase.COMPLETED, OrchestrationPhase.CANCELLED, OrchestrationPhase.FAILED},
        OrchestrationPhase.VERIFYING: {OrchestrationPhase.DISPATCHING, OrchestrationPhase.EXECUTING, OrchestrationPhase.COMPLETED, OrchestrationPhase.FAILED, OrchestrationPhase.CANCELLED},
        OrchestrationPhase.COMPLETED: set(),
        OrchestrationPhase.FAILED: set(),
        OrchestrationPhase.CANCELLED: {OrchestrationPhase.FAILED},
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
        cancel_event_provider: Callable[[], Any] | None = None,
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
        self._cancel_event_provider = cancel_event_provider
        self._states: dict[str, OrchestrationState] = {}
        self._cancel_events: dict[str, Any] = {}
        self._llm_budgets: dict[str, Any] = {}

    @property
    def available_agents(self):
        return tuple(
            item for item in self.dispatcher.agent_descriptions
            if item["agent_name"] in self._allowed_agent_names
        )

    def _state(self, run_id):
        state = self._states.get(run_id)
        if state is None:
            state = OrchestrationState(run_id)
            self._states[run_id] = state
        return state

    def _set_phase(self, run_id, phase, plan_version=None, replan_count=None, error_code=None):
        return self._state(run_id).transition(
            phase,
            plan_version=plan_version,
            replan_count=replan_count,
            error_code=error_code,
        )

    def state_snapshot(self, run_id):
        state = self._states.get(run_id)
        return state.to_dict() if state is not None else None

    @staticmethod
    def _restore_plan(run_id, plan):
        tasks = []
        for item in plan.get("tasks") or []:
            retry = item.get("retry_policy") or {}
            tasks.append(AgentTask(
                task_id=str(item["task_id"]),
                run_id=str(item.get("run_id") or run_id),
                agent_name=str(item["agent_name"]),
                input=item.get("input"),
                dependencies=tuple(item.get("dependencies") or ()),
                status=AgentTaskStatus(item.get("status") or "pending"),
                result_ref=item.get("result_ref"),
                error=item.get("error"),
                retry_count=int(item.get("retry_count") or 0),
                priority=int(item.get("priority") or 0),
                timeout_seconds=float(item.get("timeout_seconds") or 300),
                retry_policy=TaskRetryPolicy(
                    max_attempts=int(retry.get("max_attempts") or 1),
                    backoff_seconds=float(retry.get("backoff_seconds") or 0),
                    max_backoff_seconds=float(retry.get("max_backoff_seconds") or 60),
                ),
                resource_tags=tuple(item.get("resource_tags") or ()),
                input_schema=dict(item.get("input_schema") or {"type": "object"}),
                output_schema=dict(item.get("output_schema") or {}),
                model_id=item.get("model_id"),
                pending_id=item.get("pending_id"),
                execution_subject=item.get("execution_subject"),
                pending_kind=item.get("pending_kind"),
                pending_payload=item.get("pending_payload"),
                expires_at=item.get("expires_at"),
                side_effect_state=item.get("side_effect_state") or "none",
                created_at=datetime.fromisoformat(item["created_at"]) if item.get("created_at") else datetime.now(timezone.utc),
                started_at=datetime.fromisoformat(item["started_at"]) if item.get("started_at") else None,
                finished_at=datetime.fromisoformat(item["finished_at"]) if item.get("finished_at") else None,
                required=bool(item.get("required", True)),
            ))
        return AgentTaskDAG(run_id, tuple(tasks))

    def restore_dag(self, snapshot):
        if not isinstance(snapshot, Mapping):
            raise TypeError("DAG snapshot must be a mapping")
        run_id = str(snapshot.get("run_id") or "")
        if not run_id:
            raise ValueError("DAG snapshot run_id is required")
        dag = self._restore_plan(run_id, snapshot)
        if not dag.tasks:
            raise ValueError("restored DAG must contain at least one task")
        from clients.agents.plan_validator import AgentPlanValidator
        validator = AgentPlanValidator()
        dag.validate(self._allowed_agent_names, validator._validate_task_input)
        for task in dag.tasks:
            AgentPlanValidator._validate_json_schema(dict(task.input), task.input_schema)
        return dag

    def bind_cancel_event(self, run_id, event):
        if isinstance(run_id, str) and run_id and event is not None:
            self._cancel_events[run_id] = event

    def restore_state(self, snapshot):
        if not isinstance(snapshot, dict):
            return None
        run_id = snapshot.get("run_id")
        if not isinstance(run_id, str) or not run_id:
            return None
        try:
            state = OrchestrationState(
                run_id=run_id,
                phase=OrchestrationPhase(snapshot.get("phase", "created")),
                plan_version=int(snapshot.get("plan_version", 1)),
                replan_count=int(snapshot.get("replan_count", 0)),
                error_code=snapshot.get("error_code"),
                updated_at=str(snapshot.get("updated_at") or datetime.now(timezone.utc).isoformat()),
            )
        except (TypeError, ValueError):
            return None
        self._states[run_id] = state
        return state

    def mark_verifying(self, run_id):
        return self._set_phase(run_id, OrchestrationPhase.VERIFYING)

    def mark_single_agent_waiting(self, run_id):
        return self._set_phase(run_id, OrchestrationPhase.WAITING)

    def resume_single_agent_fallback(self, run_id):
        return self._set_phase(run_id, OrchestrationPhase.SINGLE_AGENT_FALLBACK)

    def complete_single_agent_fallback(self, run_id):
        return self._set_phase(run_id, OrchestrationPhase.COMPLETED)

    def fail_single_agent_fallback(self, run_id, error_code="single_agent_fallback_failed"):
        return self._set_phase(run_id, OrchestrationPhase.FAILED, error_code=error_code)

    @staticmethod
    def delegation_decision(dag):
        if len(dag.tasks) == 1:
            return {"execution_mode": "single_agent", "reason_code": "single_task_plan"}
        agent_names = {task.agent_name for task in dag.tasks}
        if len(agent_names) == 1:
            return {"execution_mode": "multi_agent", "reason_code": "same_agent_tasks_serialized"}
        return {"execution_mode": "multi_agent", "reason_code": "multi_agent_task_graph"}

    def mark_single_agent_fallback(self, run_id, plan_version=1):
        return self._set_phase(run_id, OrchestrationPhase.SINGLE_AGENT_FALLBACK, plan_version=plan_version)

    def mark_completed(self, run_id):
        return self._set_phase(run_id, OrchestrationPhase.COMPLETED)

    def mark_failed(self, run_id, error_code="orchestration_failed"):
        state = self._state(run_id)
        if state.phase in {OrchestrationPhase.COMPLETED, OrchestrationPhase.FAILED}:
            return state
        return state.transition(OrchestrationPhase.FAILED, error_code=error_code)

    def _check_cancelled(self, run_id):
        event = self._cancel_events.get(run_id)
        if event is not None and event.is_set():
            raise asyncio.CancelledError

    async def create_plan(self, request, stream_callback=None):
        if self.planner is None:
            raise RuntimeError("Planner is not configured")
        if isinstance(request, str):
            context = self._context_provider()
            request = OrchestrationRequest(
                run_id=str(context.get("run_id") or ""),
                session_id=str(context.get("session_id") or ""),
                original_query=request,
                context_snapshot=context.get("context_snapshot"),
                available_agents=self.available_agents,
                execution_policy=context.get("planning_policy") or {},
                cancel_event=self._cancel_event_provider() if self._cancel_event_provider else None,
            )
        if not isinstance(request, OrchestrationRequest):
            raise TypeError("create_plan requires an OrchestrationRequest")
        self._cancel_events[request.run_id] = request.cancel_event
        self._set_phase(request.run_id, OrchestrationPhase.PLANNING)
        self._check_cancelled(request.run_id)
        context = self._context_provider()
        context["run_id"] = request.run_id
        context["session_id"] = request.session_id
        context["original_query"] = request.original_query
        context["available_agents"] = [dict(item) for item in request.available_agents]
        context["planning_policy"] = dict(request.execution_policy)
        if request.context_snapshot is not None:
            context["context_snapshot"] = request.context_snapshot
        if request.llm_budget is not None:
            self._llm_budgets[request.run_id] = request.llm_budget
        private_contexts = self._private_contexts_provider()
        private_context = private_contexts.setdefault("planning", {})
        from application.runtime.task_observability import TASK_TRACE_CONTEXT
        trace_token = TASK_TRACE_CONTEXT.set({
            "run_id": request.run_id,
            "task_id": None,
            "session_id": request.session_id,
            "agent_name": "planning",
        })
        try:
            result = await self.planner.execute(
                request.original_query,
                context,
                private_context,
                stream_callback,
            )
        finally:
            TASK_TRACE_CONTEXT.reset(trace_token)
        if result.private_data:
            private_context.update(result.private_data)
        if result.status == AgentStatus.COMPLETE:
            self._set_phase(request.run_id, OrchestrationPhase.COMPLETED)
            return PlannedTaskGraph(None, result, result.data if isinstance(result.data, str) else None)
        if result.status == AgentStatus.NEEDS_HUMAN:
            self._set_phase(request.run_id, OrchestrationPhase.WAITING)
            return PlannedTaskGraph(None, result)
        if result.status != AgentStatus.SUCCESS:
            self._set_phase(request.run_id, OrchestrationPhase.FAILED, error_code="planning_failed")
            return PlannedTaskGraph(None, result)
        self._set_phase(request.run_id, OrchestrationPhase.VALIDATING)
        plan = context.get("current_plan")
        if not isinstance(plan, dict):
            self._set_phase(request.run_id, OrchestrationPhase.FAILED, error_code="planner_plan_missing")
            return PlannedTaskGraph(None, result)
        dag = self._restore_plan(request.run_id, plan)
        missing = sorted({task.agent_name for task in dag.tasks} - self._allowed_agent_names)
        if missing:
            self._set_phase(request.run_id, OrchestrationPhase.FAILED, error_code="agent_not_allowed")
            raise ValueError(f"Planner selected Agents outside the delegation allowlist: {', '.join(missing)}")
        dag.validate(self._allowed_agent_names, lambda agent_name, value, schema: True)
        from clients.agents.plan_validator import AgentPlanValidator
        for task in dag.tasks:
            AgentPlanValidator._validate_json_schema(dict(task.input), task.input_schema)
        return PlannedTaskGraph(dag, result)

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
        replan_count: int = 0,
    ) -> OrchestrationResult:
        self._check_cancelled(dag.run_id)
        self._set_phase(dag.run_id, OrchestrationPhase.RESUMING, plan_version=plan_version)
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
            replan_count,
        )
        final_result = None
        if aggregation.status == AggregationStatus.READY:
            self._set_phase(dag.run_id, OrchestrationPhase.FINALIZING, plan_version=aggregation.plan_version)
            try:
                if finalizer is not None:
                    final_result = await self.aggregator.finalize(aggregation, finalizer)
                self._set_phase(dag.run_id, OrchestrationPhase.COMPLETED, plan_version=aggregation.plan_version)
            except Exception:
                self._set_phase(dag.run_id, OrchestrationPhase.FAILED, error_code="finalization_failed")
                raise
        elif aggregation.status == AggregationStatus.WAITING:
            self._set_phase(dag.run_id, OrchestrationPhase.WAITING, plan_version=aggregation.plan_version)
        else:
            self._set_phase(dag.run_id, OrchestrationPhase.FAILED, error_code="aggregation_incomplete")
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
        self._check_cancelled(dag.run_id)
        execution, aggregation, history, _final_plan_version = await self._execute_with_replanning(
            dag,
            plan_version,
            replan_count,
        )
        final_result = None
        if aggregation.status == AggregationStatus.READY:
            self._set_phase(dag.run_id, OrchestrationPhase.FINALIZING, plan_version=aggregation.plan_version)
            try:
                if finalizer is not None:
                    final_result = await self.aggregator.finalize(aggregation, finalizer)
                self._set_phase(dag.run_id, OrchestrationPhase.COMPLETED, plan_version=aggregation.plan_version)
            except Exception:
                self._set_phase(dag.run_id, OrchestrationPhase.FAILED, error_code="finalization_failed")
                raise
        elif aggregation.status == AggregationStatus.WAITING:
            self._set_phase(dag.run_id, OrchestrationPhase.WAITING, plan_version=aggregation.plan_version)
        else:
            self._set_phase(dag.run_id, OrchestrationPhase.FAILED, error_code="aggregation_incomplete")
        return OrchestrationResult(execution, aggregation, final_result, history)

    async def _generate_replan(self, dag, aggregation, next_plan_version, remaining_attempts, remaining_tasks):
        if self.planner is None:
            raise RuntimeError("Planner is not configured for replanning")
        context = self._context_provider()
        completed_tasks = [task for task in dag.tasks if task.status == AgentTaskStatus.SUCCEEDED]
        completed_results = {
            task_id: {
                "agent_name": output.agent_name,
                "result_ref": output.result_ref,
                "value": output.value,
            }
            for task_id, output in aggregation.outputs.items()
        }
        failed_tasks = [
            {
                "task_id": task.task_id,
                "agent_name": task.agent_name,
                "description": str(task.input.get("description") or "")[:512],
                "required": task.required,
                "error_code": aggregation.failures.get(task.task_id, "task_incomplete"),
            }
            for task in dag.tasks
            if task.task_id in aggregation.failures and task.required
        ]
        policy = dict(context.get("planning_policy") or {})
        if remaining_attempts < 1 or remaining_tasks < 1:
            raise RuntimeError("Run task execution budget is exhausted")
        original_policy = context.get("planning_policy")
        context["planning_policy"] = {
            **policy,
            "max_total_attempts": remaining_attempts,
            "max_tasks": remaining_tasks,
        }
        context["plan_version"] = next_plan_version - 1
        context["replan_request"] = {
            "plan_version": next_plan_version,
            "completed_task_ids": [task.task_id for task in completed_tasks],
            "completed_task_results": completed_results,
            "failed_tasks": failed_tasks,
            "unfinished_required_task_ids": [task.task_id for task in dag.tasks if task.required and task.status != AgentTaskStatus.SUCCEEDED],
        }
        private_contexts = self._private_contexts_provider()
        private_context = private_contexts.setdefault("planning", {})
        from application.runtime.task_observability import TASK_TRACE_CONTEXT
        trace_token = TASK_TRACE_CONTEXT.set({
            "run_id": dag.run_id,
            "task_id": None,
            "session_id": context.get("session_id") or "",
            "agent_name": "planning",
        })
        try:
            result = await self.planner.execute(
                str(context.get("original_query") or ""),
                context,
                private_context,
                None,
            )
            self._check_cancelled(dag.run_id)
        finally:
            TASK_TRACE_CONTEXT.reset(trace_token)
            context.pop("replan_request", None)
            if original_policy is None:
                context.pop("planning_policy", None)
            else:
                context["planning_policy"] = original_policy
        if result.private_data:
            private_context.update(result.private_data)
        if result.status != AgentStatus.SUCCESS:
            raise RuntimeError("Planner could not produce a valid replacement plan")
        plan = context.get("current_plan")
        if not isinstance(plan, dict) or int(plan.get("version", 0)) != next_plan_version:
            raise ValueError("replacement plan version is invalid")
        new_dag = self._restore_plan(dag.run_id, plan)
        missing = sorted({task.agent_name for task in new_dag.tasks} - self._allowed_agent_names)
        if missing:
            raise ValueError(f"replacement plan selected unregistered Agents: {', '.join(missing)}")
        new_dag.validate(self._allowed_agent_names, lambda agent_name, value, schema: True)
        from clients.agents.plan_validator import AgentPlanValidator
        for task in new_dag.tasks:
            AgentPlanValidator._validate_json_schema(dict(task.input), task.input_schema)
        import hashlib

        id_map = {}
        previous_ids = {task.task_id for task in dag.tasks}
        for task in new_dag.tasks:
            base_id = f"replan{next_plan_version}-{task.task_id}"
            if len(base_id) > 112:
                suffix = hashlib.sha256(task.task_id.encode("utf-8")).hexdigest()[:10]
                base_id = f"replan{next_plan_version}-{task.task_id[:90]}-{suffix}"
            if base_id in previous_ids:
                raise ValueError("replacement task identity conflicts with an earlier plan")
            id_map[task.task_id] = base_id
        self._assert_no_completed_side_effect_replay(completed_tasks, new_dag.tasks)
        replacement_tasks = []
        for task in new_dag.tasks:
            task_id = id_map[task.task_id]
            task_input = dict(task.input)
            if "task_id" in task_input:
                task_input["task_id"] = task_id
            replacement_tasks.append(replace(
                task,
                task_id=task_id,
                input=task_input,
                dependencies=tuple(id_map[dependency] for dependency in task.dependencies),
            ))
        return AgentTaskDAG(dag.run_id, tuple(completed_tasks) + tuple(replacement_tasks))

    @staticmethod
    def _side_effect_fingerprint(task):
        effect = task.input.get("effect")
        if task.side_effect_state not in {"committed", "uncertain"} and effect not in {
            "write",
            "idempotent_write",
            "non_idempotent_write",
        }:
            return None
        operation = {
            "agent_name": task.agent_name,
            "effect": effect or task.side_effect_state,
            "tool_name": task.input.get("tool_name") or task.input.get("tool") or "",
            "arguments": task.input.get("arguments"),
        }
        if operation["arguments"] is None:
            operation["arguments"] = {
                key: value
                for key, value in task.input.items()
                if key not in {"task_id", "dependencies", "description"}
            }
        return json.dumps(operation, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)

    @classmethod
    def _assert_no_completed_side_effect_replay(cls, completed_tasks, replacement_tasks):
        completed = {
            fingerprint
            for task in completed_tasks
            if (fingerprint := cls._side_effect_fingerprint(task)) is not None
        }
        for task in replacement_tasks:
            fingerprint = cls._side_effect_fingerprint(task)
            if fingerprint is not None and fingerprint in completed:
                raise ValueError("replacement plan repeats a completed side-effect operation")

    async def _execute_with_replanning(self, dag, plan_version, replan_count=0):
        current_dag = dag
        current_version = plan_version
        current_replan_count = replan_count
        context = self._context_provider()
        attempt_usage = context.setdefault("orchestration_attempt_usage", {})
        if not isinstance(attempt_usage, dict) or any(
            not isinstance(task_id, str)
            or not task_id
            or isinstance(value, bool)
            or not isinstance(value, int)
            or value < 0
            for task_id, value in attempt_usage.items()
        ):
            raise ValueError("persisted orchestration attempt usage is invalid")
        previous_history = context.get("replan_history") or []
        if not isinstance(previous_history, list) or any(not isinstance(item, Mapping) for item in previous_history):
            raise ValueError("persisted replan history is invalid")
        history = [dict(item) for item in previous_history]
        while True:
            self._check_cancelled(current_dag.run_id)
            self._set_phase(
                current_dag.run_id,
                OrchestrationPhase.DISPATCHING,
                plan_version=current_version,
                replan_count=current_replan_count,
            )
            self._set_phase(current_dag.run_id, OrchestrationPhase.EXECUTING)
            execution = await self.scheduler.execute(current_dag, self.dispatcher.execute)
            for task in execution.dag.tasks:
                if task.status in {
                    AgentTaskStatus.SUCCEEDED,
                    AgentTaskStatus.FAILED,
                    AgentTaskStatus.WAITING_HUMAN,
                    AgentTaskStatus.WAITING_CLIENT,
                }:
                    attempts = (
                        max(task.retry_count, 1)
                        if task.status == AgentTaskStatus.FAILED
                        else task.retry_count + (
                            1 if task.status in {
                                AgentTaskStatus.SUCCEEDED,
                                AgentTaskStatus.WAITING_HUMAN,
                                AgentTaskStatus.WAITING_CLIENT,
                            } else 0
                        )
                    )
                    attempt_usage[task.task_id] = max(
                        int(attempt_usage.get(task.task_id, 0)),
                        attempts,
                    )
            total_attempts_used = sum(attempt_usage.values())
            self._set_phase(current_dag.run_id, OrchestrationPhase.AGGREGATING)
            aggregation = await self.aggregator.aggregate(
                execution.dag,
                plan_version=current_version,
                replan_count=current_replan_count,
            )
            if (
                aggregation.status != AggregationStatus.INCOMPLETE
                or current_replan_count >= self.aggregator.max_replans
                or (not aggregation.retryable_task_ids and not aggregation.can_replan)
            ):
                return execution, aggregation, tuple(history), current_version
            self._set_phase(
                current_dag.run_id,
                OrchestrationPhase.REPLANNING,
                plan_version=current_version,
                replan_count=current_replan_count + 1,
            )
            next_version = current_version + 1
            if aggregation.retryable_task_ids:
                next_dag = self.scheduler.retry_validation_failures(
                    execution.dag,
                    aggregation.retryable_task_ids,
                    aggregation.failures,
                )
                replan_mode = "bounded_retry"
                task_ids = list(aggregation.retryable_task_ids)
            else:
                try:
                    context = self._context_provider()
                    policy = context.get("planning_policy") or {}
                    max_attempts = int(policy.get("max_total_attempts", 24))
                    max_tasks = int(policy.get("max_tasks", 12))
                    plan_history = context.get("plan_history") or []
                    planned_count = sum(
                        len(item.get("task_ids") or [])
                        for item in plan_history
                        if isinstance(item, Mapping)
                    )
                    next_dag = await self._generate_replan(
                        execution.dag,
                        aggregation,
                        next_version,
                        max_attempts - total_attempts_used,
                        max_tasks - planned_count,
                    )
                except Exception:
                    self._set_phase(
                        current_dag.run_id,
                        OrchestrationPhase.FAILED,
                        error_code="planner_replan_failed",
                    )
                    history.append({
                        "from_plan_version": current_version,
                        "to_plan_version": next_version,
                        "task_ids": list(aggregation.failures),
                        "reason": dict(aggregation.failures),
                        "mode": "planner_replan_failed",
                    })
                    return execution, aggregation, tuple(history), current_version
                replan_mode = "planner_replan"
                task_ids = list(aggregation.failures)
            history.append({
                "from_plan_version": current_version,
                "to_plan_version": next_version,
                "task_ids": task_ids,
                "reason": dict(aggregation.failures),
                "mode": replan_mode,
            })
            current_dag = next_dag
            current_version = next_version
            current_replan_count += 1

    async def cancel(self, run_id: str, dag: AgentTaskDAG | None = None):
        event = self._cancel_events.get(run_id)
        if event is not None:
            event.set()
        execution = await self.scheduler.cancel_run(run_id, dag)
        self._set_phase(run_id, OrchestrationPhase.CANCELLED)
        return execution

    def load_output(self, result_ref: str):
        loader = getattr(self.dispatcher, "load_output", None)
        if not callable(loader):
            raise RuntimeError("dispatcher does not provide a result loader")
        return loader(result_ref)
