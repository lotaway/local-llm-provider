from __future__ import annotations

import asyncio
import inspect
import json
from contextlib import AsyncExitStack
from dataclasses import dataclass, field, replace, replace
from datetime import datetime, timezone
from enum import Enum
from types import MappingProxyType
from typing import Any, Awaitable, Callable, Mapping, Sequence

from application.conversation.context_snapshot import ContextSnapshot
from application.runtime.task_dag_scheduler import TaskDAGExecution, TaskDAGScheduler, TaskExecutionOutcome
from application.runtime.task_result_aggregator import AggregationReport
from clients.agents.execution_policy import client_capability_allowed
from clients.agents.plan_validator import AGENT_NAMES, PlanValidationError
from domain.runtime.task_dag import AgentTask, AgentTaskDAG, AgentTaskStatus
from domain.runtime.task_result import TaskResult
from domain.sensitive_data import redact_persisted_data
from application.runtime.task_failure_policy import TaskFailureDisposition, TaskFailurePolicy

from .planning import (
    PlanAttempt,
    PlanGenerationError,
    PlanGenerator,
    PlanRecord,
    PlanRequest,
    build_plan_context,
    invoke_plan_generator,
    serialize_dag,
    validate_plan,
)


class OrchestrationPhase(str, Enum):
    PLAN = "plan"
    VALIDATE = "validate"
    DISPATCH = "dispatch"
    WAIT = "wait"
    RESUME = "resume"
    AGGREGATE = "aggregate"
    VERIFY = "verify"
    REPLAN = "replan"
    COMPLETE = "complete"
    FAIL = "fail"
    CANCEL = "cancel"


_ALLOWED_PHASE_TRANSITIONS: dict[OrchestrationPhase, set[OrchestrationPhase]] = {
    OrchestrationPhase.PLAN: {OrchestrationPhase.VALIDATE, OrchestrationPhase.COMPLETE, OrchestrationPhase.FAIL, OrchestrationPhase.CANCEL},
    OrchestrationPhase.VALIDATE: {OrchestrationPhase.DISPATCH, OrchestrationPhase.REPLAN, OrchestrationPhase.FAIL, OrchestrationPhase.CANCEL},
    OrchestrationPhase.DISPATCH: {OrchestrationPhase.WAIT, OrchestrationPhase.AGGREGATE, OrchestrationPhase.FAIL, OrchestrationPhase.CANCEL},
    OrchestrationPhase.WAIT: {OrchestrationPhase.RESUME, OrchestrationPhase.AGGREGATE, OrchestrationPhase.FAIL, OrchestrationPhase.CANCEL},
    OrchestrationPhase.RESUME: {OrchestrationPhase.DISPATCH, OrchestrationPhase.AGGREGATE, OrchestrationPhase.FAIL, OrchestrationPhase.CANCEL},
    OrchestrationPhase.AGGREGATE: {OrchestrationPhase.VERIFY, OrchestrationPhase.COMPLETE, OrchestrationPhase.REPLAN, OrchestrationPhase.FAIL, OrchestrationPhase.CANCEL},
    OrchestrationPhase.VERIFY: {OrchestrationPhase.COMPLETE, OrchestrationPhase.REPLAN, OrchestrationPhase.FAIL, OrchestrationPhase.CANCEL},
    OrchestrationPhase.REPLAN: {OrchestrationPhase.PLAN, OrchestrationPhase.VALIDATE, OrchestrationPhase.FAIL, OrchestrationPhase.CANCEL},
    OrchestrationPhase.COMPLETE: set(),
    OrchestrationPhase.FAIL: set(),
    OrchestrationPhase.CANCEL: set(),
}

_TERMINAL_PHASES = {OrchestrationPhase.COMPLETE, OrchestrationPhase.FAIL, OrchestrationPhase.CANCEL}


class OrchestrationError(RuntimeError):
    def __init__(self, message: str, *, phase: OrchestrationPhase | None = None, code: str = "orchestration_error"):
        super().__init__(message)
        self.phase = phase
        self.code = code


def _require_text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _freeze_mapping(value: Mapping[str, Any] | None) -> Mapping[str, Any]:
    return MappingProxyType(dict(value or {}))


@dataclass(frozen=True, slots=True)
class AgentDescriptor:
    name: str
    description: str = ""
    capabilities: tuple[str, ...] = ()
    allowed: bool = True
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require_text(self.name, "agent descriptor name")
        if not isinstance(self.description, str):
            raise ValueError("agent descriptor description must be a string")
        object.__setattr__(self, "capabilities", tuple(
            _require_text(item, "agent capability") for item in self.capabilities
        ))
        if not isinstance(self.allowed, bool):
            raise ValueError("agent descriptor allowed must be a boolean")
        object.__setattr__(self, "metadata", _freeze_mapping(self.metadata))


@dataclass(frozen=True, slots=True)
class OrchestrationPolicy:
    enabled: bool = True
    allow_single_agent_fallback: bool = True
    require_parallel_benefit: bool = True
    min_tasks_for_orchestration: int = 2
    max_tasks: int = 16
    max_parallel_tasks: int = 4
    max_parallel_tasks_per_agent: int = 2
    max_replans: int = 1
    max_validation_repairs: int = 1
    total_timeout_seconds: float = 300.0
    allow_waiting_tasks: bool = True
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("enabled", "allow_single_agent_fallback", "require_parallel_benefit", "allow_waiting_tasks"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be a boolean")
        int_fields = {
            "min_tasks_for_orchestration": (2, 16),
            "max_tasks": (1, 128),
            "max_parallel_tasks": (1, 64),
            "max_parallel_tasks_per_agent": (1, 64),
            "max_replans": (0, 10),
            "max_validation_repairs": (0, 10),
        }
        for name, (low, high) in int_fields.items():
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
                raise ValueError(f"{name} must be between {low} and {high}")
        if isinstance(self.total_timeout_seconds, bool) or not isinstance(self.total_timeout_seconds, (int, float)) or not 0 < self.total_timeout_seconds <= 3600:
            raise ValueError("total_timeout_seconds must be between 0 and 3600 seconds")
        if self.max_parallel_tasks > self.max_tasks:
            raise ValueError("max_parallel_tasks cannot exceed max_tasks")
        object.__setattr__(self, "metadata", _freeze_mapping(self.metadata))


@dataclass(frozen=True, slots=True)
class OrchestrationInput:
    run_id: str
    session_id: str
    original_query: str
    context_snapshot: ContextSnapshot
    available_agents: tuple[AgentDescriptor, ...]
    policy: OrchestrationPolicy = field(default_factory=OrchestrationPolicy)
    llm_budget: Any = None
    cancel_signal: asyncio.Event | Callable[[], bool] | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require_text(self.run_id, "run_id")
        _require_text(self.session_id, "session_id")
        _require_text(self.original_query, "original_query")
        if not isinstance(self.context_snapshot, ContextSnapshot):
            raise ValueError("context_snapshot must be a ContextSnapshot")
        if self.context_snapshot.run_id != self.run_id or self.context_snapshot.session_id != self.session_id:
            raise ValueError("context_snapshot must belong to the same run and session")
        object.__setattr__(self, "available_agents", tuple(self.available_agents))
        if any(not isinstance(agent, AgentDescriptor) for agent in self.available_agents):
            raise ValueError("available_agents must contain AgentDescriptor values")
        names = [agent.name for agent in self.available_agents]
        if len(set(names)) != len(names):
            raise ValueError("available agent names must be unique")
        if not isinstance(self.policy, OrchestrationPolicy):
            raise ValueError("policy must be an OrchestrationPolicy")
        if self.cancel_signal is not None and not isinstance(self.cancel_signal, asyncio.Event) and not callable(self.cancel_signal):
            raise ValueError("cancel_signal must be an asyncio.Event, callable, or None")
        object.__setattr__(self, "metadata", _freeze_mapping(self.metadata))

    @property
    def allowed_agent_names(self) -> tuple[str, ...]:
        return tuple(agent.name for agent in self.available_agents if agent.allowed)


@dataclass(frozen=True, slots=True)
class ReplanRecord:
    version: int
    reason: str
    previous_phase: OrchestrationPhase
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    failed_task_ids: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if isinstance(self.version, bool) or not isinstance(self.version, int) or self.version < 1:
            raise ValueError("replan version must be a positive integer")
        _require_text(self.reason, "replan reason")
        if not isinstance(self.previous_phase, OrchestrationPhase):
            raise ValueError("previous_phase must be an OrchestrationPhase")
        if not isinstance(self.created_at, datetime) or self.created_at.tzinfo is None:
            raise ValueError("replan created_at must be timezone-aware")
        object.__setattr__(self, "failed_task_ids", tuple(_require_text(item, "failed task id") for item in self.failed_task_ids))
        object.__setattr__(self, "metadata", _freeze_mapping(self.metadata))


@dataclass(frozen=True, slots=True)
class TaskStateView:
    task_id: str
    agent_name: str
    status: AgentTaskStatus
    dependencies: tuple[str, ...]
    result_ref: str | None
    error_code: str | None
    retry_count: int
    pending_id: str | None
    side_effect_state: str | None
    started_at: datetime | None
    finished_at: datetime | None

    @classmethod
    def from_task(cls, task: AgentTask) -> TaskStateView:
        return cls(
            task_id=task.task_id,
            agent_name=task.agent_name,
            status=task.status,
            dependencies=tuple(task.dependencies),
            result_ref=task.result_ref,
            error_code=task.error,
            retry_count=task.retry_count,
            pending_id=task.pending_id,
            side_effect_state=task.side_effect_state,
            started_at=task.started_at,
            finished_at=task.finished_at,
        )


@dataclass(frozen=True, slots=True)
class OrchestrationRunState:
    run_id: str
    session_id: str
    phase: OrchestrationPhase
    tasks: tuple[TaskStateView, ...]

    def __post_init__(self) -> None:
        _require_text(self.run_id, "run_id")
        _require_text(self.session_id, "session_id")
        if not isinstance(self.phase, OrchestrationPhase):
            raise ValueError("phase must be an OrchestrationPhase")
        object.__setattr__(self, "tasks", tuple(self.tasks))
        if any(not isinstance(item, TaskStateView) for item in self.tasks):
            raise ValueError("tasks must contain TaskStateView values")

    @property
    def task_map(self) -> dict[str, TaskStateView]:
        return {item.task_id: item for item in self.tasks}

    @property
    def waiting_task_ids(self) -> tuple[str, ...]:
        return tuple(
            item.task_id for item in self.tasks
            if item.status in {AgentTaskStatus.WAITING_HUMAN, AgentTaskStatus.WAITING_CLIENT}
        )

    @property
    def completed(self) -> bool:
        terminal = {
            AgentTaskStatus.SUCCEEDED,
            AgentTaskStatus.FAILED,
            AgentTaskStatus.CANCELLED,
            AgentTaskStatus.SKIPPED,
        }
        return all(item.status in terminal for item in self.tasks)


@dataclass(frozen=True, slots=True)
class OrchestrationResult:
    run_id: str
    session_id: str
    phase: OrchestrationPhase
    dag: AgentTaskDAG | None
    task_results: tuple[TaskResult, ...]
    aggregation: AggregationReport | None
    replan_records: tuple[ReplanRecord, ...]
    final_answer: str | None
    used_orchestration: bool
    plan_records: tuple[PlanRecord, ...] = ()
    fallback_reason: str | None = None
    error_code: str | None = None
    error_message: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require_text(self.run_id, "run_id")
        _require_text(self.session_id, "session_id")
        if not isinstance(self.phase, OrchestrationPhase):
            raise ValueError("phase must be an OrchestrationPhase")
        if self.dag is not None and (not isinstance(self.dag, AgentTaskDAG) or self.dag.run_id != self.run_id):
            raise ValueError("dag must belong to the same run")
        object.__setattr__(self, "task_results", tuple(self.task_results))
        if any(not isinstance(item, TaskResult) for item in self.task_results):
            raise ValueError("task_results must contain TaskResult values")
        if any(item.run_id != self.run_id for item in self.task_results):
            raise ValueError("task results must belong to the same run")
        if self.aggregation is not None and not isinstance(self.aggregation, AggregationReport):
            raise ValueError("aggregation must be an AggregationReport")
        object.__setattr__(self, "replan_records", tuple(self.replan_records))
        if any(not isinstance(item, ReplanRecord) for item in self.replan_records):
            raise ValueError("replan_records must contain ReplanRecord values")
        object.__setattr__(self, "plan_records", tuple(self.plan_records))
        if any(not isinstance(item, PlanRecord) for item in self.plan_records):
            raise ValueError("plan_records must contain PlanRecord values")
        if not isinstance(self.used_orchestration, bool):
            raise ValueError("used_orchestration must be a boolean")
        if self.final_answer is not None and (not isinstance(self.final_answer, str) or not self.final_answer.strip()):
            raise ValueError("final_answer must be a non-empty string when provided")
        if self.fallback_reason is not None:
            _require_text(self.fallback_reason, "fallback_reason")
        if self.error_code is not None:
            _require_text(self.error_code, "error_code")
        if self.error_message is not None:
            _require_text(self.error_message, "error_message")
        if self.phase == OrchestrationPhase.COMPLETE and not self._valid_text(self.final_answer):
            raise ValueError("completed orchestration requires final_answer")
        if self.phase in {OrchestrationPhase.FAIL, OrchestrationPhase.CANCEL} and not self._valid_text(self.error_code):
            raise ValueError("failed or cancelled orchestration requires error_code")
        object.__setattr__(self, "metadata", _freeze_mapping(self.metadata))

    @staticmethod
    def _valid_text(value: Any) -> bool:
        return isinstance(value, str) and bool(value.strip())


class IdempotentTaskHandler:
    """Caches one agent execution per (run_id, task_id, retry_count)."""

    def __init__(self, dispatcher: Any):
        self._dispatcher = dispatcher
        self._guard = asyncio.Lock()
        self._attempts: dict[tuple[str, str, int], dict[str, Any]] = {}

    @property
    def attempt_keys(self) -> frozenset[tuple[str, str, int]]:
        return frozenset(self._attempts)

    async def __call__(self, task: AgentTask) -> TaskExecutionOutcome:
        key = (task.run_id, task.task_id, task.retry_count)
        async with self._guard:
            entry = self._attempts.setdefault(key, {"lock": asyncio.Lock(), "outcome": None})
        async with entry["lock"]:
            if entry["outcome"] is not None:
                return entry["outcome"]
            outcome = await self._dispatcher.dispatch(task)
            entry["outcome"] = outcome
            return outcome


class ResourceBoundTaskHandler:
    """Holds task-scoped resource locks around the dispatcher execution."""

    def __init__(self, handler: Callable[[AgentTask], Awaitable[TaskExecutionOutcome]], locks: Any):
        self._handler = handler
        self._locks = locks

    async def __call__(self, task: AgentTask) -> TaskExecutionOutcome:
        async with AsyncExitStack() as stack:
            for tag in task.resource_tags:
                await stack.enter_async_context(self._locks.acquire(tag))
            return await self._handler(task)


class MultiAgentOrchestrator:
    """Coordinates planning, dispatch, aggregation and completion for a single run.

    The orchestrator owns lifecycle transitions only. It does not execute agent
    business logic, does not access HTTP request/response objects, and does not
    bypass Host services for run/message persistence.
    """

    def __init__(
        self,
        policy: OrchestrationPolicy | None = None,
        *,
        planner: PlanGenerator | None = None,
        dispatcher: Any = None,
        scheduler: TaskDAGScheduler | None = None,
        pending_registry: Any = None,
        observability: Any = None,
        resource_locks: Any = None,
        session_id: str = "",
        state_persister: Callable[[OrchestrationInput, AgentTaskDAG], Any] | None = None,
    ):
        self._policy_override = policy
        self._default_policy = policy or OrchestrationPolicy()
        self._planner = planner
        self._dispatcher = dispatcher
        self._scheduler = scheduler
        self._run_schedulers: dict[str, TaskDAGScheduler] = {}
        self._run_deadlines: dict[str, float] = {}
        self._run_operations: dict[str, asyncio.Task] = {}
        self._cleanup_errors: list[dict[str, str]] = []
        self._pending_registry = pending_registry
        self._observability = observability
        self._resource_locks = resource_locks
        self._session_id = session_id
        self._state_persister = state_persister
        self._phase = OrchestrationPhase.PLAN
        self._phase_history: list[OrchestrationPhase] = [OrchestrationPhase.PLAN]
        self._replan_records: list[ReplanRecord] = []
        self._plan_records: list[PlanRecord] = []
        self._dag: AgentTaskDAG | None = None
        self._execution: TaskDAGExecution | None = None
        self._run_state: OrchestrationRunState | None = None
        self._last_handler: IdempotentTaskHandler | None = None

    @property
    def phase(self) -> OrchestrationPhase:
        return self._phase

    @property
    def phase_history(self) -> tuple[OrchestrationPhase, ...]:
        return tuple(self._phase_history)

    @property
    def replan_records(self) -> tuple[ReplanRecord, ...]:
        return tuple(self._replan_records)

    @property
    def plan_records(self) -> tuple[PlanRecord, ...]:
        return tuple(self._plan_records)

    @property
    def last_plan_record(self) -> PlanRecord | None:
        return self._plan_records[-1] if self._plan_records else None

    @property
    def dag(self) -> AgentTaskDAG | None:
        return self._dag

    @property
    def execution(self) -> TaskDAGExecution | None:
        return self._execution

    @property
    def run_state(self) -> OrchestrationRunState | None:
        return self._run_state

    @property
    def dispatch_handler(self) -> IdempotentTaskHandler | None:
        return self._last_handler

    @property
    def dispatcher(self) -> Any:
        return self._dispatcher

    @property
    def scheduler(self) -> TaskDAGScheduler | None:
        return self._scheduler

    def _policy_for(self, input_data: OrchestrationInput) -> OrchestrationPolicy:
        return self._policy_override or input_data.policy

    async def _cancel_scheduled_run(
        self,
        input_data: OrchestrationInput,
        dag: AgentTaskDAG | None,
        target_phase: OrchestrationPhase,
    ) -> TaskDAGExecution | None:
        operation = self._run_operations.get(input_data.run_id)
        current = asyncio.current_task()
        if operation is not None and operation is not current and not operation.done():
            operation.cancel()
            try:
                async with asyncio.timeout(10):
                    await operation
            except asyncio.CancelledError:
                if current is not None and current.cancelling():
                    raise
            except Exception as error:
                self._cleanup_errors.append({
                    "run_id": input_data.run_id,
                    "operation": "wait_for_orchestration_operation",
                    "error": f"{type(error).__name__}: {error}",
                })
                if isinstance(error, TimeoutError):
                    raise RuntimeError("orchestration operation did not stop before the cleanup timeout") from error
        scheduler = self._scheduler_for(input_data, self._policy_for(input_data))
        execution = await scheduler.cancel_run(input_data.run_id, dag or self._dag)
        for error in getattr(scheduler, "cleanup_errors", ()):
            if error not in self._cleanup_errors:
                self._cleanup_errors.append(dict(error))
        for error in getattr(self._dispatcher, "cleanup_errors", ()):
            if error not in self._cleanup_errors:
                self._cleanup_errors.append(dict(error))
        if execution is not None:
            self._dag = execution.dag
            self._execution = execution
        if self._phase not in _TERMINAL_PHASES and self.can_transition(target_phase):
            self.transition_to(target_phase)
        self._run_deadlines.pop(input_data.run_id, None)
        if self._dag is not None:
            self._sync_run_state(input_data, self._dag)
        emit_run = getattr(self._observability, "emit_run", None)
        if callable(emit_run) and target_phase == OrchestrationPhase.CANCEL:
            await emit_run(
                "run_cancelled",
                input_data.run_id,
                input_data.session_id,
                phase=target_phase.value,
                error_code="cancelled",
            )
        elif callable(emit_run) and target_phase == OrchestrationPhase.FAIL:
            await emit_run(
                "run_failed",
                input_data.run_id,
                input_data.session_id,
                phase=target_phase.value,
                error_code="deadline_exceeded",
            )
        return execution

    async def _await_run_deadline(
        self,
        input_data: OrchestrationInput,
        operation: Awaitable[Any],
        dag: AgentTaskDAG | None = None,
    ) -> Any:
        loop = asyncio.get_running_loop()
        deadline = self._run_deadlines.setdefault(
            input_data.run_id,
            loop.time() + self._policy_for(input_data).total_timeout_seconds,
        )
        if self.is_cancelled(input_data):
            await self._cancel_scheduled_run(input_data, dag, OrchestrationPhase.CANCEL)
            raise OrchestrationError("orchestration cancelled", phase=self._phase, code="cancelled")
        task = asyncio.create_task(operation)
        self._run_operations[input_data.run_id] = task
        cancel_waiter = None
        waiters = {task}
        if isinstance(input_data.cancel_signal, asyncio.Event):
            cancel_waiter = asyncio.create_task(input_data.cancel_signal.wait())
            waiters.add(cancel_waiter)
        try:
            done, _ = await asyncio.wait(
                waiters,
                timeout=max(0.0, deadline - loop.time()),
                return_when=asyncio.FIRST_COMPLETED,
            )
            if task in done:
                return await task
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            if cancel_waiter is not None and cancel_waiter in done:
                await self._cancel_scheduled_run(input_data, dag, OrchestrationPhase.CANCEL)
                raise OrchestrationError("orchestration cancelled", phase=self._phase, code="cancelled")
            await self._cancel_scheduled_run(input_data, dag, OrchestrationPhase.FAIL)
            raise OrchestrationError("orchestration deadline exceeded", phase=self._phase, code="deadline_exceeded")
        except asyncio.CancelledError:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            if self._phase not in _TERMINAL_PHASES:
                await self._cancel_scheduled_run(input_data, dag, OrchestrationPhase.CANCEL)
            raise
        finally:
            if self._run_operations.get(input_data.run_id) is task:
                self._run_operations.pop(input_data.run_id, None)
            if cancel_waiter is not None:
                cancel_waiter.cancel()
                await asyncio.gather(cancel_waiter, return_exceptions=True)

    @property
    def cleanup_errors(self) -> tuple[Mapping[str, str], ...]:
        return tuple(dict(item) for item in self._cleanup_errors)

    def _schedule_run_event(self, event_type: str, input_data: OrchestrationInput, **metadata: Any) -> None:
        emit = getattr(self._observability, "emit_run", None)
        if not callable(emit):
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        loop.create_task(emit(event_type, input_data.run_id, input_data.session_id, **metadata))

    def _sync_run_state(self, input_data: OrchestrationInput, dag: AgentTaskDAG | None = None) -> None:
        active = dag if dag is not None else self._dag
        if active is None:
            self._run_state = None
            return
        self._run_state = OrchestrationRunState(
            run_id=input_data.run_id,
            session_id=input_data.session_id,
            phase=self._phase,
            tasks=tuple(TaskStateView.from_task(task) for task in active.tasks),
        )

    def can_transition(self, target: OrchestrationPhase) -> bool:
        return target in _ALLOWED_PHASE_TRANSITIONS[self._phase]

    def transition_to(self, target: OrchestrationPhase) -> OrchestrationPhase:
        if not isinstance(target, OrchestrationPhase):
            raise ValueError("target phase must be an OrchestrationPhase")
        if not self.can_transition(target):
            raise OrchestrationError(
                f"invalid orchestration phase transition: {self._phase.value} -> {target.value}",
                phase=self._phase,
                code="invalid_phase_transition",
            )
        self._phase = target
        self._phase_history.append(target)
        return target

    def is_cancelled(self, input_data: OrchestrationInput) -> bool:
        signal = input_data.cancel_signal
        if signal is None:
            return False
        if isinstance(signal, asyncio.Event):
            return signal.is_set()
        value = signal()
        if isinstance(value, Awaitable):
            raise OrchestrationError(
                "cancel_signal callable must be synchronous",
                phase=self._phase,
                code="invalid_cancel_signal",
            )
        return bool(value)

    def select_execution_mode(self, input_data: OrchestrationInput, planned_task_count: int = 1) -> str:
        if not isinstance(input_data, OrchestrationInput):
            raise ValueError("input_data must be an OrchestrationInput")
        if isinstance(planned_task_count, bool) or not isinstance(planned_task_count, int) or planned_task_count < 0:
            raise ValueError("planned_task_count must be a non-negative integer")
        policy = self._policy_for(input_data)
        if not policy.enabled:
            return "single_agent"
        if len(input_data.allowed_agent_names) < 2:
            return "single_agent"
        if planned_task_count < policy.min_tasks_for_orchestration:
            return "single_agent"
        return "multi_agent"

    def should_orchestrate(self, input_data: OrchestrationInput, planned_task_count: int) -> bool:
        return self.select_execution_mode(input_data, planned_task_count) == "multi_agent"

    def begin_replan(
        self,
        reason: str,
        *,
        failed_task_ids: Sequence[str] = (),
        metadata: Mapping[str, Any] | None = None,
        max_replans: int = 100,
    ) -> ReplanRecord:
        if self._phase in _TERMINAL_PHASES:
            raise OrchestrationError(
                f"cannot replan from terminal phase: {self._phase.value}",
                phase=self._phase,
                code="terminal_phase",
            )
        if isinstance(max_replans, bool) or not isinstance(max_replans, int) or max_replans < 0:
            raise ValueError("max_replans must be a non-negative integer")
        if len(self._replan_records) >= max_replans:
            raise OrchestrationError("replan limit exceeded", phase=self._phase, code="replan_limit_exceeded")
        previous = self._phase
        self.transition_to(OrchestrationPhase.REPLAN)
        record = ReplanRecord(
            version=len(self._replan_records) + 1,
            reason=reason,
            previous_phase=previous,
            failed_task_ids=tuple(failed_task_ids),
            metadata=metadata or {},
        )
        self._replan_records.append(record)
        return record

    async def replan(
        self,
        input_data: OrchestrationInput,
        dag: AgentTaskDAG,
        reason: str,
        *,
        failed_task_ids: Sequence[str] | None = None,
        failure_reasons: Mapping[str, str] | None = None,
    ) -> AgentTaskDAG:
        self._ensure_not_terminal()
        if self._phase not in {OrchestrationPhase.AGGREGATE, OrchestrationPhase.VALIDATE}:
            raise OrchestrationError(
                f"cannot replan from phase: {self._phase.value}",
                phase=self._phase,
                code="invalid_replan_phase",
            )
        if not isinstance(dag, AgentTaskDAG) or dag.run_id != input_data.run_id:
            raise ValueError("dag must belong to the same run")
        if any(task.status in {AgentTaskStatus.RUNNING, AgentTaskStatus.WAITING_HUMAN, AgentTaskStatus.WAITING_CLIENT} for task in dag.tasks):
            raise OrchestrationError("cannot replan while tasks are running or waiting", phase=self._phase, code="run_not_paused")
        if any(
            task.status != AgentTaskStatus.SUCCEEDED
            and task.input.get("effect") in {"idempotent_write", "non_idempotent_write"}
            and task.side_effect_state in {"uncertain", "committed"}
            for task in dag.tasks
        ):
            raise OrchestrationError("external side effects require reconciliation before replanning", phase=self._phase, code="side_effect_reconciliation_required")

        policy = self._policy_for(input_data)
        task_map = dag.task_map
        failure_reasons = dict(failure_reasons or {})
        requested_failures = tuple(failed_task_ids or (
            task.task_id for task in dag.tasks
            if task.status in {AgentTaskStatus.FAILED, AgentTaskStatus.SKIPPED, AgentTaskStatus.CANCELLED}
            and task.input.get("required", True) is not False
        ))
        if not requested_failures or any(task_id not in task_map for task_id in requested_failures):
            raise OrchestrationError("replan requires known failed task IDs", phase=self._phase, code="replan_targets_missing")
        for task_id in requested_failures:
            task = task_map[task_id]
            if task.status not in {AgentTaskStatus.FAILED, AgentTaskStatus.SKIPPED, AgentTaskStatus.CANCELLED} and not (
                task.status == AgentTaskStatus.SUCCEEDED and task_id in failure_reasons
            ):
                raise OrchestrationError(f"task {task_id} is not in a failed state", phase=self._phase, code="invalid_replan_target")
            assessment = TaskFailurePolicy.assess(task, error=task.error or failure_reasons.get(task_id))
            if assessment.disposition != TaskFailureDisposition.REPLAN:
                raise OrchestrationError(
                    f"task {task_id} is not eligible for replanning: {assessment.disposition.value}",
                    phase=self._phase,
                    code="failure_not_replanable",
                )

        completed = tuple(
            task for task in dag.tasks
            if task.status == AgentTaskStatus.SUCCEEDED and task.task_id not in requested_failures
        )
        unfinished = tuple(
            task for task in dag.tasks
            if (task.status != AgentTaskStatus.SUCCEEDED or task.task_id in requested_failures)
            and task.input.get("required", True) is not False
        )
        if not unfinished:
            raise OrchestrationError("no required unfinished tasks remain", phase=self._phase, code="no_unfinished_tasks")

        _, base_planning_policy = build_plan_context(input_data, policy)
        remaining_task_budget = int(base_planning_policy["max_tasks"]) - len(completed)
        started_at = min((task.created_at for task in dag.tasks), default=datetime.now(timezone.utc))
        elapsed = max(0.0, (datetime.now(timezone.utc) - started_at).total_seconds())
        remaining_timeout = min(
            float(base_planning_policy["max_total_timeout_seconds"]) - elapsed,
            float(base_planning_policy["max_total_timeout_seconds"]) - sum(task.timeout_seconds for task in completed),
        )
        configured_attempts = int(base_planning_policy.get("max_total_attempts", 24))
        attempts_used = sum(
            task.retry_count + (
                1 if task.status in {AgentTaskStatus.SUCCEEDED, AgentTaskStatus.CANCELLED} else 0
            )
            for task in dag.tasks
            if task.started_at is not None
        )
        remaining_attempts = configured_attempts - attempts_used
        remaining_budget = {
            "max_tasks": remaining_task_budget,
            "max_total_timeout_seconds": remaining_timeout,
            "max_total_attempts": remaining_attempts,
        }
        if remaining_task_budget < 1 or remaining_timeout <= 0 or remaining_attempts < 1:
            raise OrchestrationError("replan execution budget is exhausted", phase=self._phase, code="replan_budget_exhausted")

        completed_results = []
        if completed:
            loader_factory = getattr(self._dispatcher, "result_loader", None)
            loader = loader_factory() if callable(loader_factory) else None
            if not callable(loader):
                raise OrchestrationError("completed task result loader is unavailable", phase=self._phase, code="replan_result_loader_missing")
            for task in completed:
                if not task.result_ref:
                    raise OrchestrationError(f"completed task {task.task_id} has no result reference", phase=self._phase, code="replan_result_missing")
                output = loader(task.result_ref)
                output = await output if inspect.isawaitable(output) else output
                if (
                    output is None
                    or getattr(output, "run_id", None) != dag.run_id
                    or getattr(output, "task_id", None) != task.task_id
                    or getattr(output, "result_ref", None) != task.result_ref
                ):
                    raise OrchestrationError(f"completed task result {task.task_id} is unavailable or mismatched", phase=self._phase, code="replan_result_missing")
                safe_output = redact_persisted_data(output.value)
                encoded = json.dumps(safe_output, ensure_ascii=False, default=str)
                if len(encoded.encode("utf-8")) > 8192:
                    safe_output = {"truncated": True, "result_ref": task.result_ref}
                completed_results.append({
                    "task_id": task.task_id,
                    "agent_name": task.agent_name,
                    "result_ref": task.result_ref,
                    "output": safe_output,
                })

        unfinished_tasks = [
            {
                "task_id": task.task_id,
                "agent_name": task.agent_name,
                "description": str(task.input.get("description") or ""),
                "status": task.status.value,
                "error": task.error or failure_reasons.get(task.task_id),
                "required": True,
            }
            for task in unfinished
        ]
        metadata = dict(input_data.metadata)
        planning_policy = dict(metadata.get("planning_policy") or {})
        planning_policy.update(remaining_budget)
        metadata["planning_policy"] = planning_policy
        metadata["replan_context"] = {
            "reason": reason,
            "failed_task_ids": list(requested_failures),
            "completed_results": completed_results,
            "unfinished_tasks": unfinished_tasks,
            "remaining_budget": remaining_budget,
            "previous_plan_version": len(self._plan_records),
            "instructions": "Only plan unfinished required work. Reuse completed outputs. Never repeat completed tasks or external side effects.",
        }
        self.begin_replan(
            reason,
            failed_task_ids=requested_failures,
            metadata={
                "before_plan_version": len(self._plan_records),
                "after_plan_version": len(self._plan_records) + 1,
                "remaining_budget": remaining_budget,
            },
            max_replans=policy.max_replans,
        )
        replan_input = replace(input_data, metadata=metadata)
        replacement = await self.plan(replan_input)
        if replacement is None:
            raise OrchestrationError("planner did not produce a replacement plan", phase=self._phase, code="replan_unavailable")
        validated = await self.validate(replan_input, replacement)
        completed_by_id = {task.task_id: task for task in completed}
        collisions = set(completed_by_id).intersection(validated.task_map)
        for task_id in collisions:
            previous = completed_by_id[task_id]
            candidate = validated.task_map[task_id]
            if (
                previous.agent_name != candidate.agent_name
                or dict(previous.input) != dict(candidate.input)
                or previous.dependencies != candidate.dependencies
                or dict(previous.output_schema) != dict(candidate.output_schema)
            ):
                raise PlanValidationError(f"replan attempted to change a completed task: {task_id}")
        unfinished_tasks = tuple(task for task in validated.tasks if task.task_id not in collisions)
        if not unfinished_tasks:
            raise OrchestrationError("replacement plan contains no unfinished tasks", phase=self._phase, code="replan_empty")
        combined = AgentTaskDAG(input_data.run_id, (*completed, *unfinished_tasks))
        full_context, full_policy = build_plan_context(input_data, policy)
        self._validate_dag(input_data, combined, full_context, full_policy)
        if self._plan_records:
            record = self._plan_records[-1]
            normalized = serialize_dag(
                combined,
                record.version,
                change_reason="replan",
                reasoning=str(record.normalized_plan.get("reasoning") or ""),
                model_id=record.model_id,
                policy_version=record.policy_version,
                decision_reason=record.normalized_plan.get("decision_reason"),
            )
            self._plan_records[-1] = replace(record, normalized_plan=normalized)
        self._dag = combined
        self._execution = TaskDAGExecution(combined)
        self._sync_run_state(input_data, combined)
        return combined

    async def plan(self, input_data: OrchestrationInput) -> AgentTaskDAG | None:
        self._ensure_not_terminal()
        if self._phase == OrchestrationPhase.REPLAN:
            self.transition_to(OrchestrationPhase.PLAN)
        elif self._phase != OrchestrationPhase.PLAN:
            raise OrchestrationError(
                f"cannot plan from phase: {self._phase.value}",
                phase=self._phase,
                code="invalid_plan_phase",
            )
        if self.is_cancelled(input_data):
            raise OrchestrationError("orchestration cancelled", phase=self._phase, code="cancelled")

        policy = self._policy_for(input_data)
        is_replan = isinstance(input_data.metadata.get("replan_context"), Mapping)
        context, planning_policy = build_plan_context(input_data, policy)
        version = len(self._plan_records) + 1
        policy_version = str(input_data.context_snapshot.policy_version)

        if not policy.enabled:
            if not policy.allow_single_agent_fallback:
                raise OrchestrationError(
                    "orchestration_disabled",
                    phase=self._phase,
                    code="orchestration_disabled",
                )
            self._record_fallback(
                input_data,
                version,
                {},
                (),
                "orchestration_disabled",
                policy_version=policy_version,
            )
            return None
        if len(input_data.allowed_agent_names) < 2 and not is_replan:
            if not policy.allow_single_agent_fallback:
                raise OrchestrationError(
                    "insufficient_allowed_agents",
                    phase=self._phase,
                    code="insufficient_allowed_agents",
                )
            self._record_fallback(
                input_data,
                version,
                {},
                (),
                "insufficient_allowed_agents",
                policy_version=policy_version,
            )
            return None
        if self._planner is None:
            raise OrchestrationError(
                "planner is not configured",
                phase=self._phase,
                code="planner_not_configured",
            )

        attempts: list[PlanAttempt] = []
        feedback: str | None = None
        previous_plan: Mapping[str, Any] | None = None
        max_attempts = policy.max_validation_repairs + 1

        for attempt_number in range(1, max_attempts + 1):
            if self.is_cancelled(input_data):
                raise OrchestrationError("orchestration cancelled", phase=self._phase, code="cancelled")
            request = PlanRequest(
                run_id=input_data.run_id,
                session_id=input_data.session_id,
                original_query=input_data.original_query,
                attempt=attempt_number,
                runtime_context=context,
                available_agents=tuple(
                    {
                        "name": descriptor.name,
                        "description": descriptor.description,
                        "capabilities": descriptor.capabilities,
                        "allowed": descriptor.allowed,
                        "metadata": descriptor.metadata,
                    }
                    for descriptor in input_data.available_agents
                ),
                planning_policy=planning_policy,
                llm_budget=input_data.llm_budget,
                feedback=feedback,
                previous_plan=previous_plan,
            )
            try:
                output = await self._await_run_deadline(input_data, invoke_plan_generator(self._planner, request))
            except OrchestrationError:
                raise
            except PlanGenerationError as error:
                reason = f"{error.code}: {error.message}"
                attempts.append(PlanAttempt(attempt_number, "rejected", None, {}, reason))
                previous_plan = {}
                feedback = f"Planner output was rejected: {reason}. Return a corrected plan only."
                continue
            except Exception as error:
                reason = f"planner_error: {type(error).__name__}: {error}"
                attempts.append(PlanAttempt(attempt_number, "rejected", None, {}, reason))
                previous_plan = {}
                feedback = f"Planner output was rejected: {reason}. Return a corrected plan only."
                continue

            raw_plan = dict(output.data)
            safe_raw_plan = redact_persisted_data(raw_plan)
            if output.fallback_reason is not None:
                attempts.append(PlanAttempt(
                    attempt_number,
                    "fallback",
                    output.model_id,
                    safe_raw_plan,
                    output.fallback_reason,
                ))
                planner_completion = output.fallback_reason in {
                    "planner_completed",
                    "planner_clarification",
                }
                if not planner_completion and not policy.allow_single_agent_fallback:
                    raise OrchestrationError(
                        output.fallback_reason,
                        phase=self._phase,
                        code="single_agent_fallback_disabled",
                    )
                self._record_fallback(
                    input_data,
                    version,
                    raw_plan,
                    tuple(attempts),
                    output.fallback_reason,
                    model_id=output.model_id,
                    final_answer=output.final_answer,
                    policy_version=policy_version,
                    decision_reason=output.metadata.get("decision_reason"),
                )
                return None

            try:
                dag = self._validate_plan_data(input_data, raw_plan, context, planning_policy)
            except PlanValidationError as error:
                reason = str(error)
                attempts.append(PlanAttempt(
                    attempt_number,
                    "rejected",
                    output.model_id,
                    safe_raw_plan,
                    reason,
                ))
                previous_plan = raw_plan
                feedback = f"Plan validation failed: {reason}. Return a corrected plan only."
                continue

            if not is_replan and not self.should_orchestrate(input_data, len(dag.tasks)):
                reason = "below_min_tasks"
                attempts.append(PlanAttempt(
                    attempt_number,
                    "rejected",
                    output.model_id,
                    safe_raw_plan,
                    reason,
                ))
                if not policy.allow_single_agent_fallback:
                    raise OrchestrationError(reason, phase=self._phase, code=reason)
                self._record_fallback(
                    input_data,
                    version,
                    raw_plan,
                    tuple(attempts),
                    reason,
                    model_id=output.model_id,
                    policy_version=policy_version,
                )
                return None

            if not is_replan and policy.require_parallel_benefit and self._parallel_width(dag) < 2:
                reason = "no_parallel_benefit"
                attempts.append(PlanAttempt(
                    attempt_number,
                    "rejected",
                    output.model_id,
                    safe_raw_plan,
                    reason,
                ))
                if not policy.allow_single_agent_fallback:
                    raise OrchestrationError(reason, phase=self._phase, code=reason)
                self._record_fallback(
                    input_data,
                    version,
                    raw_plan,
                    tuple(attempts),
                    reason,
                    model_id=output.model_id,
                    policy_version=policy_version,
                )
                return None

            attempts.append(PlanAttempt(attempt_number, "accepted", output.model_id, safe_raw_plan))
            decision_reason = output.metadata.get("decision_reason") or raw_plan.get("decision_reason")
            if decision_reason not in {
                "parallel_independent_work",
                "dependency_required",
                "replan_unfinished_work",
            }:
                decision_reason = (
                    "replan_unfinished_work"
                    if is_replan
                    else "parallel_independent_work"
                    if self._parallel_width(dag) >= 2
                    else "dependency_required"
                    if any(task.dependencies for task in dag.tasks)
                    else None
                )
            change_reason = str(raw_plan.get("change_reason") or (
                "initial_plan" if version == 1 else "replan"
            ))
            normalized = serialize_dag(
                dag,
                version,
                change_reason=change_reason,
                reasoning=str(raw_plan.get("reasoning") or ""),
                model_id=output.model_id,
                policy_version=policy_version,
                decision_reason=decision_reason,
            )
            self._plan_records.append(PlanRecord(
                run_id=input_data.run_id,
                session_id=input_data.session_id,
                version=version,
                raw_plan=safe_raw_plan,
                normalized_plan=normalized,
                model_id=output.model_id,
                attempts=tuple(attempts),
                policy_version=policy_version,
            ))
            self._dag = dag
            self.transition_to(OrchestrationPhase.VALIDATE)
            self._sync_run_state(input_data, dag)
            self._schedule_run_event(
                "plan_created" if version == 1 else "plan_revised",
                input_data,
                phase=self._phase.value,
                plan_version=version,
                task_count=len(dag.tasks),
                execution_mode="multi_agent",
                reason_code="initial_plan_accepted" if version == 1 else "replan_accepted",
                decision_reason=decision_reason,
                replan_count=len(self._replan_records),
            )
            return dag

        reason = "plan_validation_failed"
        if policy.allow_single_agent_fallback:
            self._record_fallback(
                input_data,
                version,
                previous_plan or {},
                tuple(attempts),
                reason,
                model_id=attempts[-1].model_id if attempts else None,
                policy_version=policy_version,
            )
            return None
        raise OrchestrationError(
            f"plan validation failed after {max_attempts} attempt(s)",
            phase=self._phase,
            code="invalid_plan",
        )

    async def validate(self, input_data: OrchestrationInput, dag: AgentTaskDAG) -> AgentTaskDAG:
        self._ensure_not_terminal()
        if self._phase != OrchestrationPhase.VALIDATE:
            raise OrchestrationError(
                f"cannot validate from phase: {self._phase.value}",
                phase=self._phase,
                code="invalid_validate_phase",
            )
        if self.is_cancelled(input_data):
            raise OrchestrationError("orchestration cancelled", phase=self._phase, code="cancelled")
        policy = self._policy_for(input_data)
        context, planning_policy = build_plan_context(input_data, policy)
        validated = self._validate_dag(input_data, dag, context, planning_policy)
        self._dag = validated
        self.transition_to(OrchestrationPhase.DISPATCH)
        self._sync_run_state(input_data, validated)
        return validated

    def _scheduler_for(
        self,
        input_data: OrchestrationInput,
        policy: OrchestrationPolicy,
    ) -> TaskDAGScheduler:
        session_id = self._session_id or input_data.session_id
        if self._scheduler is not None:
            self._scheduler.set_session_id(session_id)
            self._scheduler.set_state_persister(
                lambda dag: self._state_persister(input_data, dag)
                if self._state_persister is not None else None
            )
            return self._scheduler

        scheduler = self._run_schedulers.get(input_data.run_id)
        if scheduler is None:
            resource_available = None
            if self._resource_locks is not None:
                resource_available = lambda task: all(
                    self._resource_locks.available(tag) for tag in task.resource_tags
                )
            scheduler = TaskDAGScheduler(
                max_concurrency=policy.max_parallel_tasks,
                max_concurrency_per_agent=policy.max_parallel_tasks_per_agent,
                pending_registry=self._pending_registry,
                observability=self._observability,
                resource_available=resource_available,
                session_id=session_id,
            )
            self._run_schedulers[input_data.run_id] = scheduler
        else:
            scheduler.set_session_id(session_id)
        scheduler.set_state_persister(
            lambda dag: self._state_persister(input_data, dag)
            if self._state_persister is not None else None
        )
        return scheduler

    def _record_fallback(
        self,
        input_data: OrchestrationInput,
        version: int,
        raw_plan: Mapping[str, Any],
        attempts: tuple[PlanAttempt, ...],
        reason: str,
        *,
        model_id: str | None = None,
        final_answer: str | None = None,
        policy_version: str = "",
        decision_reason: str | None = None,
    ) -> PlanRecord:
        allowed_reasons = {
            "direct_answer",
            "clarification_required",
            "parallel_independent_work",
            "dependency_required",
            "replan_unfinished_work",
        }
        normalized_decision_reason = (
            decision_reason
            if isinstance(decision_reason, str) and decision_reason in allowed_reasons
            else {
                "planner_completed": "direct_answer",
                "planner_clarification": "clarification_required",
            }.get(reason)
        )
        record = PlanRecord(
            run_id=input_data.run_id,
            session_id=input_data.session_id,
            version=version,
            raw_plan=redact_persisted_data(raw_plan),
            normalized_plan={"decision_reason": normalized_decision_reason} if normalized_decision_reason else {},
            model_id=model_id,
            attempts=attempts,
            fallback_reason=reason,
            final_answer=final_answer,
            policy_version=policy_version,
        )
        self._plan_records.append(record)
        reason_code = {
            "planner_completed": "planner_completed",
            "planner_clarification": "planner_clarification",
            "orchestration_disabled": "orchestration_disabled",
            "insufficient_allowed_agents": "insufficient_allowed_agents",
            "below_min_tasks": "below_min_tasks",
            "plan_validation_failed": "plan_validation_failed",
        }.get(reason, "single_agent_fallback")
        self._schedule_run_event(
            "orchestration_fallback",
            input_data,
            phase=self._phase.value,
            plan_version=version,
            execution_mode="single_agent",
            reason_code=reason_code,
            fallback_reason=reason_code,
            decision_reason=normalized_decision_reason,
        )
        self._run_deadlines.pop(input_data.run_id, None)
        return record

    def _validate_plan_data(
        self,
        input_data: OrchestrationInput,
        raw_plan: Mapping[str, Any],
        context: Mapping[str, Any],
        planning_policy: Mapping[str, Any],
    ) -> AgentTaskDAG:
        dag = validate_plan(raw_plan, context, planning_policy, input_data.run_id)
        return self._validate_dag(input_data, dag, context, planning_policy)

    @staticmethod
    def _validate_dag(
        input_data: OrchestrationInput,
        dag: AgentTaskDAG,
        context: Mapping[str, Any],
        planning_policy: Mapping[str, Any],
    ) -> AgentTaskDAG:
        if dag.run_id != input_data.run_id:
            raise PlanValidationError("dag belongs to another run")
        max_tasks = int(planning_policy.get("max_tasks", input_data.policy.max_tasks))
        max_timeout = float(planning_policy.get("max_total_timeout_seconds", input_data.policy.total_timeout_seconds))
        max_task_timeout = float(planning_policy.get("max_task_timeout_seconds", 600))
        max_attempts = int(planning_policy.get("max_total_attempts", 24))
        allowed = set(input_data.allowed_agent_names)
        reverse = {name: agent_type for agent_type, name in AGENT_NAMES.items()}
        capabilities = [
            item for item in context.get("capabilities") or ()
            if isinstance(item, Mapping) and item.get("id")
        ]
        tool_agent_kinds = {"task_mcp": "mcp", "task_figma": "rest", "task_skill": "skill"}

        if not dag.tasks or len(dag.tasks) > max_tasks:
            raise PlanValidationError("plan task count is outside the allowed range")
        if sum(task.timeout_seconds for task in dag.tasks) > max_timeout:
            raise PlanValidationError("plan exceeds the total timeout budget")
        if sum(task.retry_policy.max_attempts for task in dag.tasks) > max_attempts:
            raise PlanValidationError("plan exceeds the retry attempt budget")

        for task in dag.tasks:
            if task.agent_name not in allowed and reverse.get(task.agent_name) not in allowed:
                raise PlanValidationError("task agent is not in the run allowlist")
            if task.timeout_seconds > max_task_timeout:
                raise PlanValidationError("task timeout exceeds the per-task limit")
            if not isinstance(task.output_schema, Mapping) or not task.output_schema.get("type"):
                raise PlanValidationError("task output schema is invalid")
            if task.input.get("execution_location") == "client" and not client_capability_allowed(task.input, context):
                raise PlanValidationError("client capability is not authorized for this task")
            capability_id = task.input.get("capability_id")
            expected_kind = tool_agent_kinds.get(task.agent_name)
            tool_name = task.input.get("tool_name")
            if (expected_kind is not None or tool_name is not None) and (
                not isinstance(capability_id, str)
                or not capability_id
                or not isinstance(tool_name, str)
                or not tool_name
            ):
                raise PlanValidationError(
                    "tool-backed task must reference a registered capability and tool name",
                    code="capability_not_registered",
                    details={"task_id": task.task_id, "agent_name": task.agent_name},
                )
            if capability_id:
                bound = next((item for item in capabilities if str(item.get("id")) == str(capability_id)), None)
                if bound is None:
                    raise PlanValidationError(
                        "task capability is not registered",
                        code="capability_not_registered",
                        details={"task_id": task.task_id, "capability_id": str(capability_id)},
                    )
                if (
                    (tool_name is not None and bound.get("name") != tool_name)
                    or (expected_kind is not None and str(bound.get("kind") or "").lower() != expected_kind)
                ):
                    raise PlanValidationError(
                        "task tool identity does not match the registered capability",
                        code="capability_identity_mismatch",
                        details={"task_id": task.task_id, "capability_id": str(capability_id)},
                    )
                if task.input.get("permission") != bound.get("permission"):
                    raise PlanValidationError(
                        "task permission does not match the registered capability",
                        code="capability_permission_mismatch",
                        details={"task_id": task.task_id, "capability_id": str(capability_id)},
                    )
                required_capability = task.input.get("required_capability")
                aliases = bound.get("capability_aliases") or ()
                if required_capability and required_capability not in {
                    str(capability_id),
                    bound.get("name"),
                    bound.get("permission"),
                    *aliases,
                }:
                    raise PlanValidationError(
                        "task required capability does not match the registered capability",
                        code="capability_identity_mismatch",
                        details={"task_id": task.task_id, "capability_id": str(capability_id)},
                    )
        return dag

    @staticmethod
    def _parallel_width(dag: AgentTaskDAG) -> int:
        depths: dict[str, int] = {}

        def depth(task_id: str, stack: tuple[str, ...]) -> int:
            if task_id in stack:
                raise PlanValidationError("dependency cycle")
            if task_id in depths:
                return depths[task_id]
            task = dag.task_map[task_id]
            value = 1 + max((depth(item, (*stack, task_id)) for item in task.dependencies), default=0)
            depths[task_id] = value
            return value

        counts: dict[int, int] = {}
        for task in dag.tasks:
            level = depth(task.task_id, ())
            counts[level] = counts.get(level, 0) + 1
        return max(counts.values(), default=0)

    async def dispatch(self, input_data: OrchestrationInput, dag: AgentTaskDAG) -> TaskDAGExecution:
        self._ensure_not_terminal()
        if self._phase != OrchestrationPhase.DISPATCH:
            raise OrchestrationError(
                f"cannot dispatch from phase: {self._phase.value}",
                phase=self._phase,
                code="invalid_dispatch_phase",
            )
        if self.is_cancelled(input_data):
            raise OrchestrationError("orchestration cancelled", phase=self._phase, code="cancelled")
        if not isinstance(dag, AgentTaskDAG) or dag.run_id != input_data.run_id:
            raise ValueError("dag must belong to the same run")
        if self._dispatcher is None or not callable(getattr(self._dispatcher, "dispatch", None)):
            raise OrchestrationError(
                "task dispatcher is not configured",
                phase=self._phase,
                code="dispatcher_not_configured",
            )

        policy = self._policy_for(input_data)
        scheduler = self._scheduler_for(input_data, policy)
        handler: Callable[[AgentTask], Awaitable[TaskExecutionOutcome]] = IdempotentTaskHandler(self._dispatcher)
        self._last_handler = handler
        if self._resource_locks is not None:
            handler = ResourceBoundTaskHandler(handler, self._resource_locks)

        execution = await self._await_run_deadline(input_data, scheduler.execute(dag, handler), dag)
        self._dag = execution.dag
        self._execution = execution
        if execution.waiting_task_ids or not execution.completed:
            self.transition_to(OrchestrationPhase.WAIT)
        else:
            self.transition_to(OrchestrationPhase.AGGREGATE)
        self._sync_run_state(input_data, execution.dag)
        return execution

    async def continue_dispatch(
        self,
        input_data: OrchestrationInput,
        dag: AgentTaskDAG,
    ) -> TaskDAGExecution:
        """Continue dispatching a partially completed DAG after pending resume."""
        if self._phase == OrchestrationPhase.WAIT:
            self.transition_to(OrchestrationPhase.RESUME)
            self.transition_to(OrchestrationPhase.DISPATCH)
        elif self._phase == OrchestrationPhase.RESUME:
            self.transition_to(OrchestrationPhase.DISPATCH)
        elif self._phase != OrchestrationPhase.DISPATCH:
            raise OrchestrationError(
                f"cannot continue dispatch from phase: {self._phase.value}",
                phase=self._phase,
                code="invalid_dispatch_phase",
            )
        if self.is_cancelled(input_data):
            raise OrchestrationError("orchestration cancelled", phase=self._phase, code="cancelled")
        if not isinstance(dag, AgentTaskDAG) or dag.run_id != input_data.run_id:
            raise ValueError("dag must belong to the same run")
        if self._dispatcher is None or not callable(getattr(self._dispatcher, "dispatch", None)):
            raise OrchestrationError("task dispatcher is not configured", phase=self._phase, code="dispatcher_not_configured")
        policy = self._policy_for(input_data)
        scheduler = self._scheduler_for(input_data, policy)
        handler: Callable[[AgentTask], Awaitable[TaskExecutionOutcome]] = IdempotentTaskHandler(self._dispatcher)
        self._last_handler = handler
        if self._resource_locks is not None:
            handler = ResourceBoundTaskHandler(handler, self._resource_locks)
        execution = await scheduler.execute(dag, handler)
        self._dag = execution.dag
        self._execution = execution
        if execution.waiting_task_ids or not execution.completed:
            self.transition_to(OrchestrationPhase.WAIT)
        else:
            self.transition_to(OrchestrationPhase.AGGREGATE)
        self._sync_run_state(input_data, execution.dag)
        return execution

    async def wait(
        self,
        input_data: OrchestrationInput,
        dag: AgentTaskDAG | None = None,
    ) -> TaskDAGExecution:
        self._ensure_not_terminal()
        if self._phase != OrchestrationPhase.WAIT:
            raise OrchestrationError(
                f"cannot wait from phase: {self._phase.value}",
                phase=self._phase,
                code="invalid_wait_phase",
            )
        active = dag or self._dag
        if not isinstance(active, AgentTaskDAG) or active.run_id != input_data.run_id:
            raise ValueError("dag must belong to the same run")
        execution = self._execution or TaskDAGExecution(active)
        self._dag = execution.dag
        self._execution = execution
        self._sync_run_state(input_data, execution.dag)
        if execution.waiting_task_ids or not execution.completed:
            return execution
        self.transition_to(OrchestrationPhase.AGGREGATE)
        self._sync_run_state(input_data, execution.dag)
        return execution

    async def prepare_validation_retry(
        self,
        input_data: OrchestrationInput,
        dag: AgentTaskDAG,
        task_ids: Sequence[str],
        failures: Mapping[str, str],
    ) -> AgentTaskDAG:
        self._ensure_not_terminal()
        if self._phase != OrchestrationPhase.AGGREGATE:
            raise OrchestrationError(
                f"cannot repair validation from phase: {self._phase.value}",
                phase=self._phase,
                code="invalid_validation_repair_phase",
            )
        if not task_ids:
            raise ValueError("validation repair requires at least one Task")
        scheduler = self._scheduler_for(input_data, self._policy_for(input_data))
        repaired = scheduler.retry_validation_failures(dag, task_ids, failures)
        self.transition_to(OrchestrationPhase.REPLAN)
        self.transition_to(OrchestrationPhase.VALIDATE)
        return await self.validate(input_data, repaired)

    def restore_state(
        self,
        input_data: OrchestrationInput,
        dag: AgentTaskDAG,
        phase: OrchestrationPhase = OrchestrationPhase.WAIT,
        plan_version: int = 1,
        replan_count: int = 0,
    ) -> AgentTaskDAG:
        if phase not in {OrchestrationPhase.WAIT, OrchestrationPhase.RESUME}:
            raise ValueError("restored orchestration phase must be waiting or resuming")
        if not isinstance(dag, AgentTaskDAG) or dag.run_id != input_data.run_id:
            raise ValueError("restored DAG belongs to another Run")
        policy = self._policy_for(input_data)
        if isinstance(plan_version, bool) or not isinstance(plan_version, int) or not 1 <= plan_version <= policy.max_replans + 1:
            raise ValueError("restored plan version is invalid")
        if isinstance(replan_count, bool) or not isinstance(replan_count, int) or not 0 <= replan_count <= policy.max_replans:
            raise ValueError("restored replan count is invalid")
        if plan_version != replan_count + 1:
            raise ValueError("restored plan version and replan count are inconsistent")
        context, planning_policy = build_plan_context(input_data, policy)
        validated = self._validate_dag(input_data, dag, context, planning_policy)
        now = datetime.now(timezone.utc)
        recovered = []
        for task in validated.tasks:
            if task.status == AgentTaskStatus.RUNNING:
                task_input = task.input if isinstance(task.input, Mapping) else {}
                effect = str(task_input.get("effect") or "")
                has_external_operation = bool(task_input.get("tool_name"))
                side_effect_state = (
                    "uncertain"
                    if effect in {"idempotent_write", "non_idempotent_write"}
                    or (has_external_operation and effect != "read")
                    or task.side_effect_state in {"committed", "uncertain"}
                    else "none"
                )
                task = replace(
                    task,
                    status=AgentTaskStatus.READY if side_effect_state == "none" else AgentTaskStatus.FAILED,
                    error=None if side_effect_state == "none" else "interrupted_execution_recovery",
                    finished_at=None if side_effect_state == "none" else now,
                    side_effect_state=side_effect_state,
                )
            recovered.append(task)
        restored = AgentTaskDAG(validated.run_id, tuple(recovered))
        self._plan_records = [
            PlanRecord(
                run_id=input_data.run_id,
                session_id=input_data.session_id,
                version=version,
                raw_plan={},
                normalized_plan={},
                model_id=None,
                attempts=(),
                fallback_reason="restored_from_snapshot",
            )
            for version in range(1, plan_version + 1)
        ]
        self._replan_records = [
            ReplanRecord(
                version=version,
                reason="restored_from_snapshot",
                previous_phase=OrchestrationPhase.REPLAN,
                metadata={"restored": True},
            )
            for version in range(1, replan_count + 1)
        ]
        self._dag = restored
        self._execution = TaskDAGExecution(restored)
        self._phase = phase
        self._phase_history.append(phase)
        self._sync_run_state(input_data, restored)
        return restored


    async def reconcile_pending_records(
        self,
        input_data: OrchestrationInput,
        dag: AgentTaskDAG,
        pending_records: Sequence[Any],
    ) -> AgentTaskDAG:
        if not isinstance(dag, AgentTaskDAG) or dag.run_id != input_data.run_id:
            raise ValueError("pending reconciliation DAG belongs to another Run")
        def record_value(record, key, default=None):
            return record.get(key, default) if isinstance(record, Mapping) else getattr(record, key, default)

        pending_by_id = {
            record_value(record, "pending_id"): record
            for record in pending_records
            if record_value(record, "pending_id")
        }
        updated_tasks = []
        changed = []
        for task in dag.tasks:
            pending = pending_by_id.get(task.pending_id)
            if pending is None or task.status not in {
                AgentTaskStatus.WAITING_HUMAN,
                AgentTaskStatus.WAITING_CLIENT,
            }:
                updated_tasks.append(task)
                continue
            pending_status = record_value(pending, "status")
            if pending_status == "cancelled":
                updated = task.transition(AgentTaskStatus.CANCELLED)
                event_type = "task_cancelled"
                error_code = None
            elif pending_status == "expired":
                outcome = record_value(pending, "task_outcome") or {}
                interrupted = outcome.get("error") == "claimed_action_interrupted"
                side_effect_state = outcome.get("side_effect_state") or task.side_effect_state
                error_code = "pending_interrupted" if interrupted else "pending_expired"
                updated = task.transition(
                    AgentTaskStatus.FAILED,
                    error=error_code,
                    side_effect_state=side_effect_state,
                )
                event_type = "task_failed"
            else:
                updated_tasks.append(task)
                continue
            updated_tasks.append(updated)
            changed.append((event_type, updated, error_code))
        if not changed:
            return dag
        reconciled = AgentTaskDAG(dag.run_id, tuple(updated_tasks))
        self._dag = reconciled
        self._execution = TaskDAGExecution(reconciled)
        self._sync_run_state(input_data, reconciled)
        for event_type, task, error_code in changed:
            if self._observability is not None:
                await self._observability.emit(
                    event_type,
                    task,
                    input_data.session_id,
                    error_code=error_code,
                    side_effect_state=task.side_effect_state,
                )
        return reconciled

    async def resume(
        self,
        input_data: OrchestrationInput,
        dag: AgentTaskDAG,
        *,
        pending_id: str,
        subject: str,
        decision: str,
        decision_id: str,
        handler: Callable[..., Awaitable[TaskExecutionOutcome]],
        result: Any = None,
    ) -> TaskDAGExecution:
        self._ensure_not_terminal()
        if self._phase != OrchestrationPhase.WAIT:
            raise OrchestrationError(
                f"cannot resume from phase: {self._phase.value}",
                phase=self._phase,
                code="invalid_resume_phase",
            )
        if not isinstance(dag, AgentTaskDAG) or dag.run_id != input_data.run_id:
            raise ValueError("dag must belong to the same run")
        scheduler = self._scheduler_for(input_data, self._policy_for(input_data))
        execution = await self._await_run_deadline(
            input_data,
            scheduler.resume_pending(
                dag,
                pending_id,
                subject,
                decision,
                decision_id,
                handler,
                result,
            ),
            dag,
        )
        self._dag = execution.dag
        self._execution = execution
        self.transition_to(OrchestrationPhase.RESUME)
        self._sync_run_state(input_data, execution.dag)
        return execution

    async def aggregate(self, input_data: OrchestrationInput, dag: AgentTaskDAG, task_results: Sequence[TaskResult]) -> AggregationReport:
        raise NotImplementedError("aggregate is implemented by AGORCH-008/AGORCH-013")

    async def verify(self, input_data: OrchestrationInput, report: AggregationReport) -> AggregationReport:
        raise NotImplementedError("verify is implemented by AGORCH-008/AGORCH-013")

    async def run(self, input_data: OrchestrationInput) -> OrchestrationResult:
        """Run the orchestration lifecycle.

        The concrete lifecycle is wired in AGORCH-003/004/010+. AGORCH-001 only
        defines the contract and state machine.
        """
        raise NotImplementedError("run lifecycle is wired by AGORCH-003/AGORCH-010")

    def complete(
        self,
        input_data: OrchestrationInput,
        *,
        dag: AgentTaskDAG | None,
        task_results: Sequence[TaskResult] = (),
        aggregation: AggregationReport | None = None,
        final_answer: str,
        used_orchestration: bool,
        plan_records: Sequence[PlanRecord] | None = None,
        fallback_reason: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> OrchestrationResult:
        self._ensure_not_terminal()
        self._run_deadlines.pop(input_data.run_id, None)
        self.transition_to(OrchestrationPhase.COMPLETE)
        self._schedule_run_event("run_completed", input_data, phase=self._phase.value, run_status="completed")
        return OrchestrationResult(
            run_id=input_data.run_id,
            session_id=input_data.session_id,
            phase=self._phase,
            dag=dag,
            task_results=tuple(task_results),
            aggregation=aggregation,
            replan_records=self.replan_records,
            final_answer=final_answer,
            used_orchestration=used_orchestration,
            plan_records=self.plan_records if plan_records is None else tuple(plan_records),
            fallback_reason=fallback_reason,
            metadata=metadata or {},
        )

    def fail(
        self,
        input_data: OrchestrationInput,
        *,
        code: str,
        message: str,
        dag: AgentTaskDAG | None = None,
        task_results: Sequence[TaskResult] = (),
        aggregation: AggregationReport | None = None,
        used_orchestration: bool = False,
        plan_records: Sequence[PlanRecord] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> OrchestrationResult:
        self._ensure_not_terminal()
        self._run_deadlines.pop(input_data.run_id, None)
        self.transition_to(OrchestrationPhase.FAIL)
        self._schedule_run_event("run_failed", input_data, phase=self._phase.value, error_code=code)
        return OrchestrationResult(
            run_id=input_data.run_id,
            session_id=input_data.session_id,
            phase=self._phase,
            dag=dag,
            task_results=tuple(task_results),
            aggregation=aggregation,
            replan_records=self.replan_records,
            final_answer=None,
            used_orchestration=used_orchestration,
            plan_records=self.plan_records if plan_records is None else tuple(plan_records),
            error_code=code,
            error_message=message,
            metadata=metadata or {},
        )

    async def cancel_execution(
        self,
        input_data: OrchestrationInput,
        dag: AgentTaskDAG | None = None,
        *,
        message: str = "orchestration cancelled",
    ) -> OrchestrationResult:
        self._ensure_not_terminal()
        execution = await self._cancel_scheduled_run(input_data, dag, OrchestrationPhase.CANCEL)
        return OrchestrationResult(
            run_id=input_data.run_id,
            session_id=input_data.session_id,
            phase=self._phase,
            dag=execution.dag if execution is not None else dag or self._dag,
            task_results=(),
            aggregation=None,
            replan_records=self.replan_records,
            final_answer=None,
            used_orchestration=True,
            plan_records=self.plan_records,
            error_code="cancelled",
            error_message=message,
            metadata={"cancelled_by": "host", "cleanup_errors": list(self.cleanup_errors)},
        )

    def cancel(
        self,
        input_data: OrchestrationInput,
        *,
        message: str = "orchestration cancelled",
        dag: AgentTaskDAG | None = None,
        task_results: Sequence[TaskResult] = (),
        aggregation: AggregationReport | None = None,
        used_orchestration: bool = False,
        plan_records: Sequence[PlanRecord] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> OrchestrationResult:
        self._ensure_not_terminal()
        scheduler = self._run_schedulers.get(input_data.run_id) or self._scheduler
        if input_data.run_id in self._run_operations or (scheduler is not None and (input_data.run_id in scheduler._run_tasks or scheduler._resume_tasks.get(input_data.run_id))):
            raise OrchestrationError("active Run cancellation requires await cancel_execution()", phase=self._phase, code="async_cancel_required")
        self._run_deadlines.pop(input_data.run_id, None)
        self.transition_to(OrchestrationPhase.CANCEL)
        self._schedule_run_event("run_cancelled", input_data, phase=self._phase.value, error_code="cancelled")
        return OrchestrationResult(
            run_id=input_data.run_id,
            session_id=input_data.session_id,
            phase=self._phase,
            dag=dag,
            task_results=tuple(task_results),
            aggregation=aggregation,
            replan_records=self.replan_records,
            final_answer=None,
            used_orchestration=used_orchestration,
            plan_records=self.plan_records if plan_records is None else tuple(plan_records),
            error_code="cancelled",
            error_message=message,
            metadata=metadata or {},
        )

    def _ensure_not_terminal(self) -> None:
        if self._phase in _TERMINAL_PHASES:
            raise OrchestrationError(
                f"orchestration is already terminal: {self._phase.value}",
                phase=self._phase,
                code="terminal_phase",
            )
