"""Planner integration contracts for the multi-agent orchestrator.

The planner stays behind a small typed boundary. Its output is always converted
to the existing ``AgentPlanValidator`` input shape and then to ``AgentTaskDAG``;
the orchestrator never accepts a second plan format.
"""

from __future__ import annotations

import inspect
import uuid
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from clients.agents.agent_base import AgentResult, AgentStatus
from clients.agents.plan_validator import AGENT_NAMES, AgentPlanValidator
from domain.runtime.task_dag import AgentTask, AgentTaskDAG, AgentTaskStatus, TaskRetryPolicy
from domain.sensitive_data import redact_persisted_data

if TYPE_CHECKING:
    from .orchestrator import OrchestrationInput, OrchestrationPolicy


_PLAN_ID_NAMESPACE = uuid.uuid5(uuid.NAMESPACE_URL, "local-llm-provider/orchestration/plan")
DAG_SNAPSHOT_SCHEMA_VERSION = 2
_REVERSE_AGENT_NAMES = {agent_name: agent_type for agent_type, agent_name in AGENT_NAMES.items()}
_DECISION_REASONS = frozenset({
    "direct_answer",
    "clarification_required",
    "single_task_delegation",
    "capability_unavailable",
    "parallel_independent_work",
    "dependency_required",
    "replan_unfinished_work",
})


def _validated_decision_reason(value: Any) -> str | None:
    return value if isinstance(value, str) and value in _DECISION_REASONS else None
_PLAN_TASK_FIELDS = frozenset({
    "task_id",
    "description",
    "agent_type",
    "tool_name",
    "skill_name",
    "execution_location",
    "arguments",
    "dependencies",
    "priority",
    "timeout_seconds",
    "retry_policy",
    "resource_tags",
    "model_id",
    "output_schema",
    "required",
})


class PlanGenerationError(RuntimeError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


def _require_text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _clone(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _clone(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_clone(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_clone(item) for item in value)
    if isinstance(value, set):
        return {_clone(item) for item in value}
    return value


def _freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_freeze(item) for item in value)
    if isinstance(value, tuple):
        return tuple(_freeze(item) for item in value)
    if isinstance(value, set):
        return frozenset(_freeze(item) for item in value)
    return value


def _redacted(value: Any) -> Any:
    return _freeze(redact_persisted_data(_clone(value)))


def _bounded_int(value: Any, low: int, high: int, default: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        parsed = default
    return min(max(parsed, low), high)


@dataclass(frozen=True, slots=True)
class PlanRequest:
    run_id: str
    session_id: str
    original_query: str
    attempt: int
    runtime_context: Mapping[str, Any]
    available_agents: tuple[Mapping[str, Any], ...]
    planning_policy: Mapping[str, Any]
    llm_budget: Any = None
    feedback: str | None = None
    previous_plan: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        _require_text(self.run_id, "run_id")
        _require_text(self.session_id, "session_id")
        _require_text(self.original_query, "original_query")
        if isinstance(self.attempt, bool) or not isinstance(self.attempt, int) or self.attempt < 1:
            raise ValueError("attempt must be a positive integer")
        object.__setattr__(self, "runtime_context", _freeze(self.runtime_context))
        object.__setattr__(self, "planning_policy", _freeze(self.planning_policy))
        object.__setattr__(
            self,
            "available_agents",
            tuple(_freeze(item) for item in self.available_agents),
        )
        if self.feedback is not None:
            _require_text(self.feedback, "feedback")
        if self.previous_plan is not None:
            object.__setattr__(self, "previous_plan", _redacted(self.previous_plan))


@dataclass(frozen=True, slots=True)
class PlanOutput:
    data: Mapping[str, Any] = field(default_factory=dict)
    model_id: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
    fallback_reason: str | None = None
    final_answer: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.data, Mapping):
            raise ValueError("plan data must be a mapping")
        object.__setattr__(self, "data", MappingProxyType(_clone(self.data)))
        object.__setattr__(self, "metadata", _freeze(self.metadata))
        if self.model_id is not None:
            _require_text(self.model_id, "model_id")
        if self.fallback_reason is not None:
            _require_text(self.fallback_reason, "fallback_reason")
        if self.final_answer is not None:
            _require_text(self.final_answer, "final_answer")


@dataclass(frozen=True, slots=True)
class PlanAttempt:
    attempt: int
    status: str
    model_id: str | None
    raw_plan: Mapping[str, Any]
    reason: str | None = None
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def __post_init__(self) -> None:
        if isinstance(self.attempt, bool) or not isinstance(self.attempt, int) or self.attempt < 1:
            raise ValueError("attempt must be a positive integer")
        if self.status not in {"generated", "accepted", "rejected", "fallback"}:
            raise ValueError("invalid plan attempt status")
        object.__setattr__(self, "raw_plan", _redacted(self.raw_plan))
        if self.reason is not None:
            _require_text(self.reason, "reason")
        if not isinstance(self.created_at, datetime) or self.created_at.tzinfo is None:
            raise ValueError("created_at must be timezone-aware")


@dataclass(frozen=True, slots=True)
class PlanRecord:
    run_id: str
    session_id: str
    version: int
    raw_plan: Mapping[str, Any]
    normalized_plan: Mapping[str, Any]
    model_id: str | None
    attempts: tuple[PlanAttempt, ...]
    fallback_reason: str | None = None
    final_answer: str | None = None
    policy_version: str = ""
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def __post_init__(self) -> None:
        _require_text(self.run_id, "run_id")
        _require_text(self.session_id, "session_id")
        if isinstance(self.version, bool) or not isinstance(self.version, int) or self.version < 1:
            raise ValueError("plan version must be a positive integer")
        object.__setattr__(self, "raw_plan", _redacted(self.raw_plan))
        object.__setattr__(self, "normalized_plan", _redacted(self.normalized_plan))
        object.__setattr__(self, "attempts", tuple(self.attempts))
        if any(not isinstance(item, PlanAttempt) for item in self.attempts):
            raise ValueError("attempts must contain PlanAttempt values")
        if self.fallback_reason is not None:
            _require_text(self.fallback_reason, "fallback_reason")
        if self.final_answer is not None:
            _require_text(self.final_answer, "final_answer")
        if not isinstance(self.created_at, datetime) or self.created_at.tzinfo is None:
            raise ValueError("created_at must be timezone-aware")

    def to_metadata(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "session_id": self.session_id,
            "plan_version": self.version,
            "raw_plan": _clone(self.raw_plan),
            "normalized_plan": _clone(self.normalized_plan),
            "model_id": self.model_id,
            "attempts": [
                {
                    "attempt": item.attempt,
                    "status": item.status,
                    "model_id": item.model_id,
                    "raw_plan": _clone(item.raw_plan),
                    "reason": item.reason,
                    "created_at": item.created_at.isoformat(),
                }
                for item in self.attempts
            ],
            "fallback_reason": self.fallback_reason,
            "final_answer": self.final_answer,
            "decision_reason": self.normalized_plan.get("decision_reason"),
            "policy_version": self.policy_version,
            "created_at": self.created_at.isoformat(),
        }


PlanGenerator = Callable[
    [PlanRequest],
    PlanOutput | Mapping[str, Any] | AgentResult | Awaitable[PlanOutput | Mapping[str, Any] | AgentResult],
]


def build_plan_context(
    input_data: OrchestrationInput,
    policy: OrchestrationPolicy | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build the single planning context shared by the planner and validator."""
    metadata = dict(input_data.metadata)
    base_policy = dict(metadata.get("planning_policy") or {})
    active_policy = policy or input_data.policy
    reverse = _REVERSE_AGENT_NAMES

    allowed_types: set[str] = set()
    for descriptor in input_data.available_agents:
        if not descriptor.allowed:
            continue
        allowed_types.add(descriptor.name)
        if descriptor.name in reverse:
            allowed_types.add(reverse[descriptor.name])
        for capability in descriptor.capabilities:
            if capability in AGENT_NAMES:
                allowed_types.add(capability)
    allowed_types &= set(AGENT_NAMES)
    configured = base_policy.get("allowed_agent_types")
    if configured is not None:
        allowed_types &= {str(item).lower() for item in configured}

    max_tasks = _bounded_int(
        min(active_policy.max_tasks, base_policy.get("max_tasks", 12)),
        1,
        128,
        12,
    )
    max_total_timeout = min(
        float(active_policy.total_timeout_seconds),
        float(base_policy.get("max_total_timeout_seconds", 1800)),
    )
    planning_policy = dict(base_policy)
    planning_policy.update({
        "max_tasks": max_tasks,
        "max_total_timeout_seconds": max_total_timeout,
        "max_repair_attempts": active_policy.max_validation_repairs,
        "allowed_agent_types": tuple(sorted(allowed_types)),
    })

    context = {
        "run_id": input_data.run_id,
        "session_id": input_data.session_id,
        "original_query": input_data.original_query,
        "owner_id": metadata.get("owner_id", ""),
        "client_id": metadata.get("client_id", ""),
        "client_role": metadata.get("client_role", ""),
        "authorized_capabilities": _clone(metadata.get("authorized_capabilities") or ()),
        "client_capabilities": _clone(metadata.get("client_capabilities") or ()),
        "capabilities": _clone(metadata.get("capabilities") or ()),
        "available_agents": [
            {
                "name": descriptor.name,
                "description": descriptor.description,
                "capabilities": list(descriptor.capabilities),
                "allowed": descriptor.allowed,
                "metadata": _clone(descriptor.metadata),
            }
            for descriptor in input_data.available_agents
        ],
        "planning_policy": planning_policy,
        "planning_hints": _clone(metadata.get("planning_hints") or {}),
        "replan_context": _clone(metadata.get("replan_context") or {}),
    }
    for key in ("allowed_model_ids", "default_model_id"):
        if key in metadata:
            context[key] = _clone(metadata[key])
    context.update(input_data.context_snapshot.to_runtime_context())
    return context, planning_policy


async def invoke_plan_generator(generator: PlanGenerator, request: PlanRequest) -> PlanOutput:
    generated = generator(request)
    if inspect.isawaitable(generated):
        generated = await generated
    return normalize_plan_output(generated, request)


def normalize_plan_output(value: Any, request: PlanRequest) -> PlanOutput:
    metadata: Mapping[str, Any] = {}
    model_id: str | None = None

    if isinstance(value, PlanOutput):
        if value.fallback_reason is not None or value.data.get("completed") is not True:
            return value
        clarification_required = value.data.get("clarification_required") is True
        decision_reason = _validated_decision_reason(value.metadata.get("decision_reason"))
        return PlanOutput(
            data=value.data,
            model_id=value.model_id,
            metadata={
                **dict(value.metadata),
                "decision_reason": decision_reason or (
                    "clarification_required" if clarification_required else "direct_answer"
                ),
            },
            fallback_reason="planner_clarification" if clarification_required else "planner_completed",
            final_answer=value.final_answer or _extract_final_answer(value.data),
        )
def test_explicit_plan_output_normalizes_direct_completion():
    request = PlanRequest(
        run_id="run-direct",
        session_id="session-direct",
        original_query="hello",
        attempt=1,
        runtime_context={},
        available_agents=(),
        planning_policy={},
    )

    output = normalize_plan_output(
        PlanOutput({"completed": True, "final_answer": "direct answer"}),
        request,
    )

    assert output.fallback_reason == "planner_completed"
    assert output.final_answer == "direct answer"
    assert output.metadata["decision_reason"] == "direct_answer"



    if isinstance(value, AgentResult):
        metadata = dict(value.metadata or {})
        model_id = metadata.get("model_id") or request.runtime_context.get("default_model_id")
        if value.status == AgentStatus.FAILURE:
            raise PlanGenerationError("planner_failed", value.message or "planner failed")
        if value.status == AgentStatus.NEEDS_HUMAN:
            raise PlanGenerationError("planner_needs_human", value.message or "planner needs human input")
        if value.status == AgentStatus.NEEDS_CLIENT_EXECUTION:
            raise PlanGenerationError("planner_needs_client", value.message or "planner needs client execution")
        if value.status == AgentStatus.COMPLETE:
            final_answer = _extract_final_answer(value.data)
            clarification_required = metadata.get("clarification_required") is True
            decision_reason = _validated_decision_reason(metadata.get("decision_reason"))
            normalized_metadata = dict(metadata)
            normalized_metadata["decision_reason"] = decision_reason or (
                "clarification_required" if clarification_required else "direct_answer"
            )
            return PlanOutput(
                data={},
                model_id=model_id,
                metadata=normalized_metadata,
                fallback_reason="planner_clarification" if clarification_required else "planner_completed",
                final_answer=final_answer,
            )
        value = value.data

    if isinstance(value, Mapping):
        model_id = model_id or value.get("model_id")
        if value.get("completed") is True:
            clarification_required = value.get("clarification_required") is True
            decision_reason = _validated_decision_reason(value.get("decision_reason"))
            return PlanOutput(
                data=_clone(value),
                model_id=model_id,
                metadata={
                    "decision_reason": decision_reason or (
                        "clarification_required" if clarification_required else "direct_answer"
                    )
                },
                fallback_reason="planner_clarification" if clarification_required else "planner_completed",
                final_answer=_extract_final_answer(value),
            )
        if "plan" in value:
            decision_reason = _validated_decision_reason(value.get("decision_reason"))
            return PlanOutput(
                data=_clone(value),
                model_id=model_id,
                metadata={"decision_reason": decision_reason} if decision_reason else {},
            )
        if "current_plan" in value:
            return PlanOutput(
                data=_reconstruct_plan(value["current_plan"]),
                model_id=model_id,
                metadata=metadata,
            )
        if "tasks" in value:
            return PlanOutput(
                data=_reconstruct_plan(value),
                model_id=model_id,
                metadata=metadata,
            )
    raise PlanGenerationError(
        "invalid_plan_output",
        "planner must return the existing plan schema with a plan array",
    )


def validate_plan(
    raw_plan: Mapping[str, Any],
    context: Mapping[str, Any],
    policy: Mapping[str, Any],
    run_id: str,
    validator: AgentPlanValidator | None = None,
) -> AgentTaskDAG:
    active = validator or AgentPlanValidator(policy)
    return active.validate(raw_plan, context, run_id)


def serialize_dag(
    dag: AgentTaskDAG,
    version: int,
    *,
    change_reason: str = "initial_plan",
    reasoning: str = "",
    model_id: str | None = None,
    policy_version: str = "",
    decision_reason: str | None = None,
) -> dict[str, Any]:
    plan_id = str(uuid.uuid5(_PLAN_ID_NAMESPACE, f"{dag.run_id}:{version}"))
    return {
        "schema_version": DAG_SNAPSHOT_SCHEMA_VERSION,
        "plan_id": plan_id,
        "run_id": dag.run_id,
        "version": version,
        "change_reason": change_reason,
        "reasoning": reasoning,
        "decision_reason": _validated_decision_reason(decision_reason),
        "model_id": model_id,
        "policy_version": policy_version,
        "tasks": [
            {
                "task_id": task.task_id,
                "run_id": task.run_id,
                "agent_name": task.agent_name,
                "input": redact_persisted_data(_clone(task.input)),
                "dependencies": list(task.dependencies),
                "status": task.status.value,
                "result_ref": task.result_ref,
                "error": task.error,
                "retry_count": task.retry_count,
                "priority": task.priority,
                "timeout_seconds": task.timeout_seconds,
                "retry_policy": {
                    "max_attempts": task.retry_policy.max_attempts,
                    "backoff_seconds": task.retry_policy.backoff_seconds,
                    "max_backoff_seconds": task.retry_policy.max_backoff_seconds,
                },
                "resource_tags": list(task.resource_tags),
                "input_schema": _clone(task.input_schema),
                "output_schema": _clone(task.output_schema),
                "model_id": task.model_id,
                "required": task.required,
                "execution_mode": task.execution_mode,
                "requires_wait": task.requires_wait,
                "estimated_duration_seconds": task.estimated_duration_seconds,
                "pending_id": task.pending_id,
                "execution_subject": task.execution_subject,
                "side_effect_state": task.side_effect_state,
                "created_at": task.created_at.isoformat(),
                "started_at": task.started_at.isoformat() if task.started_at else None,
                "finished_at": task.finished_at.isoformat() if task.finished_at else None,
            }
            for task in dag.tasks
        ],
    }


def _migrate_dag_snapshot(snapshot: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(snapshot, Mapping):
        raise PlanGenerationError("invalid_dag_snapshot", "DAG snapshot must be an object")
    version = snapshot.get("schema_version", 0)
    if isinstance(version, bool) or not isinstance(version, int) or version not in {0, 1, DAG_SNAPSHOT_SCHEMA_VERSION}:
        raise PlanGenerationError("unsupported_dag_snapshot", "DAG snapshot schema is unsupported")
    migrated = dict(snapshot)
    if version in {0, 1}:
        tasks = migrated.get("tasks")
        if not isinstance(tasks, list):
            raise PlanGenerationError("invalid_dag_snapshot", "Legacy DAG tasks are invalid")
        normalized_tasks = []
        for raw_task in tasks:
            if not isinstance(raw_task, Mapping):
                raise PlanGenerationError("invalid_dag_snapshot", "Legacy DAG task is invalid")
            item = dict(raw_task)
            if version == 0:
                item.setdefault("run_id", migrated.get("run_id"))
                item.setdefault("status", "pending")
                item.setdefault("retry_count", 0)
                item.setdefault("priority", 0)
                item.setdefault("timeout_seconds", 300)
                item.setdefault("retry_policy", {})
                item.setdefault("dependencies", [])
                item.setdefault("resource_tags", [])
                item.setdefault("input_schema", {"type": "object"})
                item.setdefault("output_schema", {})
                item.setdefault("required", True)
                item.setdefault("side_effect_state", "none")
            item.setdefault("execution_mode", "normal")
            item.setdefault("requires_wait", False)
            item.setdefault("estimated_duration_seconds", None)
            normalized_tasks.append(item)
        migrated["tasks"] = normalized_tasks
        migrated["schema_version"] = DAG_SNAPSHOT_SCHEMA_VERSION
    return migrated


def deserialize_dag(snapshot: Mapping[str, Any]) -> AgentTaskDAG:
    snapshot = _migrate_dag_snapshot(snapshot)
    run_id = snapshot.get("run_id")
    tasks = snapshot.get("tasks")
    if not isinstance(run_id, str) or not run_id.strip() or not isinstance(tasks, list):
        raise PlanGenerationError("invalid_dag_snapshot", "DAG snapshot identity or tasks are invalid")
    restored = []
    try:
        for item in tasks:
            if not isinstance(item, Mapping):
                raise ValueError("task snapshot must be an object")
            retry = item.get("retry_policy") or {}
            if not isinstance(retry, Mapping):
                raise ValueError("task retry policy must be an object")
            restored.append(AgentTask(
                task_id=str(item["task_id"]),
                run_id=str(item.get("run_id") or run_id),
                agent_name=str(item["agent_name"]),
                input=dict(item.get("input") or {}),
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
                required=item.get("required", True),
                execution_mode=item.get("execution_mode", "normal"),
                requires_wait=item.get("requires_wait", False),
                estimated_duration_seconds=item.get("estimated_duration_seconds"),
                pending_id=item.get("pending_id"),
                execution_subject=item.get("execution_subject"),
                side_effect_state=item.get("side_effect_state") or "none",
                created_at=datetime.fromisoformat(item["created_at"]) if item.get("created_at") else datetime.now(timezone.utc),
                started_at=datetime.fromisoformat(item["started_at"]) if item.get("started_at") else None,
                finished_at=datetime.fromisoformat(item["finished_at"]) if item.get("finished_at") else None,
            ))
        return AgentTaskDAG(run_id, tuple(restored))
    except (KeyError, TypeError, ValueError) as error:
        raise PlanGenerationError("invalid_dag_snapshot", "DAG snapshot failed validation") from error

def _extract_final_answer(value: Any) -> str | None:
    if isinstance(value, str) and value.strip():
        return value
    if isinstance(value, Mapping):
        candidate = value.get("final_answer")
        if isinstance(candidate, str) and candidate.strip():
            return candidate
    return None


def _reconstruct_plan(current_plan: Any) -> dict[str, Any]:
    if not isinstance(current_plan, Mapping):
        raise PlanGenerationError("invalid_plan_output", "current_plan must be an object")
    tasks = current_plan.get("tasks")
    if not isinstance(tasks, list):
        raise PlanGenerationError("invalid_plan_output", "current_plan.tasks must be an array")

    reconstructed = []
    for item in tasks:
        if not isinstance(item, Mapping):
            raise PlanGenerationError("invalid_plan_output", "current_plan task must be an object")
        source = item.get("input") if isinstance(item.get("input"), Mapping) else {}
        task = {
            key: _clone(source[key])
            for key in _PLAN_TASK_FIELDS
            if key in source
        }
        task_id = item.get("task_id") or source.get("task_id")
        agent_name = item.get("agent_name") or source.get("agent_name")
        if isinstance(task_id, str):
            task["task_id"] = task_id
        if agent_name in _REVERSE_AGENT_NAMES:
            task["agent_type"] = _REVERSE_AGENT_NAMES[agent_name]
        task.setdefault("description", source.get("description", ""))
        task.setdefault("dependencies", list(item.get("dependencies") or ()))
        task.setdefault("output_schema", item.get("output_schema") or {"type": "string"})
        if item.get("model_id") and not task.get("model_id"):
            task["model_id"] = item["model_id"]
        reconstructed.append(task)

    return {
        "completed": False,
        "plan": reconstructed,
        "reasoning": str(current_plan.get("reasoning") or ""),
        "decision_reason": _validated_decision_reason(current_plan.get("decision_reason")),
        "change_reason": str(current_plan.get("change_reason") or "initial_plan"),
    }


__all__ = [
    "PlanAttempt",
    "PlanGenerationError",
    "PlanGenerator",
    "PlanOutput",
    "PlanRecord",
    "PlanRequest",
    "build_plan_context",
    "invoke_plan_generator",
    "normalize_plan_output",
    "serialize_dag",
    "deserialize_dag",
    "validate_plan",
]
