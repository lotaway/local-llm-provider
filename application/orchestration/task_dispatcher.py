"""Task-scoped dispatch of DAG tasks to registered run agents.

The dispatcher is the only orchestration component allowed to know the agent
execution interface. ``TaskDAGScheduler`` keeps depending on the neutral
``TaskExecutionOutcome`` contract, so no concrete agent class leaks into the
scheduler.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import math
import time
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from types import MappingProxyType
from typing import Any, Awaitable, Callable

from application.conversation.context_snapshot import ContextSnapshot
from application.runtime.task_context import TaskContextFactory, TaskExecutionContext
from application.runtime.task_dag_scheduler import TaskExecutionOutcome
from application.runtime.task_result_aggregator import ResolvedTaskOutput
from clients.agents.agent_base import AgentResult, AgentStatus
from clients.agents.execution_policy import client_capability_allowed
from domain.runtime.task_dag import AgentTask, AgentTaskDAG, AgentTaskStatus
from domain.runtime.task_result import TaskResult
from domain.sensitive_data import redact_persisted_data, redact_persisted_text

from .orchestrator import AgentDescriptor

_PENDING_NAMESPACE = uuid.uuid5(uuid.NAMESPACE_URL, "local-llm-provider/orchestration/pending")
_RESULT_NAMESPACE = uuid.uuid5(uuid.NAMESPACE_URL, "local-llm-provider/orchestration/result")
_MAX_ERROR_LENGTH = 256

_HUMAN_PENDING_KINDS = frozenset({
    "operation_approval",
    "tool_approval",
    "mcp_auth_required",
    "write_outcome_confirmation",
})
_SIDE_EFFECT_STATES = frozenset({"none", "not_started", "committed", "uncertain"})

_AGENT_STATUS_TO_TASK_STATUS = {
    AgentStatus.SUCCESS: AgentTaskStatus.SUCCEEDED,
    AgentStatus.CONTINUE: AgentTaskStatus.SUCCEEDED,
    AgentStatus.COMPLETE: AgentTaskStatus.SUCCEEDED,
    AgentStatus.FAILURE: AgentTaskStatus.FAILED,
    AgentStatus.NEEDS_RETRY: AgentTaskStatus.FAILED,
    AgentStatus.NEEDS_HUMAN: AgentTaskStatus.WAITING_HUMAN,
    AgentStatus.NEEDS_CLIENT_EXECUTION: AgentTaskStatus.WAITING_CLIENT,
}


class AgentTaskDispatchError(RuntimeError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


class TaskResultConflictError(RuntimeError):
    pass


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


def _safe_error_code(value: Any, fallback: str) -> str:
    if not isinstance(value, str) or not value.strip():
        return fallback
    compact = "".join(char if char.isalnum() or char in "_.:-" else "_" for char in value.strip())
    return compact[:64] or fallback


def _safe_message(value: Any, fallback: str) -> str:
    if not isinstance(value, str) or not value.strip():
        return fallback
    return redact_persisted_text(value)[:_MAX_ERROR_LENGTH]


def _is_disabled(value: Any) -> bool:
    return value is False or value == "false" or value == 0


class TaskExecutionCheckpointWriter:
    def __init__(
        self,
        store: Any,
        lease: Any,
        version: int,
        initial_checkpoint: Mapping[str, Any] | None = None,
    ):
        self._store = store
        self._lease = lease
        self._version = version
        self._base_checkpoint = dict(initial_checkpoint or {})
        self._last_checkpoint = dict(self._base_checkpoint)
        self._lock = asyncio.Lock()

    @property
    def version(self) -> int:
        return self._version

    @property
    def last_checkpoint(self) -> Mapping[str, Any]:
        return dict(self._last_checkpoint)

    async def __call__(self, checkpoint: Mapping[str, Any]) -> int:
        if not isinstance(checkpoint, Mapping):
            raise TypeError("task checkpoint must be a mapping")
        async with self._lock:
            payload = {**self._base_checkpoint, **dict(checkpoint)}
            version = await asyncio.to_thread(
                self._store.save_checkpoint,
                self._lease,
                payload,
                self._version,
            )
            if version is None:
                raise RuntimeError("task execution checkpoint ownership was lost")
            self._version = version
            self._base_checkpoint = payload
            self._last_checkpoint = dict(payload)
            return version


@dataclass(frozen=True, slots=True)
class AgentBinding:
    name: str
    agent: Any | None = None
    factory: Callable[[str], Any | Awaitable[Any]] | None = None
    available: bool = True
    delegable: bool = True
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require_text(self.name, "agent binding name")
        if self.agent is None and self.factory is None:
            raise ValueError("agent binding requires an agent or a factory")
        for name in ("available", "delegable"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be a boolean")
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))


@dataclass(frozen=True, slots=True)
class AgentExecutionRequest:
    """Explicit, task-scoped request passed through the agent execution boundary."""

    task_id: str
    run_id: str
    session_id: str
    agent_name: str
    task_input: Mapping[str, Any]
    context: Mapping[str, Any]
    private_context: Mapping[str, Any]
    context_snapshot: Mapping[str, Any] | None
    llm_budget: Any = None
    model_router: Any = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("task_id", "run_id", "session_id", "agent_name"):
            _require_text(getattr(self, name), name)
        if not isinstance(self.task_input, Mapping):
            raise ValueError("task_input must be a mapping")
        object.__setattr__(self, "task_input", _freeze(self.task_input))
        object.__setattr__(self, "context", _freeze(self.context))
        object.__setattr__(self, "private_context", _freeze(self.private_context))
        if self.context_snapshot is not None and not isinstance(self.context_snapshot, Mapping):
            raise ValueError("context_snapshot must be a mapping or None")
        if self.context_snapshot is not None:
            object.__setattr__(self, "context_snapshot", _freeze(self.context_snapshot))
        object.__setattr__(self, "metadata", _freeze(self.metadata))

    def agent_call_arguments(self) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        """Return fresh mutable copies for the existing BaseAgent.execute signature."""
        return _clone(self.task_input), dict(self.context), _clone(self.private_context)


@dataclass(frozen=True, slots=True)
class TaskDispatchResult:
    task: AgentTask
    task_result: TaskResult
    outcome: TaskExecutionOutcome
    agent_name: str
    agent_instance_id: str

    def __post_init__(self) -> None:
        if not isinstance(self.task, AgentTask):
            raise ValueError("task must be an AgentTask")
        if not isinstance(self.task_result, TaskResult):
            raise ValueError("task_result must be a TaskResult")
        if not isinstance(self.outcome, TaskExecutionOutcome):
            raise ValueError("outcome must be a TaskExecutionOutcome")
        if self.task_result.task_id != self.task.task_id or self.task_result.run_id != self.task.run_id:
            raise ValueError("task result belongs to another task")
        if self.task_result.status != self.outcome.status:
            raise ValueError("task result and outcome statuses disagree")


class TaskResultStore:
    """In-memory resultRef loader compatible with TaskResultAggregator."""

    def __init__(self):
        self._lock = asyncio.Lock()
        self._outputs: dict[str, ResolvedTaskOutput] = {}
        self._task_results: dict[tuple[str, str], TaskResult] = {}

    async def save_output(self, output: ResolvedTaskOutput) -> ResolvedTaskOutput:
        if not isinstance(output, ResolvedTaskOutput):
            raise ValueError("output must be a ResolvedTaskOutput")
        async with self._lock:
            existing = self._outputs.get(output.result_ref)
            if existing is not None:
                if existing != output:
                    raise TaskResultConflictError(f"result_ref {output.result_ref} is already bound")
                return existing
            self._outputs[output.result_ref] = output
            return output

    async def load(self, result_ref: str) -> ResolvedTaskOutput | None:
        async with self._lock:
            return self._outputs.get(result_ref)

    async def save_task_result(self, result: TaskResult) -> TaskResult:
        if not isinstance(result, TaskResult):
            raise ValueError("result must be a TaskResult")
        async with self._lock:
            key = (result.run_id, result.task_id)
            existing = self._task_results.get(key)
            if existing is not None and existing != result:
                validation_repair = (
                    existing.status == AgentTaskStatus.SUCCEEDED
                    and result.status == AgentTaskStatus.SUCCEEDED
                    and result.agent_name == existing.agent_name
                    and result.retry_count == existing.retry_count + 1
                )
                if existing.status in {
                    AgentTaskStatus.SUCCEEDED,
                    AgentTaskStatus.CANCELLED,
                    AgentTaskStatus.SKIPPED,
                } and not validation_repair:
                    raise TaskResultConflictError(f"task {key[1]} already reached a terminal result")
                if result.retry_count < existing.retry_count:
                    raise TaskResultConflictError(f"task {key[1]} result retry_count went backwards")
                if result.retry_count == existing.retry_count and existing.status not in {
                    AgentTaskStatus.WAITING_HUMAN,
                    AgentTaskStatus.WAITING_CLIENT,
                    AgentTaskStatus.FAILED,
                }:
                    raise TaskResultConflictError(f"task {key[1]} result state regressed")
            self._task_results[key] = result
            return result

    async def get_task_result(self, run_id: str, task_id: str) -> TaskResult | None:
        async with self._lock:
            return self._task_results.get((run_id, task_id))

    async def snapshot(self) -> dict[tuple[str, str], TaskResult]:
        async with self._lock:
            return dict(self._task_results)
    async def output_snapshot(self, run_id: str) -> list[dict[str, Any]]:
        async with self._lock:
            outputs = [item for item in self._outputs.values() if item.run_id == run_id]
        snapshot = []
        for item in outputs:
            value = redact_persisted_data(_clone(item.value))
            try:
                encoded = __import__("json").dumps(value, ensure_ascii=False, allow_nan=False)
            except (TypeError, ValueError) as error:
                raise ValueError("task output is not safely serializable") from error
            if len(encoded.encode("utf-8")) > 262144:
                raise ValueError("task output exceeds the recovery snapshot limit")
            task_result = self._task_results.get((item.run_id, item.task_id))
            if task_result is None or task_result.status != AgentTaskStatus.SUCCEEDED:
                raise ValueError("successful task result metadata is missing from recovery snapshot")
            snapshot.append({
                "run_id": item.run_id,
                "task_id": item.task_id,
                "agent_name": task_result.agent_name,
                "retry_count": task_result.retry_count,
                "result_ref": item.result_ref,
                "value": value,
                "quality_score": item.quality_score,
            })
        return snapshot

    async def restore_outputs(self, run_id: str, snapshot: Sequence[Mapping[str, Any]]) -> None:
        if not isinstance(snapshot, (list, tuple)) or len(snapshot) > 128:
            raise ValueError("task output recovery snapshot is invalid")
        restored = []
        for item in snapshot:
            if not isinstance(item, Mapping) or item.get("run_id") != run_id:
                raise ValueError("task output recovery snapshot belongs to another Run")
            value = redact_persisted_data(_clone(item.get("value")))
            try:
                encoded = json.dumps(value, ensure_ascii=False, allow_nan=False)
            except (TypeError, ValueError) as error:
                raise ValueError("task output recovery snapshot is not safely serializable") from error
            if len(encoded.encode("utf-8")) > 262144:
                raise ValueError("task output recovery snapshot exceeds the size limit")
            retry_count = item.get("retry_count", 0)
            if isinstance(retry_count, bool) or not isinstance(retry_count, int) or retry_count < 0:
                raise ValueError("task output recovery retry count is invalid")
            restored.append((
                ResolvedTaskOutput(
                    run_id=run_id,
                    task_id=_require_text(item.get("task_id"), "task_id"),
                    result_ref=_require_text(item.get("result_ref"), "result_ref"),
                    value=value,
                    quality_score=item.get("quality_score"),
                ),
                _require_text(item.get("agent_name"), "agent_name"),
                retry_count,
            ))
        async with self._lock:
            for output, agent_name, retry_count in restored:
                existing = self._outputs.get(output.result_ref)
                if existing is not None and existing != output:
                    raise TaskResultConflictError("restored task result reference conflicts")
                self._outputs[output.result_ref] = output
                self._task_results[(run_id, output.task_id)] = TaskResult(
                    task_id=output.task_id,
                    run_id=run_id,
                    agent_name=agent_name,
                    status=AgentTaskStatus.SUCCEEDED,
                    result_ref=output.result_ref,
                    error_code=None,
                    retry_count=retry_count,
                    started_at=datetime.now(timezone.utc),
                    finished_at=datetime.now(timezone.utc),
                    metadata={"source": "recovered_task_result"},
                )



class AgentTaskDispatcher:
    def __init__(
        self,
        run_id: str,
        agents: Mapping[str, Any],
        *,
        session_id: str = "",
        runtime_context: Mapping[str, Any] | None = None,
        context_snapshot: ContextSnapshot | None = None,
        descriptors: Sequence[AgentDescriptor] | Mapping[str, AgentDescriptor] | None = None,
        private_contexts: Mapping[str, Mapping[str, Any]] | None = None,
        llm_budget: Any = None,
        model_router: Any = None,
        result_store: TaskResultStore | None = None,
        authorization_checker: Callable[[AgentTask, Mapping[str, Any]], bool | Awaitable[bool]] | None = None,
        stream_callback: Callable[[str], Any | Awaitable[Any]] | None = None,
        task_execution_lease_store: Any = None,
        worker_id: str = "",
        task_execution_lease_seconds: int = 30,
        run_owner_epoch: int = 1,
    ):
        _require_text(run_id, "run_id")
        self._run_id = run_id
        self._session_id = session_id or (runtime_context or {}).get("session_id", "")
        if not isinstance(self._session_id, str) or not self._session_id.strip():
            raise ValueError("session_id must be a non-empty string")
        if not isinstance(agents, Mapping):
            raise TypeError("agents must be a mapping of names to agents or bindings")
        self._agents: dict[str, AgentBinding] = {}
        for name, value in agents.items():
            _require_text(name, "agent name")
            self._agents[name] = value if isinstance(value, AgentBinding) else AgentBinding(name, agent=value)

        self._descriptors = self._normalize_descriptors(descriptors)
        self._context_snapshot = context_snapshot
        base_context = dict(runtime_context or {})
        base_context.setdefault("run_id", run_id)
        base_context.setdefault("session_id", self._session_id)
        if context_snapshot is not None:
            if context_snapshot.run_id != run_id or context_snapshot.session_id != self._session_id:
                raise ValueError("context_snapshot belongs to another run or session")
            base_context.update(context_snapshot.to_runtime_context())
        self._base_context = _freeze(base_context)
        self._context_factory = TaskContextFactory(
            run_id,
            base_context,
            private_contexts or {},
        )
        self._llm_budget = llm_budget
        self._model_router = model_router
        self._results = result_store or TaskResultStore()
        self._authorization_checker = authorization_checker
        self._stream_callback = stream_callback
        self._task_execution_lease_store = task_execution_lease_store
        self._worker_id = str(worker_id or "").strip()
        if task_execution_lease_store is not None and not self._worker_id:
            raise ValueError("worker_id is required when task execution leases are enabled")
        if isinstance(task_execution_lease_seconds, bool) or not isinstance(task_execution_lease_seconds, int) or not 5 <= task_execution_lease_seconds <= 3600:
            raise ValueError("task_execution_lease_seconds must be between 5 and 3600")
        self._task_execution_lease_seconds = task_execution_lease_seconds
        if isinstance(run_owner_epoch, bool) or not isinstance(run_owner_epoch, int) or run_owner_epoch < 1:
            raise ValueError("run_owner_epoch must be a positive integer")
        self._run_owner_epoch = run_owner_epoch
        self._locks: dict[str, asyncio.Lock] = {}
        self._cleanups: list[Any] = []
        self._cleanup_errors: list[dict[str, str]] = []
        self._cleanup_timeout_seconds = 10

    @staticmethod
    def _normalize_descriptors(
        descriptors: Sequence[AgentDescriptor] | Mapping[str, AgentDescriptor] | None,
    ) -> Mapping[str, AgentDescriptor]:
        if descriptors is None:
            return MappingProxyType({})
        if isinstance(descriptors, Mapping):
            items = descriptors.values()
        else:
            items = descriptors
        result = {}
        for descriptor in items:
            if not isinstance(descriptor, AgentDescriptor):
                raise ValueError("descriptors must contain AgentDescriptor values")
            result[descriptor.name] = descriptor
        return MappingProxyType(result)

    @property
    def result_store(self) -> TaskResultStore:
        return self._results

    def result_loader(self) -> Callable[[str], Awaitable[ResolvedTaskOutput | None]]:
        return self._results.load

    async def result_snapshot(self) -> list[dict[str, Any]]:
        return await self._results.output_snapshot(self._run_id)

    async def restore_result_snapshot(self, snapshot: Sequence[Mapping[str, Any]]) -> None:
        await self._results.restore_outputs(self._run_id, snapshot)

    async def dispatch(
        self,
        task: AgentTask,
        *,
        stream_callback: Callable[[str], Any | Awaitable[Any]] | None = None,
    ) -> TaskExecutionOutcome:
        """Scheduler handler returning the neutral task scheduler outcome."""
        return (await self.execute(task, stream_callback=stream_callback)).outcome

    async def resume(
        self,
        task: AgentTask,
        pending: Any,
        decision: str,
        result: Any = None,
        *,
        executor: Callable[..., Any] | None = None,
    ) -> TaskExecutionOutcome:
        self._assert_task(task)
        if pending.run_id != task.run_id or pending.task_id != task.task_id or pending.agent_name != task.agent_name:
            raise ValueError("pending decision does not match the dispatched task")
        store = self._task_execution_lease_store
        if store is None:
            return await self._resume_unleased(task, pending, decision, result, executor=executor)
        pending_kind = getattr(pending, "kind", "")
        if pending_kind == "write_outcome_confirmation":
            record = await asyncio.to_thread(store.get, task.run_id, task.task_id) or {}
            if record.get("status") == "uncertain":
                return await self._reconcile_uncertain_write(task, pending, decision, result, record)
        lease = await asyncio.to_thread(
            store.claim,
            task.run_id,
            task.task_id,
            self._worker_id,
            lease_seconds=self._task_execution_lease_seconds,
            owner_epoch=self._run_owner_epoch,
        )
        if lease is None:
            record = await asyncio.to_thread(store.get, task.run_id, task.task_id) or {}
            raise RuntimeError(f"task resume lease is not available: {record.get('status') or 'unknown'}")
        checkpoint_version = lease.checkpoint_version
        checkpoint = lease.checkpoint or {}
        if checkpoint.get("recovery_disposition") == "fail_closed":
            await asyncio.to_thread(store.release, lease, "uncertain", "legacy_checkpoint_fail_closed")
            raise RuntimeError("legacy task checkpoint requires fail-closed recovery")
        checkpoint_phase = str(checkpoint.get("phase") or "")
        resume_checkpoint = (
            checkpoint.get("resume_checkpoint")
            if checkpoint_phase in {"agent_execution_started", "resume_execution_started"}
            else checkpoint
        )
        if not isinstance(resume_checkpoint, Mapping) or resume_checkpoint.get("phase") in {"result_persisted", "waiting", "reconciled_retry"}:
            resume_checkpoint = None
        checkpoint_effect = checkpoint.get("effect", task.input.get("effect"))
        if isinstance(resume_checkpoint, Mapping):
            checkpoint_effect = resume_checkpoint.get("effect") or checkpoint_effect
        if checkpoint_phase == "result_persisted":
            await asyncio.to_thread(store.release, lease, "uncertain", "resumed_result_checkpoint_requires_dag_reconciliation")
            raise RuntimeError("persisted resumed result must be reconciled with the Run DAG")
        completed_write_checkpoint = self._has_committed_tool_checkpoint(checkpoint)
        if checkpoint_phase in {"agent_execution_started", "resume_execution_started", "tool_execution_started", "tool_execution_completed", "agent_checkpoint", "agent_result_completed"} and checkpoint_effect != "read" and not completed_write_checkpoint:
            await asyncio.to_thread(store.release, lease, "uncertain", "worker_lost_during_non_idempotent_resume")
            raise RuntimeError("interrupted resumed write requires side-effect reconciliation")
        execution_checkpoint = {
            "phase": "resume_execution_started",
            "decision": str(decision),
            "effect": str(task.input.get("effect") or checkpoint_effect or "unknown"),
            "retry_count": task.retry_count,
            **({"resume_checkpoint": dict(resume_checkpoint)} if isinstance(resume_checkpoint, Mapping) else {}),
        }
        checkpoint_version = await asyncio.to_thread(
            store.save_checkpoint,
            lease,
            execution_checkpoint,
            checkpoint_version,
        )
        if checkpoint_version is None:
            await asyncio.to_thread(store.release, lease, "uncertain", "resume_checkpoint_write_failed")
            raise RuntimeError("task resume checkpoint could not be persisted")
        checkpoint_writer = TaskExecutionCheckpointWriter(store, lease, checkpoint_version, execution_checkpoint)
        execution_task = asyncio.create_task(
            self._resume_unleased(
                task,
                pending,
                decision,
                result,
                executor=executor,
                checkpoint_callback=checkpoint_writer,
                resume_checkpoint=resume_checkpoint,
                fencing={
                    "run_id": task.run_id,
                    "task_id": task.task_id,
                    "worker_id": lease.worker_id,
                    "epoch": lease.epoch,
                    "run_owner_epoch": lease.run_owner_epoch,
                },
            )
        )
        heartbeat_task = asyncio.create_task(self._renew_task_execution_lease(lease))
        try:
            done, _ = await asyncio.wait(
                {execution_task, heartbeat_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            if heartbeat_task in done and not heartbeat_task.result():
                execution_task.cancel()
                await asyncio.gather(execution_task, return_exceptions=True)
                raise RuntimeError("task resume lease was lost while the agent was running")
            outcome = await execution_task
            if outcome.status == AgentTaskStatus.SUCCEEDED:
                output = await self._results.load(outcome.result_ref or "")
                if output is None:
                    raise RuntimeError("resumed task result output is unavailable for recovery checkpoint")
                result_checkpoint_version = await asyncio.to_thread(
                    store.save_checkpoint,
                    lease,
                    {
                        "phase": "result_persisted",
                        "result_ref": output.result_ref,
                        "value": output.value,
                        "quality_score": output.quality_score,
                        "agent_name": task.agent_name,
                        "retry_count": task.retry_count,
                        "side_effect_state": outcome.side_effect_state,
                        "effect": task.input.get("effect") or checkpoint_writer.last_checkpoint.get("effect"),
                    },
                    checkpoint_writer.version,
                )
                if result_checkpoint_version is None:
                    raise RuntimeError("resumed task result checkpoint could not be persisted")
                if not await asyncio.to_thread(store.complete, lease, outcome.result_ref or ""):
                    raise RuntimeError("resumed task result was produced after lease ownership was lost")
            elif outcome.status in {AgentTaskStatus.WAITING_HUMAN, AgentTaskStatus.WAITING_CLIENT}:
                waiting_version = await asyncio.to_thread(
                    store.save_checkpoint,
                    lease,
                    {
                        "phase": "waiting",
                        "effect": task.input.get("effect") or checkpoint_writer.last_checkpoint.get("effect"),
                        "pending_id": outcome.pending_id,
                        "pending_kind": outcome.pending_kind,
                        "pending_record": {
                            "schema_version": 1,
                            "run_id": task.run_id,
                            "task_id": task.task_id,
                            "agent_name": outcome.agent_name,
                            "pending_id": outcome.pending_id,
                            "execution_id": outcome.pending_id,
                            "execution_subject": outcome.execution_subject,
                            "kind": outcome.pending_kind,
                            "payload": outcome.pending_payload,
                            "status": "pending",
                            "created_at": time.time(),
                            "expires_at": time.time() + 600,
                        },
                        "side_effect_state": outcome.side_effect_state,
                    },
                    checkpoint_writer.version,
                )
                if waiting_version is None:
                    raise RuntimeError("resumed task waiting checkpoint could not be persisted")
                if not await asyncio.to_thread(store.release, lease, "waiting", "task_resume_waiting"):
                    raise RuntimeError("resumed task waiting state could not be committed")
            elif outcome.side_effect_state == "uncertain":
                await asyncio.to_thread(store.release, lease, "uncertain", "task_resume_outcome_uncertain")
            else:
                await asyncio.to_thread(store.release, lease, "available", outcome.error or "task_resume_failed")
            return outcome
        except asyncio.CancelledError:
            next_status = (
                "available"
                if self._has_committed_tool_checkpoint(checkpoint_writer.last_checkpoint)
                else "uncertain" if task.input.get("effect") == "non_idempotent_write" else "available"
            )
            await asyncio.to_thread(store.release, lease, next_status, "task_resume_cancelled")
            execution_task.cancel()
            await asyncio.gather(execution_task, return_exceptions=True)
            raise
        except Exception:
            next_status = (
                "available"
                if self._has_committed_tool_checkpoint(checkpoint_writer.last_checkpoint)
                else "uncertain" if task.input.get("effect") == "non_idempotent_write" else "available"
            )
            await asyncio.to_thread(store.release, lease, next_status, "task_resume_interrupted")
            raise
        finally:
            heartbeat_task.cancel()
            await asyncio.gather(heartbeat_task, return_exceptions=True)

    async def _reconcile_uncertain_write(
        self,
        task: AgentTask,
        pending: Any,
        decision: str,
        result: Any,
        record: Mapping[str, Any],
    ) -> TaskExecutionOutcome:
        store = self._task_execution_lease_store
        payload = getattr(pending, "payload", {})
        if not isinstance(payload, Mapping):
            raise ValueError("write reconciliation Pending payload is invalid")
        epoch = record.get("epoch")
        owner_epoch = record.get("run_owner_epoch")
        if (
            record.get("status") != "uncertain"
            or isinstance(epoch, bool)
            or not isinstance(epoch, int)
            or epoch < 1
            or epoch != payload.get("task_execution_epoch")
            or owner_epoch != self._run_owner_epoch
            or owner_epoch != payload.get("run_owner_epoch")
        ):
            raise RuntimeError("write reconciliation lease identity is stale")
        checkpoint = record.get("checkpoint")
        if (
            not isinstance(checkpoint, Mapping)
            or checkpoint.get("phase") != "tool_execution_started"
            or checkpoint.get("effect") != "non_idempotent_write"
            or checkpoint.get("operation_id") != payload.get("operation_id")
            or checkpoint.get("arguments_fingerprint") != payload.get("arguments_fingerprint")
            or checkpoint.get("tool_identity_fingerprint") != payload.get("tool_identity_fingerprint")
        ):
            raise ValueError("write reconciliation checkpoint does not match the Pending operation")
        decision_id = str(getattr(pending, "decision_id", "") or "")
        if not decision_id:
            raise ValueError("write reconciliation decision_id is required")
        result_payload = result if isinstance(result, Mapping) else {}
        feedback = str(result_payload.get("feedback") or "")
        supplied_data = result_payload.get("data")
        if decision == "confirm_retry":
            retry_count = task.retry_count + 1
            retry_exhausted = retry_count >= task.retry_policy.max_attempts
            evidence = {
                "source": "operator",
                "outcome": "not_applied",
                "evidence_ref": f"operator-decision:{decision_id}",
                "decision_id": decision_id,
                "feedback": feedback,
            }
            resolved_checkpoint = {
                "phase": "reconciled_failed" if retry_exhausted else "reconciled_retry",
                "effect": "non_idempotent_write",
                "operation_id": str(payload.get("operation_id") or ""),
                "retry_count": retry_count,
                "error_code": "task_retry_limit_reached_after_side_effect_reconciliation" if retry_exhausted else None,
                "side_effect_state": "not_started" if retry_exhausted else None,
                "reconciliation": evidence,
            }
            resolved = await asyncio.to_thread(
                store.resolve_uncertain,
                task.run_id,
                task.task_id,
                epoch,
                "failed" if retry_exhausted else "retry",
                expected_owner_epoch=self._run_owner_epoch,
                reconciliation=evidence,
                checkpoint=resolved_checkpoint,
            )
            if not resolved:
                raise RuntimeError("uncertain task retry reconciliation lost its ownership race")
            if retry_exhausted:
                now = datetime.now(timezone.utc)
                await self._results.save_task_result(TaskResult(
                    task_id=task.task_id,
                    run_id=task.run_id,
                    agent_name=task.agent_name,
                    status=AgentTaskStatus.FAILED,
                    result_ref=None,
                    error_code=resolved_checkpoint["error_code"],
                    retry_count=retry_count,
                    started_at=task.started_at or now,
                    finished_at=now,
                    metadata={
                        "source": "agent_dispatcher",
                        "side_effect_state": "not_started",
                        "reconciliation_source": "operator",
                        "reconciliation_evidence_ref": evidence["evidence_ref"],
                    },
                ))
                return TaskExecutionOutcome(
                    AgentTaskStatus.FAILED,
                    error=resolved_checkpoint["error_code"],
                    side_effect_state="not_started",
                )
            return TaskExecutionOutcome(
                AgentTaskStatus.READY,
                side_effect_state="not_started",
            )
        if decision == "mark_completed":
            if isinstance(supplied_data, Mapping) and "result" in supplied_data:
                result_value = supplied_data["result"]
                evidence_ref = str(supplied_data.get("evidence_ref") or f"operator-decision:{decision_id}")
                quality_score = supplied_data.get("quality_score", 1.0)
            else:
                result_value = supplied_data
                evidence_ref = f"operator-decision:{decision_id}"
                quality_score = 1.0
            if result_value is None:
                raise ValueError("mark_completed requires the reconciled task result in decision data")
            if isinstance(quality_score, bool) or not isinstance(quality_score, (int, float)) or not math.isfinite(quality_score) or not 0 <= quality_score <= 1:
                raise ValueError("reconciled task quality_score is invalid")
            result_ref = self._result_ref(task)
            finished_at = datetime.now(timezone.utc)
            output = ResolvedTaskOutput(
                task.run_id,
                task.task_id,
                result_ref,
                result_value,
                float(quality_score),
            )
            await self._results.save_output(output)
            evidence = {
                "source": "operator",
                "outcome": "completed",
                "evidence_ref": evidence_ref,
                "decision_id": decision_id,
                "feedback": feedback,
            }
            resolved_checkpoint = {
                "phase": "result_persisted",
                "result_ref": result_ref,
                "value": result_value,
                "quality_score": float(quality_score),
                "agent_name": task.agent_name,
                "retry_count": task.retry_count,
                "side_effect_state": "committed",
                "effect": "non_idempotent_write",
                "operation_id": str(payload.get("operation_id") or ""),
                "reconciliation": evidence,
            }
            resolved = await asyncio.to_thread(
                store.resolve_uncertain,
                task.run_id,
                task.task_id,
                epoch,
                "completed",
                result_ref,
                expected_owner_epoch=self._run_owner_epoch,
                reconciliation=evidence,
                checkpoint=resolved_checkpoint,
            )
            if not resolved:
                raise RuntimeError("uncertain task completion reconciliation lost its ownership race")
            await self._results.save_task_result(TaskResult(
                task_id=task.task_id,
                run_id=task.run_id,
                agent_name=task.agent_name,
                status=AgentTaskStatus.SUCCEEDED,
                result_ref=result_ref,
                error_code=None,
                retry_count=task.retry_count,
                started_at=task.started_at or finished_at,
                finished_at=finished_at,
                metadata={
                    "source": "agent_dispatcher",
                    "side_effect_state": "committed",
                    "reconciliation_source": "operator",
                    "reconciliation_evidence_ref": evidence_ref,
                },
            ))
            return TaskExecutionOutcome(
                AgentTaskStatus.SUCCEEDED,
                result_ref=result_ref,
                side_effect_state="committed",
            )
        raise ValueError("write reconciliation decision is invalid")

    async def _resume_unleased(
        self,
        task: AgentTask,
        pending: Any,
        decision: str,
        result: Any = None,
        *,
        executor: Callable[..., Any] | None = None,
        checkpoint_callback: Callable[[Mapping[str, Any]], Awaitable[int]] | None = None,
        resume_checkpoint: Mapping[str, Any] | None = None,
        fencing: Mapping[str, Any] | None = None,
    ) -> TaskExecutionOutcome:
        self._assert_task(task)
        if pending.run_id != task.run_id or pending.task_id != task.task_id or pending.agent_name != task.agent_name:
            raise ValueError("pending decision does not match the dispatched task")
        started_at = task.started_at or datetime.now(timezone.utc)
        binding = self._agents.get(task.agent_name)
        if binding is None:
            return (await self._failure(task, started_at, "agent_not_registered", f"agent {task.agent_name} is not registered for this run")).outcome
        if not binding.available:
            return (await self._failure(task, started_at, "agent_unavailable", f"agent {task.agent_name} is not available")).outcome
        descriptor = self._descriptors.get(task.agent_name)
        if not binding.delegable or (descriptor is not None and not descriptor.allowed):
            return (await self._failure(task, started_at, "agent_not_delegable", f"agent {task.agent_name} is not delegable for this run")).outcome
        try:
            await self._authorize(task, descriptor)
            self._validate_input(task)
        except AgentTaskDispatchError as error:
            return (await self._failure(task, started_at, error.code, error.message)).outcome
        try:
            dependency_results = await self._load_dependency_results(task)
        except AgentTaskDispatchError as error:
            return (await self._failure(task, started_at, error.code, error.message)).outcome
        execution = self._context_factory.create(task, dependency_results=dependency_results)
        request = self._build_request(task, execution)
        context = dict(request.context)
        context["human_decision"] = {
            "approved": decision in {"approve", "authorization_completed", "mark_completed"},
            "decision": decision,
            "result": result,
        }
        context["approved_pending_id"] = pending.pending_id
        if fencing is not None:
            context["agent_fencing"] = dict(fencing)
        request = AgentExecutionRequest(
            task_id=request.task_id,
            run_id=request.run_id,
            session_id=request.session_id,
            agent_name=request.agent_name,
            task_input=request.task_input,
            context=context,
            private_context={
                **dict(request.private_context or {}),
                **({"_agent_task_checkpoint": checkpoint_callback} if checkpoint_callback is not None else {}),
                **({"_agent_task_resume_checkpoint": dict(resume_checkpoint)} if isinstance(resume_checkpoint, Mapping) else {}),
            },
            context_snapshot=request.context_snapshot,
            llm_budget=request.llm_budget,
            model_router=request.model_router,
            metadata={**dict(request.metadata), **({"agent_fencing": dict(fencing)} if fencing is not None else {})},
        )
        task_scoped = binding.factory is not None
        agent = None
        acquired_lock = None
        try:
            if task_scoped:
                try:
                    created = binding.factory(task.agent_name)
                    agent = await created if inspect.isawaitable(created) else created
                except asyncio.CancelledError:
                    raise
                except Exception as error:
                    raise AgentTaskDispatchError("agent_creation_failed", f"failed to create agent {task.agent_name}") from error
            else:
                agent = binding.agent
                acquired_lock = self._agent_lock(task.agent_name)
                await acquired_lock.acquire()
            if agent is None or not callable(getattr(agent, "execute", None)):
                raise AgentTaskDispatchError("agent_unavailable", f"agent {task.agent_name} has no execute method")
            if _is_disabled(getattr(agent, "available", True)) or _is_disabled(getattr(agent, "enabled", True)):
                raise AgentTaskDispatchError("agent_unavailable", f"agent {task.agent_name} is disabled")
            if _is_disabled(getattr(agent, "delegable", True)) or _is_disabled(getattr(agent, "allow_delegation", True)):
                raise AgentTaskDispatchError("agent_not_delegable", f"agent {task.agent_name} disallows delegation")
            previous_budget = self._prepare_budget(agent)
            try:
                if executor is None:
                    value = agent.execute(*request.agent_call_arguments(), None)
                else:
                    value = executor(task, pending, decision, result, agent, request)
                value = await value if inspect.isawaitable(value) else value
            finally:
                self._restore_budget(agent, previous_budget, task_scoped)
        except asyncio.CancelledError:
            raise
        except AgentTaskDispatchError as error:
            return (await self._failure(task, started_at, error.code, error.message)).outcome
        except Exception as error:
            if task.input.get("effect") == "non_idempotent_write":
                raise
            return (await self._failure(
                task,
                started_at,
                "resume_execution_failed",
                f"{type(error).__name__}: {error}",
                side_effect_state=self._uncertain_side_effect(task),
            )).outcome
        finally:
            if acquired_lock is not None:
                acquired_lock.release()
            if task_scoped and agent is not None:
                await self._cleanup(agent)
        return (await self._normalize_result(task, started_at, agent, request, value)).outcome

    async def execute(
        self,
        task: AgentTask,
        *,
        stream_callback: Callable[[str], Any | Awaitable[Any]] | None = None,
    ) -> TaskDispatchResult:
        self._assert_task(task)
        store = self._task_execution_lease_store
        if store is None:
            return await self._execute_unleased(task, stream_callback=stream_callback)
        lease = await asyncio.to_thread(
            store.claim,
            task.run_id,
            task.task_id,
            self._worker_id,
            lease_seconds=self._task_execution_lease_seconds,
            owner_epoch=self._run_owner_epoch,
        )
        if lease is None:
            record = await asyncio.to_thread(store.get, task.run_id, task.task_id) or {}
            status = str(record.get("status") or "unknown")
            raise RuntimeError(f"task execution lease is not available: {status}")
        checkpoint_version = lease.checkpoint_version
        checkpoint = lease.checkpoint or {}
        if checkpoint.get("recovery_disposition") == "fail_closed":
            await asyncio.to_thread(store.release, lease, "uncertain", "legacy_checkpoint_fail_closed")
            raise RuntimeError("legacy task checkpoint requires fail-closed recovery")
        checkpoint_phase = str(checkpoint.get("phase") or "")
        resume_checkpoint = (
            checkpoint.get("resume_checkpoint")
            if checkpoint_phase in {"agent_execution_started", "resume_execution_started"}
            else checkpoint
        )
        if not isinstance(resume_checkpoint, Mapping) or resume_checkpoint.get("phase") in {"result_persisted", "waiting", "reconciled_retry"}:
            resume_checkpoint = None
        checkpoint_effect = checkpoint.get("effect", task.input.get("effect"))
        if isinstance(resume_checkpoint, Mapping):
            checkpoint_effect = resume_checkpoint.get("effect") or checkpoint_effect
        if checkpoint_phase == "result_persisted":
            await asyncio.to_thread(store.release, lease, "uncertain", "task_result_checkpoint_requires_dag_reconciliation")
            raise RuntimeError("persisted task result must be reconciled with the Run DAG before dispatch")
        if checkpoint_phase == "waiting":
            await asyncio.to_thread(store.release, lease, "waiting", "pending_decision_required")
            raise RuntimeError("task is waiting for an external decision")
        completed_write_checkpoint = self._has_committed_tool_checkpoint(checkpoint)
        if checkpoint_phase in {"agent_execution_started", "resume_execution_started", "tool_execution_started", "tool_execution_completed", "agent_checkpoint", "agent_result_completed"} and checkpoint_effect != "read" and not completed_write_checkpoint:
            await asyncio.to_thread(store.release, lease, "uncertain", "worker_lost_during_write_execution")
            raise RuntimeError("interrupted write task requires side-effect reconciliation before retry")
        execution_checkpoint = {
            "phase": "agent_execution_started",
            "effect": str(task.input.get("effect") or checkpoint_effect or "unknown"),
            "retry_count": task.retry_count,
        }
        if isinstance(resume_checkpoint, Mapping):
            execution_checkpoint["resume_checkpoint"] = dict(resume_checkpoint)
        checkpoint_version = await asyncio.to_thread(
            store.save_checkpoint,
            lease,
            execution_checkpoint,
            checkpoint_version,
        )
        if checkpoint_version is None:
            await asyncio.to_thread(store.release, lease, "uncertain", "task_checkpoint_write_failed")
            raise RuntimeError("task execution checkpoint could not be persisted")
        checkpoint_writer = TaskExecutionCheckpointWriter(store, lease, checkpoint_version, execution_checkpoint)
        execution_task = asyncio.create_task(
            self._execute_unleased(
                task,
                stream_callback=stream_callback,
                checkpoint_callback=checkpoint_writer,
                resume_checkpoint=resume_checkpoint,
                fencing={
                    "run_id": task.run_id,
                    "task_id": task.task_id,
                    "worker_id": lease.worker_id,
                    "epoch": lease.epoch,
                    "run_owner_epoch": lease.run_owner_epoch,
                },
            )
        )
        heartbeat_task = asyncio.create_task(self._renew_task_execution_lease(lease))
        try:
            done, _ = await asyncio.wait(
                {execution_task, heartbeat_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            if heartbeat_task in done:
                renewed = heartbeat_task.result()
                if not renewed:
                    execution_task.cancel()
                    await asyncio.gather(execution_task, return_exceptions=True)
                    raise RuntimeError("task execution lease was lost while the agent was running")
            result = await execution_task
            if result.outcome.status == AgentTaskStatus.SUCCEEDED:
                output = await self._results.load(result.outcome.result_ref or "")
                if output is None:
                    raise RuntimeError("task result output is unavailable for recovery checkpoint")
                checkpoint_version = await asyncio.to_thread(
                    store.save_checkpoint,
                    lease,
                    {
                        "phase": "result_persisted",
                        "result_ref": output.result_ref,
                        "value": output.value,
                        "quality_score": output.quality_score,
                        "agent_name": task.agent_name,
                        "retry_count": task.retry_count,
                        "side_effect_state": result.outcome.side_effect_state,
                        "effect": task.input.get("effect") or checkpoint_writer.last_checkpoint.get("effect"),
                    },
                    checkpoint_writer.version,
                )
                if checkpoint_version is None:
                    raise RuntimeError("task result recovery checkpoint could not be persisted")
                if not await asyncio.to_thread(store.complete, lease, result.outcome.result_ref or ""):
                    raise RuntimeError("task result was produced after execution lease ownership was lost")
            elif result.outcome.status in {AgentTaskStatus.WAITING_HUMAN, AgentTaskStatus.WAITING_CLIENT}:
                waiting_version = await asyncio.to_thread(
                    store.save_checkpoint,
                    lease,
                    {
                        "phase": "waiting",
                        "effect": task.input.get("effect") or checkpoint_writer.last_checkpoint.get("effect"),
                        "pending_id": result.outcome.pending_id,
                        "pending_kind": result.outcome.pending_kind,
                        "pending_record": {
                            "schema_version": 1,
                            "run_id": task.run_id,
                            "task_id": task.task_id,
                            "agent_name": result.outcome.agent_name,
                            "pending_id": result.outcome.pending_id,
                            "execution_id": result.outcome.pending_id,
                            "execution_subject": result.outcome.execution_subject,
                            "kind": result.outcome.pending_kind,
                            "payload": result.outcome.pending_payload,
                            "status": "pending",
                            "created_at": time.time(),
                            "expires_at": time.time() + 600,
                        },
                        "side_effect_state": result.outcome.side_effect_state,
                    },
                    checkpoint_writer.version,
                )
                if waiting_version is None:
                    raise RuntimeError("task waiting checkpoint could not be persisted")
                if not await asyncio.to_thread(store.release, lease, "waiting", "task_waiting_for_external_input"):
                    raise RuntimeError("task waiting state could not be committed to its execution lease")
            elif result.outcome.side_effect_state == "uncertain":
                await asyncio.to_thread(store.release, lease, "uncertain", "task_execution_outcome_uncertain")
            else:
                await asyncio.to_thread(store.release, lease, "available", result.task_result.error_code or "task_failed")
            return result
        except asyncio.CancelledError:
            next_status = (
                "available"
                if self._has_committed_tool_checkpoint(checkpoint_writer.last_checkpoint)
                else "uncertain" if task.input.get("effect") == "non_idempotent_write" else "available"
            )
            await asyncio.to_thread(store.release, lease, next_status, "task_execution_cancelled")
            execution_task.cancel()
            await asyncio.gather(execution_task, return_exceptions=True)
            raise
        except Exception:
            next_status = (
                "available"
                if self._has_committed_tool_checkpoint(checkpoint_writer.last_checkpoint)
                else "uncertain" if task.input.get("effect") == "non_idempotent_write" else "available"
            )
            await asyncio.to_thread(store.release, lease, next_status, "task_execution_interrupted")
            raise
        finally:
            heartbeat_task.cancel()
            await asyncio.gather(heartbeat_task, return_exceptions=True)

    async def _recover_terminal_tool_checkpoint(
        self,
        task: AgentTask,
        record: Mapping[str, Any],
        checkpoint: Mapping[str, Any],
    ) -> AgentTask | None:
        if checkpoint.get("task_result_terminal") is not True or "observation" not in checkpoint:
            return None
        effect = str(checkpoint.get("effect") or "")
        side_effect_state = str(checkpoint.get("side_effect_state") or "")
        if effect == "read":
            if side_effect_state != "none":
                return None
        elif effect in {"idempotent_write", "non_idempotent_write"}:
            if side_effect_state != "committed" or not checkpoint.get("operation_id") or not isinstance(checkpoint.get("operation"), Mapping):
                return None
        else:
            return None
        tool_name = checkpoint.get("tool_name")
        identity_fingerprint = checkpoint.get("tool_identity_fingerprint")
        schema_version = checkpoint.get("tool_schema_version")
        arguments_fingerprint_value = checkpoint.get("arguments_fingerprint")
        if (
            checkpoint.get("tool_checkpoint_schema_version") != 1
            or checkpoint.get("tool_identity_schema_version") != 1
            or not all(isinstance(value, str) and value for value in (tool_name, identity_fingerprint, schema_version, arguments_fingerprint_value))
        ):
            return None
        operation_id = str(checkpoint.get("operation_id") or "")
        result_ref = str(checkpoint.get("result_ref") or uuid.uuid5(
            _RESULT_NAMESPACE,
            f"{task.run_id}:{task.task_id}:{record.get('epoch')}:{operation_id}",
        ))
        quality_score = checkpoint.get("quality_score", 1.0)
        if isinstance(quality_score, bool) or not isinstance(quality_score, (int, float)) or not math.isfinite(quality_score) or not 0 <= quality_score <= 1:
            return None
        now = datetime.now(timezone.utc)
        result_checkpoint = {
            "phase": "result_persisted",
            "effect": effect,
            "side_effect_state": side_effect_state,
            "agent_name": task.agent_name,
            "retry_count": task.retry_count,
            "result_ref": result_ref,
            "value": checkpoint["observation"],
            "quality_score": float(quality_score),
            "operation_id": operation_id,
        }
        store = self._task_execution_lease_store
        record_status = record.get("status")
        if record_status in {"running", "available"}:
            lease = await asyncio.to_thread(
                store.claim,
                task.run_id,
                task.task_id,
                self._worker_id,
                self._task_execution_lease_seconds,
                owner_epoch=self._run_owner_epoch,
            )
            if lease is None:
                return None
            version = await asyncio.to_thread(
                store.save_checkpoint,
                lease,
                result_checkpoint,
                lease.checkpoint_version,
            )
            if version is None:
                return None
            if not await asyncio.to_thread(store.complete, lease, result_ref):
                return None
        elif record_status == "uncertain":
            if effect not in {"idempotent_write", "non_idempotent_write"} or record.get("run_owner_epoch") != self._run_owner_epoch:
                return None
            evidence = {
                "source": "provider",
                "outcome": "completed",
                "evidence_ref": f"tool-result:{operation_id}",
                "provider": str(checkpoint.get("provider") or ""),
                "operation_id": operation_id,
            }
            result_checkpoint["reconciliation"] = evidence
            resolved = await asyncio.to_thread(
                store.resolve_uncertain,
                task.run_id,
                task.task_id,
                int(record.get("epoch") or 0),
                "completed",
                result_ref,
                expected_owner_epoch=self._run_owner_epoch,
                reconciliation=evidence,
                checkpoint=result_checkpoint,
            )
            if not resolved:
                return None
        else:
            return None
        await self._results.save_output(ResolvedTaskOutput(
            run_id=task.run_id,
            task_id=task.task_id,
            result_ref=result_ref,
            value=checkpoint["observation"],
            quality_score=float(quality_score),
        ))
        existing = await self._results.get_task_result(task.run_id, task.task_id)
        if existing is None or existing.result_ref != result_ref or existing.status != AgentTaskStatus.SUCCEEDED:
            await self._results.save_task_result(TaskResult(
                task_id=task.task_id,
                run_id=task.run_id,
                agent_name=task.agent_name,
                status=AgentTaskStatus.SUCCEEDED,
                result_ref=result_ref,
                error_code=None,
                retry_count=task.retry_count,
                started_at=task.started_at or now,
                finished_at=now,
                metadata={
                    "source": "recovered_terminal_tool_checkpoint",
                    "operation_id": operation_id,
                    "side_effect_state": side_effect_state,
                },
            ))
        return replace(
            task,
            status=AgentTaskStatus.SUCCEEDED,
            error=None,
            result_ref=result_ref,
            started_at=task.started_at or now,
            finished_at=now,
            side_effect_state=side_effect_state,
        )

    async def _try_provider_reconciliation(
        self,
        task: AgentTask,
        record: Mapping[str, Any],
    ) -> dict[str, Any] | None:
        checkpoint = record.get("checkpoint")
        task_input = task.input if isinstance(task.input, Mapping) else {}
        if (
            not isinstance(checkpoint, Mapping)
            or checkpoint.get("phase") != "tool_execution_started"
            or checkpoint.get("effect") != "non_idempotent_write"
            or record.get("status") != "uncertain"
            or record.get("run_owner_epoch") != self._run_owner_epoch
        ):
            return None
        binding = self._agents.get(task.agent_name)
        if binding is None or not binding.available or not binding.delegable:
            return None
        arguments = task_input.get("arguments")
        if not isinstance(arguments, Mapping):
            return None
        task_scoped = binding.factory is not None
        agent = None if task_scoped else binding.agent
        try:
            descriptor = self._descriptors.get(task.agent_name)
            await self._authorize(task, descriptor)
            if task_scoped:
                agent = binding.factory(task.agent_name)
                if inspect.isawaitable(agent):
                    agent = await agent
            reconcile = getattr(agent, "reconcile_tool_operation", None)
            if not callable(reconcile):
                return None
            context = dict(self._base_context)
            context.update({
                "run_id": task.run_id,
                "task_id": task.task_id,
                "tool_arguments": dict(arguments),
                "operation_id": str(checkpoint.get("operation_id") or ""),
                "agent_fencing": {
                    "run_id": task.run_id,
                    "task_id": task.task_id,
                    "worker_id": self._worker_id,
                    "epoch": int(record.get("epoch") or 0),
                    "run_owner_epoch": self._run_owner_epoch,
                },
            })
            result = reconcile(str(checkpoint.get("tool_name") or ""), dict(checkpoint), context)
            if inspect.isawaitable(result):
                result = await result
            return result if isinstance(result, dict) else None
        except Exception:
            return None
        finally:
            if task_scoped and agent is not None:
                await self._cleanup(agent)

    async def _apply_provider_reconciliation(
        self,
        task: AgentTask,
        record: Mapping[str, Any],
        provider_result: Mapping[str, Any],
    ) -> bool:
        store = self._task_execution_lease_store
        outcome = provider_result.get("outcome")
        evidence_ref = provider_result.get("evidence_ref")
        if outcome not in {"completed", "not_applied"} or not isinstance(evidence_ref, str) or not evidence_ref.strip():
            return False
        epoch = record.get("epoch")
        if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 1:
            return False
        evidence = {
            "source": "provider",
            "outcome": outcome,
            "evidence_ref": evidence_ref,
            "provider": str(record.get("checkpoint", {}).get("provider") or ""),
            "operation_id": str(record.get("checkpoint", {}).get("operation_id") or ""),
        }
        retry_count = task.retry_count + 1
        if outcome == "not_applied":
            if retry_count >= task.retry_policy.max_attempts:
                checkpoint = {
                    "phase": "reconciled_failed",
                    "effect": "non_idempotent_write",
                    "operation_id": evidence["operation_id"],
                    "retry_count": retry_count,
                    "error_code": "provider_confirmed_not_applied_retry_exhausted",
                    "side_effect_state": "not_started",
                    "reconciliation": evidence,
                }
                resolved = await asyncio.to_thread(
                    store.resolve_uncertain,
                    task.run_id,
                    task.task_id,
                    epoch,
                    "failed",
                    expected_owner_epoch=self._run_owner_epoch,
                    reconciliation=evidence,
                    checkpoint=checkpoint,
                )
                if not resolved:
                    return False
                now = datetime.now(timezone.utc)
                await self._results.save_task_result(TaskResult(
                    task_id=task.task_id,
                    run_id=task.run_id,
                    agent_name=task.agent_name,
                    status=AgentTaskStatus.FAILED,
                    result_ref=None,
                    error_code="provider_confirmed_not_applied_retry_exhausted",
                    retry_count=retry_count,
                    started_at=task.started_at or now,
                    finished_at=now,
                    metadata={
                        "source": "agent_dispatcher",
                        "side_effect_state": "not_started",
                        "reconciliation_source": "provider",
                        "reconciliation_evidence_ref": evidence_ref,
                    },
                ))
                return True
            checkpoint = {
                "phase": "reconciled_retry",
                "effect": "non_idempotent_write",
                "operation_id": evidence["operation_id"],
                "retry_count": retry_count,
                "reconciliation": evidence,
            }
            resolved = await asyncio.to_thread(
                store.resolve_uncertain,
                task.run_id,
                task.task_id,
                epoch,
                "retry",
                expected_owner_epoch=self._run_owner_epoch,
                reconciliation=evidence,
                checkpoint=checkpoint,
            )
            return bool(resolved)

        result_value = provider_result.get("result")
        if result_value is None:
            return False
        quality_score = provider_result.get("quality_score", 1.0)
        if isinstance(quality_score, bool) or not isinstance(quality_score, (int, float)) or not math.isfinite(quality_score) or not 0 <= quality_score <= 1:
            return False
        result_ref = self._result_ref(task)
        finished_at = datetime.now(timezone.utc)
        await self._results.save_output(ResolvedTaskOutput(
            task.run_id,
            task.task_id,
            result_ref,
            result_value,
            float(quality_score),
        ))
        checkpoint = {
            "phase": "result_persisted",
            "result_ref": result_ref,
            "value": result_value,
            "quality_score": float(quality_score),
            "agent_name": task.agent_name,
            "retry_count": task.retry_count,
            "side_effect_state": "committed",
            "effect": "non_idempotent_write",
            "operation_id": evidence["operation_id"],
            "reconciliation": evidence,
        }
        resolved = await asyncio.to_thread(
            store.resolve_uncertain,
            task.run_id,
            task.task_id,
            epoch,
            "completed",
            result_ref,
            expected_owner_epoch=self._run_owner_epoch,
            reconciliation=evidence,
            checkpoint=checkpoint,
        )
        if not resolved:
            return False
        await self._results.save_task_result(TaskResult(
            task_id=task.task_id,
            run_id=task.run_id,
            agent_name=task.agent_name,
            status=AgentTaskStatus.SUCCEEDED,
            result_ref=result_ref,
            error_code=None,
            retry_count=task.retry_count,
            started_at=task.started_at or finished_at,
            finished_at=finished_at,
            metadata={
                "source": "agent_dispatcher",
                "side_effect_state": "committed",
                "reconciliation_source": "provider",
                "reconciliation_evidence_ref": evidence_ref,
            },
        ))
        return True

    def _build_uncertain_write_pending_record(
        self,
        task: AgentTask,
        record: Mapping[str, Any],
    ) -> dict[str, Any] | None:
        checkpoint = record.get("checkpoint")
        task_input = task.input if isinstance(task.input, Mapping) else {}
        if (
            not isinstance(checkpoint, Mapping)
            or checkpoint.get("phase") != "tool_execution_started"
            or checkpoint.get("effect") != "non_idempotent_write"
            or checkpoint.get("tool_checkpoint_schema_version") != 1
            or checkpoint.get("tool_identity_schema_version") != 1
        ):
            return None
        tool_name = str(checkpoint.get("tool_name") or task_input.get("tool_name") or "")
        arguments = task_input.get("arguments")
        if not tool_name or not isinstance(arguments, Mapping):
            return None
        arguments = dict(arguments)
        safe_arguments = redact_persisted_data(arguments)
        if safe_arguments != arguments:
            return None
        from clients.agents.operation_fingerprint import arguments_fingerprint

        fingerprint = arguments_fingerprint(arguments)
        operation = checkpoint.get("operation")
        identity_fingerprint = str(checkpoint.get("tool_identity_fingerprint") or "")
        schema_version = str(checkpoint.get("tool_schema_version") or "")
        if (
            not isinstance(operation, Mapping)
            or operation.get("effect") != "non_idempotent_write"
            or operation.get("arguments_fingerprint") != fingerprint
            or checkpoint.get("arguments_fingerprint") != fingerprint
            or not identity_fingerprint
            or not schema_version
        ):
            return None
        created_at = record.get("updated_at")
        if isinstance(created_at, bool) or not isinstance(created_at, (int, float)) or not math.isfinite(created_at):
            return None
        created_at = float(created_at)
        expires_at = created_at + 7 * 24 * 60 * 60
        context = self._base_context
        owner_id = str(context.get("owner_id") or "")
        client_id = str(context.get("client_id") or "")
        session_id = str(context.get("session_id") or self._session_id)
        execution_subject = client_id or owner_id or self._run_id
        if not execution_subject:
            return None
        epoch = record.get("epoch")
        if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 1:
            return None
        pending_id = str(uuid.uuid5(
            _PENDING_NAMESPACE,
            f"{task.run_id}:{task.task_id}:task-epoch-{epoch}:write-outcome",
        ))
        operation_id = str(checkpoint.get("operation_id") or "")
        payload = {
            "kind": "write_outcome_confirmation",
            "action": "write_outcome_confirmation",
            "tool": tool_name,
            "task": str(task_input.get("description") or task_input.get("task") or tool_name),
            "arguments": arguments,
            "effect": "non_idempotent_write",
            "provider": str(checkpoint.get("provider") or ""),
            "operation": dict(operation),
            "arguments_fingerprint": fingerprint,
            "tool_schema_version": schema_version,
            "tool_identity_schema_version": 1,
            "tool_identity_fingerprint": identity_fingerprint,
            "request_correlation_id": operation_id,
            "operation_id": operation_id,
            "recovery_checkpoint": True,
            "agent": task.agent_name,
            "agent_name": task.agent_name,
            "run_id": task.run_id,
            "session_id": session_id,
            "owner_id": owner_id,
            "client_id": client_id,
            "task_id": task.task_id,
            "pending_id": pending_id,
            "execution_id": pending_id,
            "status": "pending" if expires_at > time.time() else "expired",
            "created_at": created_at,
            "expires_at": expires_at,
            "retry_count": task.retry_count,
            "task_execution_epoch": epoch,
            "run_owner_epoch": int(record.get("run_owner_epoch") or 0),
        }
        return {
            "schema_version": 1,
            "run_id": task.run_id,
            "task_id": task.task_id,
            "agent_name": task.agent_name,
            "pending_id": pending_id,
            "execution_id": pending_id,
            "execution_subject": execution_subject,
            "kind": "write_outcome_confirmation",
            "payload": payload,
            "status": payload["status"],
            "created_at": created_at,
            "expires_at": expires_at,
        }

    async def recover_task_pending_snapshots(self, dag: AgentTaskDAG) -> list[dict[str, Any]]:
        if not isinstance(dag, AgentTaskDAG) or dag.run_id != self._run_id:
            raise ValueError("task DAG belongs to another Run")
        store = self._task_execution_lease_store
        if store is None:
            return []
        snapshots = []
        for task in dag.tasks:
            record = await asyncio.to_thread(store.get, task.run_id, task.task_id)
            if not isinstance(record, dict):
                continue
            checkpoint = record.get("checkpoint")
            if not isinstance(checkpoint, dict):
                continue
            if (
                record.get("status") == "running"
                and checkpoint.get("phase") == "tool_execution_started"
                and checkpoint.get("effect") == "non_idempotent_write"
            ):
                lease = await asyncio.to_thread(
                    store.claim,
                    task.run_id,
                    task.task_id,
                    self._worker_id,
                    lease_seconds=self._task_execution_lease_seconds,
                    owner_epoch=self._run_owner_epoch,
                )
                if lease is not None:
                    await asyncio.to_thread(
                        store.release,
                        lease,
                        "uncertain",
                        "worker_lost_during_non_idempotent_write",
                    )
                    record = await asyncio.to_thread(store.get, task.run_id, task.task_id) or {}
                    checkpoint = record.get("checkpoint") or {}
            pending_record = None
            if record.get("status") == "waiting":
                pending_record = checkpoint.get("pending_record")
            elif record.get("status") == "running":
                resume_checkpoint = checkpoint.get("resume_checkpoint")
                if isinstance(resume_checkpoint, Mapping) and checkpoint.get("effect") == "read":
                    pending_record = resume_checkpoint.get("pending_record")
            elif (
                record.get("status") == "uncertain"
                and checkpoint.get("recovery_disposition") != "fail_closed"
                and checkpoint.get("phase") == "tool_execution_started"
                and checkpoint.get("effect") == "non_idempotent_write"
            ):
                provider_result = await self._try_provider_reconciliation(task, record)
                if isinstance(provider_result, Mapping) and provider_result.get("outcome") in {"completed", "not_applied"}:
                    await self._apply_provider_reconciliation(task, record, provider_result)
                    record = await asyncio.to_thread(store.get, task.run_id, task.task_id) or record
                if record.get("status") == "uncertain":
                    pending_record = self._build_uncertain_write_pending_record(task, record)
            if isinstance(pending_record, Mapping):
                snapshots.append(dict(pending_record))
        return snapshots

    async def reconcile_task_execution_leases(self, dag: AgentTaskDAG) -> AgentTaskDAG:
        if not isinstance(dag, AgentTaskDAG) or dag.run_id != self._run_id:
            raise ValueError("task DAG belongs to another Run")
        store = self._task_execution_lease_store
        if store is None:
            return dag
        now = datetime.now(timezone.utc)
        updates = {}
        recovered_outputs = []
        recovered_task_results = []
        for task in dag.tasks:
            record = await asyncio.to_thread(store.get, task.run_id, task.task_id)
            if not isinstance(record, dict):
                continue
            checkpoint = record.get("checkpoint")
            if isinstance(checkpoint, dict) and checkpoint.get("recovery_disposition") == "fail_closed":
                updates[task.task_id] = replace(
                    task,
                    status=AgentTaskStatus.FAILED,
                    error="legacy_task_checkpoint_requires_fail_closed_recovery",
                    pending_id=None,
                    execution_subject=None,
                    finished_at=now,
                    side_effect_state="uncertain",
                )
            elif (
                isinstance(checkpoint, dict)
                and checkpoint.get("recovery_disposition") == "replay_read"
                and record.get("status") in {"running", "available"}
            ):
                updates[task.task_id] = replace(
                    task,
                    status=AgentTaskStatus.READY,
                    error=None,
                    pending_id=None,
                    execution_subject=None,
                    finished_at=None,
                    side_effect_state="none",
                )
            elif isinstance(checkpoint, dict) and checkpoint.get("phase") == "result_persisted":
                effect = checkpoint.get("effect") or task.input.get("effect")
                side_effect_state = str(checkpoint.get("side_effect_state") or "none")
                if side_effect_state == "uncertain" or (
                    effect != "read" and side_effect_state != "committed"
                ):
                    updates[task.task_id] = replace(
                        task,
                        status=AgentTaskStatus.FAILED,
                        error="uncertain_side_effect_reconciliation_required",
                        finished_at=now,
                        side_effect_state="uncertain",
                    )
                    continue
                if record.get("status") not in {"completed", "running", "available", "uncertain"}:
                    continue
                result_ref = str(checkpoint.get("result_ref") or record.get("result_ref") or "")
                if not result_ref or "value" not in checkpoint:
                    continue
                recovered_retry_count = int(checkpoint.get("retry_count", task.retry_count))
                recovered_agent_name = str(checkpoint.get("agent_name") or task.agent_name)
                recovered_quality_score = checkpoint.get("quality_score", 1.0)
                recovered_outputs.append({
                    "run_id": task.run_id,
                    "task_id": task.task_id,
                    "agent_name": recovered_agent_name,
                    "retry_count": recovered_retry_count,
                    "result_ref": result_ref,
                    "value": checkpoint["value"],
                    "quality_score": recovered_quality_score,
                })
                recovered_task_results.append(TaskResult(
                    task_id=task.task_id,
                    run_id=task.run_id,
                    agent_name=recovered_agent_name,
                    status=AgentTaskStatus.SUCCEEDED,
                    result_ref=result_ref,
                    error_code=None,
                    retry_count=recovered_retry_count,
                    started_at=task.started_at or now,
                    finished_at=now,
                    metadata={
                        "source": "agent_dispatcher",
                        "side_effect_state": side_effect_state,
                        "recovered_from_task_checkpoint": True,
                    },
                ))
                updates[task.task_id] = replace(
                    task,
                    status=AgentTaskStatus.SUCCEEDED,
                    result_ref=result_ref,
                    error=None,
                    finished_at=now,
                    side_effect_state=str(checkpoint.get("side_effect_state") or task.side_effect_state),
                )
            elif (
                record.get("status") in {"running", "available"}
                and isinstance(checkpoint, dict)
                and checkpoint.get("phase") == "agent_result_completed"
                and "result_data" in checkpoint
            ):
                effect = str(checkpoint.get("effect") or task.input.get("effect") or "unknown")
                side_effect_state = str(checkpoint.get("side_effect_state") or "")
                if (
                    side_effect_state not in {"none", "committed"}
                    or (
                        effect in {"idempotent_write", "non_idempotent_write"}
                        and side_effect_state != "committed"
                    )
                    or (effect == "read" and side_effect_state != "none")
                ):
                    updates[task.task_id] = replace(
                        task,
                        status=AgentTaskStatus.FAILED,
                        error="agent_result_side_effect_state_is_invalid",
                        finished_at=now,
                        side_effect_state="uncertain",
                    )
                else:
                    updates[task.task_id] = replace(
                        task,
                        status=AgentTaskStatus.READY,
                        result_ref=None,
                        error=None,
                        pending_id=None,
                        execution_subject=None,
                        finished_at=None,
                        side_effect_state=side_effect_state,
                    )
            elif (
                record.get("status") in {"running", "available", "uncertain"}
                and isinstance(checkpoint, dict)
                and checkpoint.get("phase") == "tool_execution_completed"
                and checkpoint.get("task_result_terminal") is True
                and "observation" in checkpoint
            ):
                recovered_task = await self._recover_terminal_tool_checkpoint(task, record, checkpoint)
                if recovered_task is not None:
                    updates[task.task_id] = recovered_task
                elif record.get("status") == "uncertain":
                    updates[task.task_id] = replace(
                        task,
                        status=AgentTaskStatus.FAILED,
                        error="uncertain_side_effect_reconciliation_required",
                        finished_at=now,
                        side_effect_state="uncertain",
                    )
            elif (
                record.get("status") == "running"
                and isinstance(checkpoint, dict)
                and checkpoint.get("phase") in {"resume_execution_started", "tool_execution_started", "tool_execution_completed"}
                and checkpoint.get("effect") == "read"
            ):
                resume_checkpoint = checkpoint.get("resume_checkpoint")
                pending_record = resume_checkpoint.get("pending_record") if isinstance(resume_checkpoint, Mapping) else None
                if isinstance(pending_record, Mapping):
                    pending_status = (
                        AgentTaskStatus.WAITING_CLIENT
                        if pending_record.get("kind") == "client_execution_required"
                        else AgentTaskStatus.WAITING_HUMAN
                    )
                    updates[task.task_id] = replace(
                        task,
                        status=pending_status,
                        pending_id=str(pending_record.get("pending_id") or checkpoint.get("pending_id") or ""),
                        execution_subject=str(pending_record.get("execution_subject") or ""),
                        started_at=task.started_at or now,
                        finished_at=None,
                        side_effect_state=task.side_effect_state,
                    )
            elif record.get("status") == "available" and isinstance(checkpoint, dict) and checkpoint.get("phase") == "reconciled_retry":
                checkpoint_retry_count = checkpoint.get("retry_count")
                if isinstance(checkpoint_retry_count, bool) or not isinstance(checkpoint_retry_count, int) or checkpoint_retry_count < 1:
                    updates[task.task_id] = replace(
                        task,
                        status=AgentTaskStatus.FAILED,
                        error="reconciled retry checkpoint is invalid",
                        finished_at=now,
                        side_effect_state="uncertain",
                    )
                else:
                    retry_count = max(task.retry_count + 1, checkpoint_retry_count)
                    if retry_count >= task.retry_policy.max_attempts:
                        updates[task.task_id] = replace(
                            task,
                            status=AgentTaskStatus.FAILED,
                            error="task retry limit has been reached after side-effect reconciliation",
                            retry_count=retry_count,
                            pending_id=None,
                            execution_subject=None,
                            finished_at=now,
                            side_effect_state="not_started",
                        )
                    else:
                        updates[task.task_id] = replace(
                            task,
                            status=AgentTaskStatus.READY,
                            error=None,
                            retry_count=retry_count,
                            pending_id=None,
                            execution_subject=None,
                            finished_at=None,
                            side_effect_state="not_started",
                        )
            elif record.get("status") == "failed" and isinstance(checkpoint, dict) and checkpoint.get("phase") == "reconciled_failed":
                retry_count = checkpoint.get("retry_count")
                error_code = str(checkpoint.get("error_code") or "reconciled_task_failed")
                side_effect_state = str(checkpoint.get("side_effect_state") or "uncertain")
                if isinstance(retry_count, bool) or not isinstance(retry_count, int) or retry_count < 1:
                    retry_count = task.retry_count + 1
                updates[task.task_id] = replace(
                    task,
                    status=AgentTaskStatus.FAILED,
                    error=error_code,
                    retry_count=retry_count,
                    pending_id=None,
                    execution_subject=None,
                    finished_at=now,
                    side_effect_state=side_effect_state,
                )
                existing_result = await self._results.get_task_result(task.run_id, task.task_id)
                if existing_result is None:
                    await self._results.save_task_result(TaskResult(
                        task_id=task.task_id,
                        run_id=task.run_id,
                        agent_name=task.agent_name,
                        status=AgentTaskStatus.FAILED,
                        result_ref=None,
                        error_code=error_code,
                        retry_count=retry_count,
                        started_at=task.started_at or now,
                        finished_at=now,
                        metadata={
                            "source": "agent_dispatcher",
                            "side_effect_state": side_effect_state,
                            "reconciliation_source": str((checkpoint.get("reconciliation") or {}).get("source") or ""),
                        },
                    ))
                elif existing_result.status != AgentTaskStatus.FAILED or existing_result.error_code != error_code:
                    raise TaskResultConflictError(
                        f"reconciled failed task result conflicts for task {task.task_id}"
                    )
            elif record.get("status") == "waiting" and isinstance(checkpoint, dict) and checkpoint.get("phase") == "waiting":
                pending_record = checkpoint.get("pending_record")
                if isinstance(pending_record, Mapping):
                    pending_status = (
                        AgentTaskStatus.WAITING_CLIENT
                        if pending_record.get("kind") == "client_execution_required"
                        else AgentTaskStatus.WAITING_HUMAN
                    )
                    updates[task.task_id] = replace(
                        task,
                        status=pending_status,
                        pending_id=str(pending_record.get("pending_id") or ""),
                        execution_subject=str(pending_record.get("execution_subject") or ""),
                        started_at=task.started_at or now,
                        finished_at=None,
                        side_effect_state=str(checkpoint.get("side_effect_state") or task.side_effect_state),
                    )
            elif record.get("status") == "uncertain":
                pending_record = self._build_uncertain_write_pending_record(task, record)
                if isinstance(pending_record, Mapping) and pending_record.get("status") == "pending":
                    updates[task.task_id] = replace(
                        task,
                        status=AgentTaskStatus.WAITING_HUMAN,
                        error=None,
                        pending_id=str(pending_record["pending_id"]),
                        execution_subject=str(pending_record["execution_subject"]),
                        started_at=task.started_at or now,
                        finished_at=None,
                        side_effect_state="uncertain",
                    )
                else:
                    updates[task.task_id] = replace(
                        task,
                        status=AgentTaskStatus.FAILED,
                        error="uncertain_side_effect_reconciliation_required",
                        finished_at=now,
                        side_effect_state="uncertain",
                    )
            elif (
                record.get("status") == "running"
                and isinstance(checkpoint, dict)
                and (checkpoint.get("effect") or task.input.get("effect") or "unknown") != "read"
            ):
                updates[task.task_id] = replace(
                    task,
                    status=AgentTaskStatus.FAILED,
                    error="uncertain_side_effect_reconciliation_required",
                    finished_at=now,
                    side_effect_state="uncertain",
                )
        if recovered_outputs:
            await self.restore_result_snapshot(recovered_outputs)
        for recovered_result in recovered_task_results:
            existing_result = await self._results.get_task_result(
                recovered_result.run_id,
                recovered_result.task_id,
            )
            if existing_result is None:
                await self._results.save_task_result(recovered_result)
            elif (
                existing_result.status != AgentTaskStatus.SUCCEEDED
                or existing_result.result_ref != recovered_result.result_ref
            ):
                raise TaskResultConflictError(
                    f"recovered task result conflicts for task {recovered_result.task_id}"
                )
        if not updates:
            return dag
        return AgentTaskDAG(
            dag.run_id,
            tuple(updates.get(task.task_id, task) for task in dag.tasks),
        )

    @staticmethod
    def _has_committed_tool_checkpoint(checkpoint: Mapping[str, Any]) -> bool:
        if not isinstance(checkpoint, Mapping):
            return False
        if (
            checkpoint.get("effect") not in {"idempotent_write", "non_idempotent_write"}
            or checkpoint.get("side_effect_state") != "committed"
        ):
            return False
        if checkpoint.get("phase") == "tool_execution_completed":
            return checkpoint.get("task_result_terminal") is True and "observation" in checkpoint
        if checkpoint.get("phase") == "agent_result_completed":
            return "result_data" in checkpoint
        return False

    async def _renew_task_execution_lease(self, lease: Any) -> bool:
        interval = max(1.0, self._task_execution_lease_seconds / 3)
        while True:
            await asyncio.sleep(interval)
            if not await asyncio.to_thread(self._task_execution_lease_store.renew, lease):
                return False

    async def _execute_unleased(
        self,
        task: AgentTask,
        *,
        stream_callback: Callable[[str], Any | Awaitable[Any]] | None = None,
        checkpoint_callback: Callable[[Mapping[str, Any]], Awaitable[int]] | None = None,
        resume_checkpoint: Mapping[str, Any] | None = None,
        fencing: Mapping[str, Any] | None = None,
    ) -> TaskDispatchResult:
        self._assert_task(task)
        started_at = task.started_at or datetime.now(timezone.utc)
        binding = self._agents.get(task.agent_name)
        if binding is None:
            return await self._failure(
                task,
                started_at,
                "agent_not_registered",
                f"agent {task.agent_name} is not registered for this run",
            )
        if not binding.available:
            return await self._failure(
                task,
                started_at,
                "agent_unavailable",
                f"agent {task.agent_name} is not available",
            )
        descriptor = self._descriptors.get(task.agent_name)
        if not binding.delegable or (descriptor is not None and not descriptor.allowed):
            return await self._failure(
                task,
                started_at,
                "agent_not_delegable",
                f"agent {task.agent_name} is not delegable for this run",
            )

        try:
            await self._authorize(task, descriptor)
        except AgentTaskDispatchError as error:
            return await self._failure(task, started_at, error.code, error.message)
        except Exception as error:
            return await self._failure(
                task,
                started_at,
                "authorization_failed",
                f"authorization check failed: {type(error).__name__}",
            )

        try:
            self._validate_input(task)
        except AgentTaskDispatchError as error:
            return await self._failure(task, started_at, error.code, error.message)

        try:
            dependency_results = await self._load_dependency_results(task)
        except AgentTaskDispatchError as error:
            return await self._failure(task, started_at, error.code, error.message)
        task_context = self._context_factory.create(task, dependency_results=dependency_results)
        request = self._build_request(task, task_context)
        if checkpoint_callback is not None:
            private_context = dict(request.private_context or {})
            private_context["_agent_task_checkpoint"] = checkpoint_callback
            if isinstance(resume_checkpoint, Mapping):
                private_context["_agent_task_resume_checkpoint"] = dict(resume_checkpoint)
            request = replace(request, private_context=private_context)
        if fencing is not None:
            request_context = dict(request.context)
            request_context["agent_fencing"] = dict(fencing)
            request = AgentExecutionRequest(
                task_id=request.task_id,
                run_id=request.run_id,
                session_id=request.session_id,
                agent_name=request.agent_name,
                task_input=request.task_input,
                context=request_context,
                private_context=request.private_context,
                context_snapshot=request.context_snapshot,
                llm_budget=request.llm_budget,
                model_router=request.model_router,
                metadata={**dict(request.metadata), "agent_fencing": dict(fencing)},
            )
        callback = stream_callback if stream_callback is not None else self._stream_callback
        agent = None
        task_scoped = binding.factory is not None
        acquired_lock = None
        try:
            if task_scoped:
                try:
                    created = binding.factory(task.agent_name)
                    if inspect.isawaitable(created):
                        created = await created
                    agent = created
                except asyncio.CancelledError:
                    raise
                except Exception as error:
                    raise AgentTaskDispatchError(
                        "agent_creation_failed",
                        f"failed to create agent {task.agent_name}: {type(error).__name__}",
                    ) from error
            else:
                agent = binding.agent
                acquired_lock = self._agent_lock(task.agent_name)
                await acquired_lock.acquire()

            if agent is None or not callable(getattr(agent, "execute", None)):
                raise AgentTaskDispatchError("agent_unavailable", f"agent {task.agent_name} has no execute method")
            if _is_disabled(getattr(agent, "available", True)) or _is_disabled(getattr(agent, "enabled", True)):
                raise AgentTaskDispatchError("agent_unavailable", f"agent {task.agent_name} is disabled")
            if _is_disabled(getattr(agent, "delegable", True)) or _is_disabled(getattr(agent, "allow_delegation", True)):
                raise AgentTaskDispatchError("agent_not_delegable", f"agent {task.agent_name} disallows delegation")

            previous_budget = self._prepare_budget(agent)
            try:
                result = agent.execute(
                    *request.agent_call_arguments(),
                    callback,
                )
                if inspect.isawaitable(result):
                    result = await result
            finally:
                self._restore_budget(agent, previous_budget, task_scoped)
        except asyncio.CancelledError:
            raise
        except AgentTaskDispatchError as error:
            return await self._failure(task, started_at, error.code, error.message)
        except Exception as error:
            return await self._failure(
                task,
                started_at,
                "agent_execution_failed",
                f"{type(error).__name__}: {error}",
                side_effect_state=self._uncertain_side_effect(task),
            )
        finally:
            if acquired_lock is not None:
                acquired_lock.release()
            if task_scoped and agent is not None:
                await self._cleanup(agent)

        return await self._normalize_result(task, started_at, agent, request, result)

    def _assert_task(self, task: AgentTask) -> None:
        if not isinstance(task, AgentTask):
            raise TypeError("task must be an AgentTask")
        if task.run_id != self._run_id:
            raise ValueError("task belongs to another Run")

    async def _authorize(
        self,
        task: AgentTask,
        descriptor: AgentDescriptor | None,
    ) -> None:
        context = self._base_context
        if descriptor is not None and not descriptor.allowed:
            raise AgentTaskDispatchError("agent_unauthorized", f"agent {task.agent_name} is not in the allowlist")
        if task.input.get("execution_location") == "client" and not client_capability_allowed(task.input, context):
            raise AgentTaskDispatchError("client_capability_denied", "client capability is not authorized for this task")
        tool_agent_kinds = {"task_mcp": "mcp", "task_figma": "rest", "task_skill": "skill"}
        expected_kind = tool_agent_kinds.get(task.agent_name)
        capability_id = task.input.get("capability_id")
        tool_name = task.input.get("tool_name")
        bound_capability = None
        authorized = context.get("authorized_capabilities")
        requested = {
            str(value)
            for value in (
                task.input.get("required_capability"),
                capability_id,
                tool_name,
                task.input.get("permission"),
            )
            if value
        }
        capabilities = context.get("capabilities")
        if capability_id and isinstance(capabilities, (list, tuple)):
            candidate = next(
                (
                    item for item in capabilities
                    if isinstance(item, Mapping) and str(item.get("id") or "") == str(capability_id)
                ),
                None,
            )
            if candidate is not None:
                requested.update(
                    str(value)
                    for value in (
                        candidate.get("name"),
                        candidate.get("permission"),
                        *(candidate.get("capability_aliases") or ()),
                    )
                    if value
                )
        if self._run_id and authorized is not None:
            if not isinstance(authorized, (list, tuple, set)):
                raise AgentTaskDispatchError("capability_denied", "run authorization capabilities are invalid")
            allowed = {str(item) for item in authorized}
            if requested and "*" not in allowed and not requested.intersection(allowed):
                raise AgentTaskDispatchError("capability_denied", "task capability is not authorized for this run")
        if (expected_kind is not None or tool_name is not None) and (
            not isinstance(capability_id, str)
            or not capability_id
            or not isinstance(tool_name, str)
            or not tool_name
        ):
            raise AgentTaskDispatchError(
                "capability_not_registered",
                "tool-backed task must reference a registered capability and tool name",
            )
        if capability_id:
            capabilities = context.get("capabilities")
            if not isinstance(capabilities, (list, tuple)):
                raise AgentTaskDispatchError("capability_not_registered", "run capability registry is unavailable")
            bound_capability = next(
                (
                    item for item in capabilities
                    if isinstance(item, Mapping) and str(item.get("id") or "") == str(capability_id)
                ),
                None,
            )
            if bound_capability is None:
                raise AgentTaskDispatchError("capability_not_registered", "task capability is not registered for this Run")
            if (
                (tool_name is not None and bound_capability.get("name") != tool_name)
                or (expected_kind is not None and bound_capability.get("kind") != expected_kind)
            ):
                raise AgentTaskDispatchError("capability_identity_mismatch", "task tool identity does not match the Run capability")
            if task.input.get("permission") != bound_capability.get("permission"):
                raise AgentTaskDispatchError("capability_permission_mismatch", "task permission does not match the Run capability")
            aliases = bound_capability.get("capability_aliases") or ()
            required_capability = task.input.get("required_capability")
            if required_capability and required_capability not in {
                str(capability_id),
                bound_capability.get("name"),
                bound_capability.get("permission"),
                *aliases,
            }:
                raise AgentTaskDispatchError("capability_identity_mismatch", "required capability does not match the Run capability")
        aliases = bound_capability.get("capability_aliases") or () if bound_capability else ()
        required = {
            str(value)
            for value in (
                task.input.get("required_capability"),
                capability_id,
                tool_name,
                task.input.get("permission"),
                bound_capability.get("name") if bound_capability else None,
                *aliases,
            )
            if value
        }
        if self._run_id and authorized is not None:
            if not isinstance(authorized, (list, tuple, set)):
                raise AgentTaskDispatchError("capability_denied", "run authorization capabilities are invalid")
            allowed = {str(item) for item in authorized}
            if required and "*" not in allowed and not required.intersection(allowed):
                raise AgentTaskDispatchError("capability_denied", "task capability is not authorized for this run")
        if self._authorization_checker is not None:
            result = self._authorization_checker(task, context)
            if inspect.isawaitable(result):
                result = await result
            if not bool(result):
                raise AgentTaskDispatchError("authorization_denied", "run policy denied task delegation")

    @staticmethod
    def _validate_input(task: AgentTask) -> None:
        schema = task.input_schema or {"type": "object"}
        try:
            AgentTaskDispatcher._validate_json_schema(task.input, schema)
        except ValueError as error:
            raise AgentTaskDispatchError("input_schema_mismatch", f"task input does not match schema: {error}") from error

    @classmethod
    def _validate_json_schema(cls, value: Any, schema: Mapping[str, Any]) -> None:
        if not isinstance(schema, Mapping):
            raise ValueError("schema is not an object")
        expected = schema.get("type")
        checks = {
            "object": lambda item: isinstance(item, Mapping),
            "array": lambda item: isinstance(item, (list, tuple)),
            "string": lambda item: isinstance(item, str),
            "integer": lambda item: isinstance(item, int) and not isinstance(item, bool),
            "number": lambda item: isinstance(item, (int, float)) and not isinstance(item, bool),
            "boolean": lambda item: isinstance(item, bool),
            "null": lambda item: item is None,
        }
        if expected in checks and not checks[expected](value):
            raise ValueError(f"expected {expected}")
        if "enum" in schema and value not in schema["enum"]:
            raise ValueError("value is outside enum")
        if isinstance(value, Mapping):
            properties = schema.get("properties") or {}
            required = schema.get("required") or []
            if not isinstance(properties, Mapping):
                raise ValueError("properties must be an object")
            if any(key not in value for key in required):
                raise ValueError("required fields are missing")
            if schema.get("additionalProperties") is False and set(value) - set(properties):
                raise ValueError("unsupported fields are present")
            for key, item in value.items():
                if key in properties:
                    cls._validate_json_schema(item, properties[key])
        if isinstance(value, (list, tuple)) and schema.get("items"):
            for item in value:
                cls._validate_json_schema(item, schema["items"])

    async def _load_dependency_results(self, task: AgentTask) -> Mapping[str, Any]:
        if not task.dependencies:
            return MappingProxyType({})
        get_task_result = getattr(self._results, "get_task_result", None)
        load_output = getattr(self._results, "load", None)
        if not callable(get_task_result) or not callable(load_output):
            raise AgentTaskDispatchError("dependency_result_store_unavailable", "dependency results are unavailable")
        outputs = {}
        total_size = 0
        for dependency_id in task.dependencies:
            task_result = await get_task_result(task.run_id, dependency_id)
            if (
                task_result is None
                or task_result.run_id != task.run_id
                or task_result.task_id != dependency_id
                or task_result.status != AgentTaskStatus.SUCCEEDED
                or not task_result.result_ref
            ):
                raise AgentTaskDispatchError(
                    "dependency_result_missing",
                    f"successful result for dependency {dependency_id} is unavailable",
                )
            output = await load_output(task_result.result_ref)
            if (
                output is None
                or output.run_id != task.run_id
                or output.task_id != dependency_id
            ):
                raise AgentTaskDispatchError(
                    "dependency_result_invalid",
                    f"result for dependency {dependency_id} failed identity validation",
                )
            try:
                output_size = len(json.dumps(output.value, ensure_ascii=False, default=str).encode("utf-8"))
            except Exception as error:
                raise AgentTaskDispatchError(
                    "dependency_result_invalid",
                    f"result for dependency {dependency_id} is not serializable",
                ) from error
            if output_size > 65536:
                raise AgentTaskDispatchError(
                    "dependency_result_too_large",
                    f"result for dependency {dependency_id} exceeds the context limit",
                )
            total_size += output_size
            if total_size > 262144:
                raise AgentTaskDispatchError(
                    "dependency_result_too_large",
                    "combined dependency results exceed the context limit",
                )
            outputs[dependency_id] = output.value
        return MappingProxyType(outputs)

    def _build_request(self, task: AgentTask, execution: TaskExecutionContext) -> AgentExecutionRequest:
        context = execution.agent_context()
        context["task_execution_request"] = {
            "task_id": task.task_id,
            "run_id": task.run_id,
            "agent_name": task.agent_name,
            "privacy": "task_scoped",
        }
        if task.model_id:
            context["model_id"] = task.model_id
        if self._llm_budget is not None:
            context["llm_budget"] = self._llm_budget
        if self._model_router is not None:
            context["model_router"] = self._model_router
        snapshot = (
            self._context_snapshot.metadata()
            if self._context_snapshot is not None
            else context.get("context_snapshot")
        )
        return AgentExecutionRequest(
            task_id=task.task_id,
            run_id=task.run_id,
            session_id=self._session_id,
            agent_name=task.agent_name,
            task_input=task.input,
            context=context,
            private_context=execution.private_context,
            context_snapshot=snapshot,
            llm_budget=self._llm_budget,
            model_router=self._model_router,
        )

    def _prepare_budget(self, agent: Any) -> tuple[bool, Any, Any]:
        if self._llm_budget is None:
            return False, None, None
        previous = (getattr(agent, "llm_budget", None), getattr(agent, "model_router", None))
        try:
            if callable(getattr(agent, "set_llm_budget", None)):
                agent.set_llm_budget(self._llm_budget, self._model_router)
            else:
                agent.llm_budget = self._llm_budget
                if self._model_router is not None:
                    agent.model_router = self._model_router
        except Exception:
            return False, None, None
        return True, previous[0], previous[1]

    @staticmethod
    def _restore_budget(agent: Any, previous: tuple[bool, Any, Any], task_scoped: bool) -> None:
        applied, budget, router = previous
        if not applied or task_scoped:
            return
        try:
            if callable(getattr(agent, "set_llm_budget", None)):
                agent.set_llm_budget(budget, router)
            else:
                agent.llm_budget = budget
                agent.model_router = router
        except Exception:
            pass

    @property
    def cleanup_errors(self) -> tuple[Mapping[str, str], ...]:
        return tuple(dict(item) for item in self._cleanup_errors)

    async def _cleanup(self, agent: Any) -> None:
        for name in ("aclose", "close", "cleanup", "dispose", "release"):
            method = getattr(agent, name, None)
            if not callable(method):
                continue
            try:
                async with asyncio.timeout(self._cleanup_timeout_seconds):
                    result = method()
                    if inspect.isawaitable(result):
                        await result
            except asyncio.CancelledError:
                raise
            except Exception as error:
                self._cleanup_errors.append({
                    "agent": str(getattr(agent, "name", type(agent).__name__)),
                    "operation": name,
                    "error": f"{type(error).__name__}: {error}",
                })
            return

    def _agent_lock(self, agent_name: str) -> asyncio.Lock:
        lock = self._locks.get(agent_name)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[agent_name] = lock
        return lock

    @staticmethod
    def _uncertain_side_effect(task: AgentTask) -> str:
        effect = task.input.get("effect")
        if effect in {"non_idempotent_write", "idempotent_write"}:
            return "uncertain"
        return "none"

    async def _failure(
        self,
        task: AgentTask,
        started_at: datetime,
        code: str,
        message: str,
        *,
        side_effect_state: str | None = None,
    ) -> TaskDispatchResult:
        finished_at = datetime.now(timezone.utc)
        error_code = _safe_error_code(code, "agent_failure")
        resolved_side_effect = side_effect_state
        if resolved_side_effect is None:
            resolved_side_effect = task.side_effect_state
            if resolved_side_effect == "none" and task.input.get("effect") in {"idempotent_write", "non_idempotent_write"}:
                resolved_side_effect = "not_started"
        metadata = {
            "source": "agent_dispatcher",
            "error_message": _safe_message(message, "agent task failed"),
            "side_effect_state": resolved_side_effect,
        }
        task_result = TaskResult(
            task_id=task.task_id,
            run_id=task.run_id,
            agent_name=task.agent_name,
            status=AgentTaskStatus.FAILED,
            result_ref=None,
            error_code=error_code,
            retry_count=task.retry_count,
            started_at=started_at,
            finished_at=finished_at,
            metadata=metadata,
        )
        await self._results.save_task_result(task_result)
        outcome = TaskExecutionOutcome(
            status=AgentTaskStatus.FAILED,
            error=error_code,
            side_effect_state=metadata["side_effect_state"],
        )
        return TaskDispatchResult(
            task=task,
            task_result=task_result,
            outcome=outcome,
            agent_name=task.agent_name,
            agent_instance_id="unavailable",
        )

    async def _normalize_result(
        self,
        task: AgentTask,
        started_at: datetime,
        agent: Any,
        request: AgentExecutionRequest,
        result: Any,
    ) -> TaskDispatchResult:
        if not isinstance(result, AgentResult):
            return await self._failure(
                task,
                started_at,
                "invalid_agent_result",
                f"agent returned {type(result).__name__} instead of AgentResult",
                side_effect_state=self._uncertain_side_effect(task),
            )
        target_status = _AGENT_STATUS_TO_TASK_STATUS.get(result.status)
        if target_status is None:
            return await self._failure(
                task,
                started_at,
                "unsupported_agent_status",
                f"unsupported agent status: {getattr(result.status, 'value', result.status)}",
                side_effect_state=self._uncertain_side_effect(task),
            )
        metadata = redact_persisted_data(result.metadata or {}, additional_sensitive_keys=("thought_process", "tool_calls"))
        side_effect = metadata.get("side_effect_state") or self._uncertain_side_effect(task)
        if side_effect not in _SIDE_EFFECT_STATES:
            side_effect = "none"
        common = {
            "source": "agent_dispatcher",
            "agent_status": str(getattr(result.status, "value", result.status)),
            "side_effect_state": side_effect,
            "model_id": task.model_id or metadata.get("model_id"),
            "error_message": _safe_message(result.message, "") if result.message else None,
        }
        common = {key: value for key, value in common.items() if value is not None}
        finished_at = datetime.now(timezone.utc)

        if target_status == AgentTaskStatus.SUCCEEDED:
            value = result.data if result.data is not None else result.message
            if not self._has_output(value):
                return await self._failure(
                    task,
                    started_at,
                    "agent_empty_result",
                    "agent completed without a result",
                    side_effect_state=side_effect,
                )
            result_ref = self._result_ref(task)
            quality = metadata.get("quality_score", 1.0)
            if isinstance(quality, bool) or not isinstance(quality, (int, float)) or not math.isfinite(quality) or not 0 <= quality <= 1:
                quality = 1.0
            output = ResolvedTaskOutput(task.run_id, task.task_id, result_ref, value, float(quality))
            try:
                await self._results.save_output(output)
            except TaskResultConflictError:
                return await self._failure(
                    task,
                    started_at,
                    "result_reference_conflict",
                    f"result_ref {result_ref} is already bound",
                    side_effect_state=side_effect,
                )
            task_result = TaskResult(
                task_id=task.task_id,
                run_id=task.run_id,
                agent_name=task.agent_name,
                status=AgentTaskStatus.SUCCEEDED,
                result_ref=result_ref,
                error_code=None,
                retry_count=task.retry_count,
                started_at=started_at,
                finished_at=finished_at,
                metadata=common,
            )
            await self._results.save_task_result(task_result)
            outcome = TaskExecutionOutcome(
                status=AgentTaskStatus.SUCCEEDED,
                result_ref=result_ref,
                side_effect_state=side_effect,
            )
        elif target_status == AgentTaskStatus.FAILED:
            error_code = _safe_error_code(
                metadata.get("error_code") or getattr(result.status, "name", None),
                "agent_failure",
            )
            task_result = TaskResult(
                task_id=task.task_id,
                run_id=task.run_id,
                agent_name=task.agent_name,
                status=AgentTaskStatus.FAILED,
                result_ref=None,
                error_code=error_code,
                retry_count=task.retry_count,
                started_at=started_at,
                finished_at=finished_at,
                metadata=common,
            )
            await self._results.save_task_result(task_result)
            outcome = TaskExecutionOutcome(
                status=AgentTaskStatus.FAILED,
                error=error_code,
                side_effect_state=side_effect,
            )
        else:
            pending = self._pending_fields(task, target_status, result, metadata, request)
            if pending is None:
                return await self._failure(
                    task,
                    started_at,
                    "invalid_pending",
                    "agent returned an invalid pending payload",
                    side_effect_state=side_effect,
                )
            common.update({
                "pending_id": pending["pending_id"],
                "pending_kind": pending["pending_kind"],
            })
            task_result = TaskResult(
                task_id=task.task_id,
                run_id=task.run_id,
                agent_name=task.agent_name,
                status=target_status,
                result_ref=None,
                error_code=None,
                retry_count=task.retry_count,
                started_at=started_at,
                finished_at=None,
                metadata=common,
            )
            await self._results.save_task_result(task_result)
            outcome = TaskExecutionOutcome(
                status=target_status,
                pending_id=pending["pending_id"],
                agent_name=task.agent_name,
                execution_subject=pending["execution_subject"],
                pending_kind=pending["pending_kind"],
                pending_payload=pending["pending_payload"],
                expires_at=pending["expires_at"],
                side_effect_state=side_effect,
            )

        return TaskDispatchResult(
            task=task,
            task_result=task_result,
            outcome=outcome,
            agent_name=task.agent_name,
            agent_instance_id=str(id(agent)),
        )

    @staticmethod
    def _has_output(value: Any) -> bool:
        if value is None:
            return False
        if isinstance(value, str):
            return bool(value.strip())
        if isinstance(value, (list, tuple, dict)):
            return bool(value)
        return True

    def _result_ref(self, task: AgentTask) -> str:
        token = uuid.uuid5(
            _RESULT_NAMESPACE,
            f"{task.run_id}:{task.task_id}:attempt-{task.retry_count}",
        )
        return f"result://{task.run_id}/{task.task_id}/{token}"

    def _pending_fields(
        self,
        task: AgentTask,
        status: AgentTaskStatus,
        result: AgentResult,
        metadata: Mapping[str, Any],
        request: AgentExecutionRequest,
    ) -> dict[str, Any] | None:
        data = result.data if isinstance(result.data, Mapping) else {}
        if status == AgentTaskStatus.WAITING_CLIENT:
            pending_kind = "client_execution_required"
        else:
            candidate = str(data.get("kind") or data.get("action") or metadata.get("pending_kind") or "tool_approval")
            if candidate not in _HUMAN_PENDING_KINDS:
                return None
            pending_kind = candidate

        pending_id = str(uuid.uuid5(
            _PENDING_NAMESPACE,
            f"{task.run_id}:{task.task_id}:attempt-{task.retry_count}:{pending_kind}{':resume-' + str(request.context.get('approved_pending_id')) if request.context.get('approved_pending_id') else ''}",
        ))
        subject = (
            data.get("execution_subject")
            or request.context.get("client_id")
            or request.context.get("owner_id")
            or task.run_id
        )
        if not isinstance(subject, str) or not subject.strip():
            return None

        payload = redact_persisted_data(
            dict(data),
            additional_sensitive_keys=("thought_process", "tool_calls", "private_data"),
        )
        payload.update({
            "pending_id": pending_id,
            "execution_id": pending_id,
            "agent": task.agent_name,
            "agent_name": task.agent_name,
            "run_id": task.run_id,
            "session_id": self._session_id,
            "task_id": task.task_id,
            "kind": pending_kind,
            "status": "pending",
            "retry_count": task.retry_count,
        })
        expires_value = data.get("expires_at") or metadata.get("expires_at")
        if isinstance(expires_value, bool) or not isinstance(expires_value, (int, float)) or not math.isfinite(expires_value):
            expires_at = time.time() + 600
        else:
            expires_at = float(expires_value)
        if expires_at <= time.time():
            expires_at = time.time() + 600

        return {
            "pending_id": pending_id,
            "execution_subject": subject,
            "pending_kind": pending_kind,
            "pending_payload": dict(_freeze(payload)),
            "expires_at": expires_at,
        }
