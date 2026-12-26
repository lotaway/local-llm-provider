import asyncio
import inspect
import os
import time
import uuid
from datetime import datetime
from dataclasses import dataclass, replace
from typing import Awaitable, Callable

from application.runtime.llm_budget import AsyncGlobalLimiter
from application.runtime.task_failure_policy import TaskFailurePolicy
from domain.runtime.task_dag import AgentTask, AgentTaskDAG, AgentTaskStatus


def _global_task_concurrency() -> int:
    try:
        value = int(os.getenv("MAX_AGENT_TASK_CONCURRENCY_GLOBAL", "8"))
    except (TypeError, ValueError):
        value = 8
    return min(max(value, 1), 512)


def _global_task_limiter():
    backend = os.getenv("GLOBAL_CONCURRENCY_BACKEND", "memory").strip().lower()
    limit = _global_task_concurrency()
    if backend == "redis":
        from application.runtime.distributed_semaphore import get_redis_global_limiter
        return get_redis_global_limiter("task", limit)
    if backend != "memory":
        raise RuntimeError("GLOBAL_CONCURRENCY_BACKEND must be memory or redis")
    return AsyncGlobalLimiter(limit)


GLOBAL_TASK_LIMITER = _global_task_limiter()


@dataclass(frozen=True, slots=True)
class TaskExecutionOutcome:
    status: AgentTaskStatus
    result_ref: str | None = None
    error: str | None = None
    pending_id: str | None = None
    agent_name: str | None = None
    execution_subject: str | None = None
    pending_kind: str | None = None
    pending_payload: dict | None = None
    expires_at: float | None = None
    side_effect_state: str | None = None

    def __post_init__(self):
        if self.status not in {
            AgentTaskStatus.READY,
            AgentTaskStatus.SUCCEEDED,
            AgentTaskStatus.FAILED,
            AgentTaskStatus.WAITING_HUMAN,
            AgentTaskStatus.WAITING_CLIENT,
            AgentTaskStatus.CANCELLED,
        }:
            raise ValueError("task execution outcome status is invalid")
        if self.status == AgentTaskStatus.SUCCEEDED and not self._valid_text(self.result_ref):
            raise ValueError("successful task outcome requires result_ref")
        if self.status == AgentTaskStatus.FAILED and not self._valid_text(self.error):
            raise ValueError("failed task outcome requires error")
        if self.side_effect_state is not None and self.side_effect_state not in {"none", "not_started", "committed", "uncertain"}:
            raise ValueError("task side effect state is invalid")
        if self.status in {AgentTaskStatus.WAITING_HUMAN, AgentTaskStatus.WAITING_CLIENT}:
            required = (self.pending_id, self.agent_name, self.execution_subject, self.pending_kind)
            if any(not self._valid_text(value) for value in required) or not isinstance(self.pending_payload, dict):
                raise ValueError("waiting task outcome requires pending identity and payload")
            if self.status == AgentTaskStatus.WAITING_CLIENT and self.pending_kind != "client_execution_required":
                raise ValueError("waiting client outcome requires client_execution_required pending kind")
            if self.status == AgentTaskStatus.WAITING_HUMAN and self.pending_kind not in {"operation_approval", "tool_approval", "mcp_auth_required", "write_outcome_confirmation"}:
                raise ValueError("waiting human outcome requires a human approval pending kind")

    @staticmethod
    def _valid_text(value):
        return isinstance(value, str) and bool(value.strip())


@dataclass(frozen=True, slots=True)
class TaskDAGExecution:
    dag: AgentTaskDAG

    @property
    def waiting_task_ids(self) -> tuple[str, ...]:
        return tuple(
            task.task_id for task in self.dag.tasks
            if task.status in {AgentTaskStatus.WAITING_HUMAN, AgentTaskStatus.WAITING_CLIENT}
        )

    @property
    def blocked_task_ids(self) -> tuple[str, ...]:
        return tuple(task.task_id for task in self.dag.tasks if task.status == AgentTaskStatus.SKIPPED)

    @property
    def completed(self) -> bool:
        terminal = {AgentTaskStatus.SUCCEEDED, AgentTaskStatus.FAILED, AgentTaskStatus.CANCELLED, AgentTaskStatus.SKIPPED}
        return all(task.status in terminal for task in self.dag.tasks)


class TaskDAGScheduler:
    def __init__(
        self,
        max_concurrency: int | None = None,
        global_semaphore: asyncio.Semaphore | None = None,
        resource_available: Callable[[AgentTask], bool | Awaitable[bool]] | None = None,
        pending_registry=None,
        observability=None,
        session_id="",
        max_concurrency_per_agent: int | None = None,
    ):
        if max_concurrency is None:
            try:
                max_concurrency = int(os.getenv("AGENT_ORCHESTRATION_MAX_PARALLEL_TASKS", "4"))
            except (TypeError, ValueError):
                max_concurrency = 4
            max_concurrency = min(max(max_concurrency, 1), 64)
        if isinstance(max_concurrency, bool) or not isinstance(max_concurrency, int) or not 1 <= max_concurrency <= 64:
            raise ValueError("max_concurrency must be between 1 and 64")
        self._max_concurrency = max_concurrency
        if max_concurrency_per_agent is None:
            try:
                max_concurrency_per_agent = int(os.getenv("AGENT_ORCHESTRATION_MAX_PARALLEL_PER_AGENT", "2"))
            except (TypeError, ValueError):
                max_concurrency_per_agent = 2
            max_concurrency_per_agent = min(max(max_concurrency_per_agent, 1), 64)
        if isinstance(max_concurrency_per_agent, bool) or not isinstance(max_concurrency_per_agent, int) or not 1 <= max_concurrency_per_agent <= 64:
            raise ValueError("max_concurrency_per_agent must be between 1 and 64")
        self._max_concurrency_per_agent = max_concurrency_per_agent
        self._agent_semaphores = {}
        self._global_semaphore = global_semaphore or GLOBAL_TASK_LIMITER
        self._resource_available = resource_available
        if pending_registry is None:
            from application.runtime.task_pending import TaskPendingRegistry
            pending_registry = TaskPendingRegistry()
        self._pending_registry = pending_registry
        self._run_tasks = {}
        self._resume_tasks = {}
        self._resume_states = {}
        self._cancelled_runs = set()
        self._cancelled_dags = {}
        self._cleanup_errors = []
        self._cleanup_timeout_seconds = 10
        self._state_persister = None
        self._observability = observability
        self._session_id = session_id

    def set_session_id(self, session_id: str) -> None:
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError("session_id must be a non-empty string")
        self._session_id = session_id

    def set_state_persister(self, persister) -> None:
        if persister is not None and not callable(persister):
            raise TypeError("state persister must be callable")
        self._state_persister = persister

    async def _persist_states(self, run_id, states) -> None:
        if not callable(self._state_persister):
            return
        async with asyncio.timeout(self._cleanup_timeout_seconds):
            result = self._state_persister(AgentTaskDAG(run_id, tuple(states.values())))
            if inspect.isawaitable(result):
                await result

    async def execute(
        self,
        dag: AgentTaskDAG,
        handler: Callable[[AgentTask], Awaitable[TaskExecutionOutcome]],
    ) -> TaskDAGExecution:
        run_id = dag.run_id
        current_run = asyncio.current_task()
        if run_id in self._cancelled_runs:
            raise ValueError("Run has been cancelled")
        if run_id in self._run_tasks or self._resume_tasks.get(run_id):
            raise ValueError("Run already has an active task scheduler")
        self._run_tasks[run_id] = current_run
        states = dag.task_map.copy()
        for task in dag.tasks:
            await self._emit("task_queued", task)
        semaphore = asyncio.Semaphore(self._max_concurrency)
        try:
            return await self._execute_loop(dag, states, handler, semaphore)
        except asyncio.CancelledError:
            self._cancelled_runs.add(run_id)
            self._cancel_states(states)
            cancelled_dag = AgentTaskDAG(run_id, tuple(states.values()))
            self._cancelled_dags[run_id] = cancelled_dag
            await self._cancel_pending_registry(run_id)
            for task in states.values():
                if task.status == AgentTaskStatus.CANCELLED:
                    await self._emit("task_cancelled", task, error_code="run_cancelled", side_effect_state=task.side_effect_state)
            await self._persist_cancelled(dag.run_id, states)
            raise
        finally:
            self._run_tasks.pop(run_id, None)

    async def _execute_loop(self, dag, states, handler, semaphore):
        while True:
            self._skip_blocked(states)
            await self._emit_dependency_wait(states)
            ready = await self._ready_batch(states)
            if not ready:
                await self._persist_states(dag.run_id, states)
                break
            active = self._mark_running(states, ready)
            await self._persist_states(dag.run_id, states)
            try:
                outcomes = await self._execute_batch(active, handler, semaphore)
            except asyncio.CancelledError:
                raise
            states.update(outcomes)
            await self._persist_states(dag.run_id, states)
        return TaskDAGExecution(AgentTaskDAG(dag.run_id, tuple(states.values())))

    async def _emit(self, event_type, task, **metadata):
        if self._observability:
            await self._observability.emit(event_type, task, self._session_id, **metadata)

    async def _emit_dependency_wait(self, states):
        for task in states.values():
            if task.status == AgentTaskStatus.PENDING and task.dependencies:
                if not all(states[item].status == AgentTaskStatus.SUCCEEDED for item in task.dependencies):
                    await self._emit("dependency_wait", task, dependency_count=len(task.dependencies))

    async def _ready_batch(self, states):
        tasks = sorted(
            (
                task for task in states.values()
                if task.status in {AgentTaskStatus.PENDING, AgentTaskStatus.READY}
                and all(states[item].status == AgentTaskStatus.SUCCEEDED for item in task.dependencies)
            ),
            key=lambda task: (-task.priority, task.created_at, task.task_id),
        )
        available = []
        agent_counts = {}
        for task in tasks:
            if len(available) >= self._max_concurrency:
                await self._emit("task_waiting", task, reason_code="run_task_concurrency")
                continue
            if agent_counts.get(task.agent_name, 0) >= self._max_concurrency_per_agent:
                await self._emit("task_waiting", task, reason_code="agent_task_concurrency")
                continue
            if await self._has_resources(task):
                available.append(task)
                agent_counts[task.agent_name] = agent_counts.get(task.agent_name, 0) + 1
            else:
                await self._emit("resource_wait", task, reason_code="resource_lock")
        return available

    async def _has_resources(self, task):
        if self._resource_available is None:
            return True
        result = self._resource_available(task)
        return await result if inspect.isawaitable(result) else bool(result)

    @staticmethod
    def _mark_running(states, tasks):
        active = []
        for task in tasks:
            current = task if task.status == AgentTaskStatus.READY else task.transition(AgentTaskStatus.READY)
            current = current.transition(AgentTaskStatus.RUNNING)
            states[task.task_id] = current
            active.append(current)
        return active

    async def _execute_batch(self, tasks, handler, semaphore):
        running = {}
        async with asyncio.TaskGroup() as group:
            for task in tasks:
                running[task.task_id] = group.create_task(
                    self._execute_task(task, handler, semaphore)
                )
        return {task_id: task.result() for task_id, task in running.items()}

    def _agent_semaphore(self, task):
        semaphore = self._agent_semaphores.get(task.agent_name)
        if semaphore is None:
            semaphore = asyncio.Semaphore(self._max_concurrency_per_agent)
            self._agent_semaphores[task.agent_name] = semaphore
        return semaphore

    async def _execute_task(self, task, handler, semaphore):
        async with semaphore, self._agent_semaphore(task):
            current = task
            await self._emit("task_started", current)
            if current.input.get("tool_name"):
                await self._emit("tool_call_started", current, tool_name=current.input.get("tool_name"))
            from application.runtime.task_observability import TASK_TRACE_CONTEXT
            token = TASK_TRACE_CONTEXT.set({
                "run_id": task.run_id,
                "task_id": task.task_id,
                "session_id": self._session_id,
                "agent_name": task.agent_name,
            })
            try:
                return await self._execute_attempts(current, handler)
            finally:
                TASK_TRACE_CONTEXT.reset(token)

    async def _execute_attempts(self, current, handler):
            while True:
                try:
                    outcome = await self._invoke_handler(current, handler)
                    current = await self._apply_outcome(current, outcome)
                except asyncio.CancelledError:
                    raise
                except TimeoutError:
                    current = current.transition(
                        AgentTaskStatus.FAILED, error="task_timeout",
                        side_effect_state=self._uncertain_side_effect(current),
                    )
                    await self._emit("task_failed", current, error_code=current.error)
                except Exception as error:
                    current = current.transition(
                        AgentTaskStatus.FAILED, error=self._failure_code(error),
                        side_effect_state=self._uncertain_side_effect(current),
                    )
                    await self._emit("task_failed", current, error_code=current.error)
                if current.status != AgentTaskStatus.FAILED or not self._can_retry(current):
                    return current
                await self._emit("task_retry", current, error_code=current.error, attempt=current.retry_count)
                await self._retry_delay(current)
                current = current.transition(AgentTaskStatus.READY).transition(AgentTaskStatus.RUNNING)

    async def _invoke_handler(self, task, handler):
        async with asyncio.timeout(task.timeout_seconds):
            if self._global_semaphore is None:
                return await self._invoke_handler_result(handler, task)
            hold = getattr(self._global_semaphore, "hold", None)
            if callable(hold):
                async with hold(
                    lambda: self._emit(
                        "task_waiting", task, reason_code="global_task_concurrency"
                    ),
                    lambda wait_ms: self._emit(
                        "task_wait_completed",
                        task,
                        reason_code="global_task_concurrency",
                        wait_ms=round(wait_ms, 2),
                    ),
                ):
                    return await self._invoke_handler_result(handler, task)
            async with self._global_semaphore:
                return await self._invoke_handler_result(handler, task)

    @staticmethod
    async def _invoke_handler_result(handler, task):
        result = handler(task)
        return await result if inspect.isawaitable(result) else result

    async def _apply_outcome(self, task, outcome):
        if not isinstance(outcome, TaskExecutionOutcome):
            raise TypeError("task handler must return TaskExecutionOutcome")
        side_effect = outcome.side_effect_state or self._outcome_side_effect(task, outcome.status)
        if task.run_id in self._cancelled_runs:
            updated = task.transition(
                AgentTaskStatus.CANCELLED,
                side_effect_state=side_effect,
            )
            await self._emit("task_cancelled", updated, side_effect_state=updated.side_effect_state)
            return updated
        if outcome.status == AgentTaskStatus.READY:
            if task.retry_count + 1 >= task.retry_policy.max_attempts:
                raise ValueError("task retry limit has been reached")
            updated = task.transition(
                AgentTaskStatus.READY,
                side_effect_state=side_effect,
            )
            updated = replace(updated, retry_count=task.retry_count + 1)
            await self._emit("task_retry_scheduled", updated, error_code=outcome.error)
            return updated
        updated = task.transition(
            outcome.status, error=outcome.error, result_ref=outcome.result_ref,
            side_effect_state=side_effect,
        )
        if outcome.status in {AgentTaskStatus.WAITING_HUMAN, AgentTaskStatus.WAITING_CLIENT}:
            await self._register_pending(task, outcome)
            updated = replace(updated, pending_id=outcome.pending_id, execution_subject=outcome.execution_subject)
            await self._emit("task_pending", updated, tool_name=task.input.get("tool_name"), effect=task.input.get("effect"))
            await self._emit("task_waiting", updated, tool_name=task.input.get("tool_name"), effect=task.input.get("effect"))
        elif outcome.status == AgentTaskStatus.SUCCEEDED:
            await self._emit("task_completed", updated, model_id=task.model_id, tool_name=task.input.get("tool_name"), side_effect_state=updated.side_effect_state)
            if task.input.get("tool_name"):
                await self._emit("tool_call_completed", updated, tool_name=task.input.get("tool_name"))
        elif outcome.status == AgentTaskStatus.FAILED:
            await self._emit("task_failed", updated, error_code=updated.error, side_effect_state=updated.side_effect_state)
            if task.input.get("tool_name"):
                await self._emit("tool_call_failed", updated, tool_name=task.input.get("tool_name"), error_code=updated.error)
        elif outcome.status == AgentTaskStatus.CANCELLED:
            await self._emit("task_cancelled", updated, side_effect_state=updated.side_effect_state)
        return updated

    async def _register_pending(self, task, outcome):
        await self._pending_registry.register(
            task.run_id, task.task_id, outcome.agent_name, outcome.pending_id,
            outcome.execution_subject, outcome.pending_kind, outcome.pending_payload,
            outcome.expires_at,
        )

    def retry_validation_failures(self, dag, task_ids, failures):
        states = dict(dag.task_map)
        for task_id in task_ids:
            task = states[task_id]
            reason = failures.get(task_id, "output_validation_failed")
            if task.status == AgentTaskStatus.SUCCEEDED:
                task = task.invalidate_success(reason)
            if task.status == AgentTaskStatus.FAILED and task.retry_count < task.retry_policy.max_attempts:
                task = task.transition(AgentTaskStatus.READY)
            states[task_id] = task
        return AgentTaskDAG(dag.run_id, tuple(states.values()))

    async def resume_pending(self, dag, pending_id, subject, decision, decision_id, handler, result=None):
        if dag.run_id in self._cancelled_runs:
            raise ValueError("Run has been cancelled")
        if dag.run_id in self._run_tasks:
            raise ValueError("Run task scheduler is still active")
        current = asyncio.current_task()
        self._resume_tasks.setdefault(dag.run_id, set()).add(current)
        try:
            pending, replay = await self._pending_for_resume(dag, pending_id, subject, decision, decision_id, result)
            if replay and pending.task_outcome is None:
                return TaskDAGExecution(dag)
            task = dag.task_map[pending.task_id]
            updated = (
                self._restore_task_outcome(task, pending.task_outcome)
                if replay
                else await self._resume_task(task, pending, decision, decision_id, handler, result)
            )
            states = dict(dag.task_map)
            states[task.task_id] = updated
            return TaskDAGExecution(AgentTaskDAG(dag.run_id, tuple(states.values())))
        finally:
            active = self._resume_tasks.get(dag.run_id)
            if active is not None:
                active.discard(current)
                if not active:
                    self._resume_tasks.pop(dag.run_id, None)
                    if not current.cancelling():
                        self._resume_states.pop(dag.run_id, None)

    async def _pending_for_resume(self, dag, pending_id, subject, decision, decision_id, result):
        pending = await self._pending_registry.get(pending_id)
        if pending.run_id != dag.run_id:
            raise ValueError("pending decision belongs to another Run")
        task = dag.task_map.get(pending.task_id)
        if task is None:
            raise ValueError("pending task is not part of the Run DAG")
        if task.agent_name != pending.agent_name:
            raise ValueError("pending Agent does not match the Run DAG task")
        claimed, replay = await self._pending_registry.claim_decision(
            dag.run_id, pending.task_id, pending.agent_name, pending_id,
            subject, decision, decision_id, result,
        )
        return claimed, replay

    async def _resume_task(self, task, pending, decision, decision_id, handler, result):
        try:
            expected_status = (
                AgentTaskStatus.WAITING_CLIENT
                if pending.kind == "client_execution_required"
                else AgentTaskStatus.WAITING_HUMAN
            )
            if task.pending_id != pending.pending_id or task.status != expected_status:
                raise ValueError("pending decision does not match waiting Task")
            if decision in {"reject", "cancel"}:
                updated = task.transition(AgentTaskStatus.CANCELLED if decision == "cancel" else AgentTaskStatus.FAILED, error=None if decision == "cancel" else "pending_rejected")
                await self._emit("task_cancelled" if decision == "cancel" else "task_failed", updated, error_code=updated.error)
            else:
                updated = await self._execute_resumed_task(task, pending, decision, decision_id, handler, result)
            await self._pending_registry.complete(
                pending.pending_id,
                decision_id,
                result,
                task_outcome=self._task_outcome_snapshot(updated),
            )
            return updated
        except BaseException:
            await self._release_claim_if_owned(pending.pending_id, decision_id)
            raise

    async def _release_claim_if_owned(self, pending_id, decision_id):
        try:
            current = await self._pending_registry.get(pending_id)
            if current.status == "claimed" and current.decision_id == decision_id:
                await self._pending_registry.release(pending_id, decision_id)
        except Exception:
            return

    async def _execute_resumed_task(self, task, pending, decision, decision_id, handler, result):
        running = task.transition(AgentTaskStatus.RUNNING)
        self._resume_states.setdefault(task.run_id, {})[task.task_id] = running
        try:
            outcome = await self._invoke_resume_handler(running, pending, decision, handler, result)
            updated = await self._apply_outcome(running, outcome)
            self._resume_states.setdefault(task.run_id, {})[task.task_id] = updated
            return updated
        except asyncio.CancelledError:
            cancelled = running.transition(
                AgentTaskStatus.CANCELLED,
                side_effect_state=self._uncertain_side_effect(running),
            )
            self._resume_states.setdefault(task.run_id, {})[task.task_id] = cancelled
            await self._release_claim_if_owned(pending.pending_id, decision_id)
            raise
        except Exception as error:
            if task.input.get("effect") == "non_idempotent_write":
                payload = {
                    "tool": pending.payload.get("tool") or task.input.get("tool_name"),
                    "effect": "non_idempotent_write",
                    "operation": pending.payload.get("operation"),
                    "arguments_fingerprint": pending.payload.get("arguments_fingerprint"),
                    "tool_schema_version": pending.payload.get("tool_schema_version"),
                    "tool_identity_fingerprint": pending.payload.get("tool_identity_fingerprint"),
                    "request_correlation_id": pending.payload.get("request_correlation_id") or str(uuid.uuid4()),
                    "previous_pending_id": pending.pending_id,
                    "error_code": self._failure_code(error),
                }
                outcome = TaskExecutionOutcome(
                    AgentTaskStatus.WAITING_HUMAN,
                    pending_id=str(uuid.uuid4()),
                    agent_name=task.agent_name,
                    execution_subject=pending.execution_subject,
                    pending_kind="write_outcome_confirmation",
                    pending_payload=payload,
                    expires_at=time.time() + 600,
                    side_effect_state="uncertain",
                )
                updated = await self._apply_outcome(running, outcome)
                self._resume_states.setdefault(task.run_id, {})[task.task_id] = updated
                return updated
            await self._pending_registry.release(pending.pending_id, decision_id)
            self._resume_states.setdefault(task.run_id, {})[task.task_id] = task
            raise

    @staticmethod
    def _task_outcome_snapshot(task):
        return {
            "status": task.status.value,
            "result_ref": task.result_ref,
            "error": task.error,
            "retry_count": task.retry_count,
            "pending_id": task.pending_id,
            "execution_subject": task.execution_subject,
            "side_effect_state": task.side_effect_state,
            "started_at": task.started_at.isoformat() if task.started_at else None,
            "finished_at": task.finished_at.isoformat() if task.finished_at else None,
        }

    @staticmethod
    def _restore_task_outcome(task, outcome):
        started_at = datetime.fromisoformat(outcome["started_at"]) if outcome.get("started_at") else None
        finished_at = datetime.fromisoformat(outcome["finished_at"]) if outcome.get("finished_at") else None
        return replace(
            task,
            status=AgentTaskStatus(outcome["status"]),
            result_ref=outcome.get("result_ref"),
            error=outcome.get("error"),
            retry_count=int(outcome.get("retry_count", task.retry_count)),
            pending_id=outcome.get("pending_id"),
            execution_subject=outcome.get("execution_subject"),
            side_effect_state=outcome.get("side_effect_state"),
            started_at=started_at,
            finished_at=finished_at,
        )

    async def _invoke_resume_handler(self, task, pending, decision, handler, result):
        async with asyncio.timeout(task.timeout_seconds):
            async with self._agent_semaphore(task):
                if self._global_semaphore is None:
                    return await handler(task, pending, decision, result)
                hold = getattr(self._global_semaphore, "hold", None)
                if callable(hold):
                    async with hold(
                        lambda: self._emit(
                            "task_waiting", task, reason_code="global_task_concurrency"
                        ),
                        lambda wait_ms: self._emit(
                            "task_wait_completed",
                            task,
                            reason_code="global_task_concurrency",
                            wait_ms=round(wait_ms, 2),
                        ),
                    ):
                        return await handler(task, pending, decision, result)
                async with self._global_semaphore:
                    return await handler(task, pending, decision, result)

    @staticmethod
    def _can_retry(task):
        return TaskFailurePolicy.assess(task).retryable

    @staticmethod
    async def _retry_delay(task):
        base = task.retry_policy.backoff_seconds
        delay = min(base * (2 ** max(task.retry_count - 1, 0)), task.retry_policy.max_backoff_seconds)
        if delay:
            await asyncio.sleep(delay)

    @staticmethod
    def _skip_blocked(states):
        for task in tuple(states.values()):
            if task.status not in {AgentTaskStatus.PENDING, AgentTaskStatus.READY}:
                continue
            failed = any(
                states[item].status in {AgentTaskStatus.FAILED, AgentTaskStatus.CANCELLED, AgentTaskStatus.SKIPPED}
                for item in task.dependencies
            )
            if failed:
                states[task.task_id] = task.transition(AgentTaskStatus.SKIPPED)

    @staticmethod
    def _has_waiting(states):
        return any(
            task.status in {AgentTaskStatus.WAITING_HUMAN, AgentTaskStatus.WAITING_CLIENT}
            for task in states.values()
        )

    @staticmethod
    def _cancel_states(states):
        terminal = {AgentTaskStatus.SUCCEEDED, AgentTaskStatus.FAILED, AgentTaskStatus.CANCELLED, AgentTaskStatus.SKIPPED}
        for task in tuple(states.values()):
            if task.status not in terminal:
                states[task.task_id] = task.transition(
                    AgentTaskStatus.CANCELLED,
                    side_effect_state=TaskDAGScheduler._uncertain_side_effect(task),
                )

    async def _persist_cancelled(self, run_id, states):
        if not callable(self._state_persister):
            return
        try:
            async with asyncio.timeout(self._cleanup_timeout_seconds):
                result = self._state_persister(AgentTaskDAG(run_id, tuple(states.values())))
                if inspect.isawaitable(result):
                    await result
        except asyncio.CancelledError:
            raise
        except Exception as error:
            self._cleanup_errors.append({
                "run_id": run_id,
                "operation": "persist_cancelled_state",
                "error": f"{type(error).__name__}: {error}",
            })

    async def _cancel_pending_registry(self, run_id):
        try:
            async with asyncio.timeout(self._cleanup_timeout_seconds):
                await self._pending_registry.cancel_run(run_id)
        except asyncio.CancelledError:
            raise
        except Exception as error:
            self._cleanup_errors.append({
                "run_id": run_id,
                "operation": "cancel_pending_registry",
                "error": f"{type(error).__name__}: {error}",
            })

    @property
    def cleanup_errors(self):
        return tuple(self._cleanup_errors)

    async def cancel_run(self, run_id, dag=None):
        self._cancelled_runs.add(run_id)
        current = asyncio.current_task()
        task = self._run_tasks.get(run_id)
        if task and task is not current:
            task.cancel()
            try:
                async with asyncio.timeout(self._cleanup_timeout_seconds):
                    await task
            except asyncio.CancelledError:
                if current is not None and current.cancelling():
                    raise
            except Exception as error:
                self._cleanup_errors.append({
                    "run_id": run_id,
                    "operation": "wait_for_run_task",
                    "error": f"{type(error).__name__}: {error}",
                })
                if isinstance(error, TimeoutError):
                    raise RuntimeError("Run child task did not stop before the cleanup timeout") from error
        resume_tasks = tuple(self._resume_tasks.get(run_id, ()))
        for resume_task in resume_tasks:
            if resume_task is not current:
                resume_task.cancel()
        if resume_tasks:
            try:
                async with asyncio.timeout(self._cleanup_timeout_seconds):
                    await asyncio.gather(
                        *(resume_task for resume_task in resume_tasks if resume_task is not current),
                        return_exceptions=True,
                    )
            except TimeoutError as error:
                self._cleanup_errors.append({
                    "run_id": run_id,
                    "operation": "wait_for_resume_tasks",
                    "error": f"{type(error).__name__}: {error}",
                })
                raise RuntimeError("Pending resume task did not stop before the cleanup timeout") from error
        cancelled = self._cancelled_dags.get(run_id)
        if cancelled is not None:
            await self._cancel_pending_registry(run_id)
            self._resume_states.pop(run_id, None)
            return TaskDAGExecution(cancelled)
        if dag is not None:
            return await self.cancel_dag(dag)
        await self._cancel_pending_registry(run_id)
        self._resume_states.pop(run_id, None)
        return None

    async def cancel_dag(self, dag):
        self._cancelled_runs.add(dag.run_id)
        states = dict(dag.task_map)
        states.update(self._resume_states.get(dag.run_id, {}))
        self._cancel_states(states)
        await self._cancel_pending_registry(dag.run_id)
        await self._persist_cancelled(dag.run_id, states)
        self._resume_states.pop(dag.run_id, None)
        cancelled = AgentTaskDAG(dag.run_id, tuple(states.values()))
        self._cancelled_dags[dag.run_id] = cancelled
        return TaskDAGExecution(cancelled)

    def set_state_persister(self, persister):
        self._state_persister = persister

    @staticmethod
    def _uncertain_side_effect(task):
        if task.side_effect_state in {"committed", "uncertain"}:
            return task.side_effect_state
        if task.input.get("effect") not in {"idempotent_write", "non_idempotent_write"}:
            return task.side_effect_state
        return "uncertain" if task.status == AgentTaskStatus.RUNNING else "not_started"

    @staticmethod
    def _outcome_side_effect(task, status):
        if task.input.get("effect") in {"idempotent_write", "non_idempotent_write"}:
            if status == AgentTaskStatus.SUCCEEDED:
                return "committed"
            if status in {AgentTaskStatus.WAITING_HUMAN, AgentTaskStatus.WAITING_CLIENT}:
                return task.side_effect_state or "not_started"
            if status == AgentTaskStatus.FAILED:
                return "uncertain"
        return task.side_effect_state

    @staticmethod
    def _failure_code(error):
        if "ClientOffline" in type(error).__name__:
            return "client_offline"
        if isinstance(error, (ConnectionError, OSError)) or "MCP" in type(error).__name__:
            return f"provider_disconnected:{type(error).__name__}"
        return f"task_execution_error:{type(error).__name__}"
