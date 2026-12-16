import asyncio
import inspect
from dataclasses import dataclass
from typing import Awaitable, Callable

from domain.runtime.task_dag import AgentTask, AgentTaskDAG, AgentTaskStatus


@dataclass(frozen=True, slots=True)
class TaskExecutionOutcome:
    status: AgentTaskStatus
    result_ref: str | None = None
    error: str | None = None

    def __post_init__(self):
        if self.status not in {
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
        max_concurrency: int = 4,
        global_semaphore: asyncio.Semaphore | None = None,
        resource_available: Callable[[AgentTask], bool | Awaitable[bool]] | None = None,
    ):
        if isinstance(max_concurrency, bool) or not isinstance(max_concurrency, int) or max_concurrency < 1:
            raise ValueError("max_concurrency must be a positive integer")
        self._max_concurrency = max_concurrency
        self._global_semaphore = global_semaphore
        self._resource_available = resource_available

    async def execute(
        self,
        dag: AgentTaskDAG,
        handler: Callable[[AgentTask], Awaitable[TaskExecutionOutcome]],
    ) -> TaskDAGExecution:
        states = dag.task_map.copy()
        semaphore = asyncio.Semaphore(self._max_concurrency)
        while True:
            self._skip_blocked(states)
            if self._has_waiting(states):
                break
            ready = await self._ready_batch(states)
            if not ready:
                break
            active = self._mark_running(states, ready)
            try:
                outcomes = await self._execute_batch(active, handler, semaphore)
            except asyncio.CancelledError:
                self._cancel_active(states, active)
                raise
            states.update(outcomes)
        return TaskDAGExecution(AgentTaskDAG(dag.run_id, tuple(states.values())))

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
        for task in tasks:
            if await self._has_resources(task):
                available.append(task)
            if len(available) == self._max_concurrency:
                break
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

    async def _execute_task(self, task, handler, semaphore):
        async with semaphore:
            current = task
            while True:
                try:
                    outcome = await self._invoke_handler(current, handler)
                    current = self._apply_outcome(current, outcome)
                except asyncio.CancelledError:
                    raise
                except TimeoutError:
                    current = current.transition(AgentTaskStatus.FAILED, error="task_timeout")
                except Exception as error:
                    current = current.transition(
                        AgentTaskStatus.FAILED,
                        error=f"task_execution_error:{type(error).__name__}",
                    )
                if current.status != AgentTaskStatus.FAILED or not self._can_retry(current):
                    return current
                await self._retry_delay(current)
                current = current.transition(AgentTaskStatus.READY).transition(AgentTaskStatus.RUNNING)

    async def _invoke_handler(self, task, handler):
        async with asyncio.timeout(task.timeout_seconds):
            if self._global_semaphore is None:
                return await handler(task)
            async with self._global_semaphore:
                return await handler(task)

    @staticmethod
    def _apply_outcome(task, outcome):
        if not isinstance(outcome, TaskExecutionOutcome):
            raise TypeError("task handler must return TaskExecutionOutcome")
        return task.transition(outcome.status, error=outcome.error, result_ref=outcome.result_ref)

    @staticmethod
    def _can_retry(task):
        return task.retry_count < task.retry_policy.max_attempts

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
    def _cancel_active(states, active):
        for task in active:
            current = states[task.task_id]
            if current.status == AgentTaskStatus.RUNNING:
                states[task.task_id] = current.transition(AgentTaskStatus.CANCELLED)
