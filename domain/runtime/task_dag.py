import json
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from enum import Enum
from types import MappingProxyType
from typing import Any, Callable, Mapping


class AgentTaskStatus(str, Enum):
    PENDING = "pending"
    READY = "ready"
    RUNNING = "running"
    WAITING_HUMAN = "waiting_human"
    WAITING_CLIENT = "waiting_client"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"
    SKIPPED = "skipped"


@dataclass(frozen=True, slots=True)
class TaskRetryPolicy:
    max_attempts: int = 1
    backoff_seconds: float = 0.0
    max_backoff_seconds: float = 60.0

    def __post_init__(self):
        if isinstance(self.max_attempts, bool) or not isinstance(self.max_attempts, int) or not 1 <= self.max_attempts <= 10:
            raise ValueError("max_attempts must be between 1 and 10")
        if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in (self.backoff_seconds, self.max_backoff_seconds)):
            raise ValueError("retry backoff values must be numeric")
        if self.backoff_seconds < 0 or self.max_backoff_seconds < self.backoff_seconds or self.max_backoff_seconds > 300:
            raise ValueError("retry backoff range is invalid")


@dataclass(frozen=True, slots=True)
class AgentTask:
    task_id: str
    run_id: str
    agent_name: str
    input: Any
    dependencies: tuple[str, ...] = ()
    status: AgentTaskStatus = AgentTaskStatus.PENDING
    result_ref: str | None = None
    error: str | None = None
    retry_count: int = 0
    priority: int = 0
    timeout_seconds: float = 300.0
    retry_policy: TaskRetryPolicy = field(default_factory=TaskRetryPolicy)
    resource_tags: tuple[str, ...] = ()
    input_schema: Mapping[str, Any] = field(default_factory=dict)
    output_schema: Mapping[str, Any] = field(default_factory=dict)
    model_id: str | None = None
    pending_id: str | None = None
    execution_subject: str | None = None
    pending_kind: str | None = None
    pending_payload: Mapping[str, Any] | None = None
    expires_at: float | None = None
    side_effect_state: str = "none"
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    started_at: datetime | None = None
    finished_at: datetime | None = None
    required: bool = True

    def __post_init__(self):
        self._freeze_collections()
        self._validate_identity()
        self._validate_execution_policy()
        self._validate_timestamps()

    def _freeze_collections(self):
        object.__setattr__(self, "dependencies", tuple(self.dependencies))
        object.__setattr__(self, "resource_tags", tuple(self.resource_tags))
        object.__setattr__(self, "input_schema", MappingProxyType(dict(self.input_schema)))
        object.__setattr__(self, "output_schema", MappingProxyType(dict(self.output_schema)))
        if self.pending_payload is not None:
            object.__setattr__(self, "pending_payload", MappingProxyType(dict(self.pending_payload)))

    def _validate_identity(self):
        values = (self.task_id, self.run_id, self.agent_name)
        if any(not isinstance(value, str) or not value.strip() for value in values):
            raise ValueError("task_id, run_id and agent_name are required")
        if any(not isinstance(value, str) or not value.strip() for value in self.dependencies):
            raise ValueError("task dependencies must be non-empty IDs")
        if len(self.dependencies) > 64:
            raise ValueError("task dependency count exceeds the limit")
        if len(json.dumps(self.input, ensure_ascii=False, default=str).encode("utf-8")) > 131072:
            raise ValueError("task input exceeds the size limit")
        if len(set(self.dependencies)) != len(self.dependencies) or self.task_id in self.dependencies:
            raise ValueError("task dependencies must be unique and cannot include itself")
        if any(not isinstance(tag, str) or not tag.strip() for tag in self.resource_tags):
            raise ValueError("resource tags must be non-empty strings")

    def _validate_execution_policy(self):
        if isinstance(self.retry_count, bool) or not isinstance(self.retry_count, int) or self.retry_count < 0:
            raise ValueError("retry_count must be a non-negative integer")
        if isinstance(self.priority, bool) or not isinstance(self.priority, int):
            raise ValueError("priority must be an integer")
        if isinstance(self.timeout_seconds, bool) or not isinstance(self.timeout_seconds, (int, float)) or not 0 < self.timeout_seconds <= 3600:
            raise ValueError("timeout_seconds must be between 0 and 3600 seconds")
        if not isinstance(self.status, AgentTaskStatus):
            raise ValueError("task status is invalid")
        if not isinstance(self.required, bool):
            raise ValueError("task required flag must be boolean")
        if not isinstance(self.retry_policy, TaskRetryPolicy):
            raise ValueError("retry_policy is invalid")
        if self.side_effect_state not in {"none", "not_started", "committed", "uncertain"}:
            raise ValueError("side_effect_state is invalid")
        if self.model_id is not None and (not isinstance(self.model_id, str) or not self.model_id.strip()):
            raise ValueError("model_id must be non-empty when provided")
        if self.expires_at is not None and (
            isinstance(self.expires_at, bool)
            or not isinstance(self.expires_at, (int, float))
            or not math.isfinite(self.expires_at)
            or self.expires_at <= 0
        ):
            raise ValueError("pending expiry must be a positive finite timestamp")
        if self.pending_id is None and any(value is not None for value in (self.pending_kind, self.pending_payload, self.expires_at)):
            raise ValueError("pending metadata requires pending_id")
        if self.pending_payload is not None and not isinstance(self.pending_payload, Mapping):
            raise ValueError("pending payload must be a mapping")
        if not self.input_schema:
            raise ValueError("input_schema is required")

    def _validate_timestamps(self):
        timestamps = (self.created_at, self.started_at, self.finished_at)
        if any(value is not None and (not isinstance(value, datetime) or value.tzinfo is None) for value in timestamps):
            raise ValueError("task timestamps must be timezone-aware")
        if self.started_at and self.started_at < self.created_at:
            raise ValueError("started_at cannot precede created_at")
        if self.finished_at and self.started_at and self.finished_at < self.started_at:
            raise ValueError("finished_at must follow started_at")
        if self.finished_at and self.started_at is None and self.status not in {AgentTaskStatus.SKIPPED, AgentTaskStatus.CANCELLED}:
            raise ValueError("finished_at requires started_at for executed tasks")

    def transition(self, status: AgentTaskStatus, error: str | None = None, result_ref: str | None = None, side_effect_state: str | None = None):
        self._validate_transition(status, error, result_ref)
        now = datetime.now(timezone.utc)
        retry_count = self.retry_count + 1 if status == AgentTaskStatus.FAILED else self.retry_count
        return replace(
            self,
            status=status,
            error=error if status == AgentTaskStatus.FAILED else None,
            result_ref=result_ref if status == AgentTaskStatus.SUCCEEDED else self.result_ref,
            side_effect_state=side_effect_state or self.side_effect_state,
            pending_id=self.pending_id if status in {AgentTaskStatus.WAITING_HUMAN, AgentTaskStatus.WAITING_CLIENT} else None,
            execution_subject=self.execution_subject if status in {AgentTaskStatus.WAITING_HUMAN, AgentTaskStatus.WAITING_CLIENT} else None,
            pending_kind=self.pending_kind if status in {AgentTaskStatus.WAITING_HUMAN, AgentTaskStatus.WAITING_CLIENT} else None,
            pending_payload=self.pending_payload if status in {AgentTaskStatus.WAITING_HUMAN, AgentTaskStatus.WAITING_CLIENT} else None,
            expires_at=self.expires_at if status in {AgentTaskStatus.WAITING_HUMAN, AgentTaskStatus.WAITING_CLIENT} else None,
            retry_count=retry_count,
            started_at=self.started_at or (now if status == AgentTaskStatus.RUNNING else None),
            finished_at=now if status in {AgentTaskStatus.SUCCEEDED, AgentTaskStatus.FAILED, AgentTaskStatus.CANCELLED, AgentTaskStatus.SKIPPED} else None,
        )

    def invalidate_success(self, error: str):
        if self.status != AgentTaskStatus.SUCCEEDED or not isinstance(error, str) or not error.strip():
            raise ValueError("only successful tasks can be invalidated with an error")
        if self.retry_count + 1 >= self.retry_policy.max_attempts:
            raise ValueError("task retry limit has been reached")
        return replace(
            self,
            status=AgentTaskStatus.FAILED,
            error=error,
            result_ref=None,
            retry_count=self.retry_count + 1,
            finished_at=datetime.now(timezone.utc),
        )

    def _validate_transition(self, status, error, result_ref):
        if not isinstance(status, AgentTaskStatus):
            raise ValueError("task status is invalid")
        if status not in _ALLOWED_TRANSITIONS[self.status]:
            raise ValueError(f"invalid task status transition: {self.status.value} -> {status.value}")
        if status == AgentTaskStatus.FAILED and (not isinstance(error, str) or not error.strip()):
            raise ValueError("failed tasks require an error")
        if status == AgentTaskStatus.SUCCEEDED and (not isinstance(result_ref, str) or not result_ref.strip()):
            raise ValueError("successful tasks require a result_ref")
        if self.status == AgentTaskStatus.FAILED and self.retry_count >= self.retry_policy.max_attempts:
            raise ValueError("task retry limit has been reached")


_ALLOWED_TRANSITIONS = {
    AgentTaskStatus.PENDING: {AgentTaskStatus.READY, AgentTaskStatus.CANCELLED, AgentTaskStatus.SKIPPED},
    AgentTaskStatus.READY: {AgentTaskStatus.RUNNING, AgentTaskStatus.CANCELLED, AgentTaskStatus.SKIPPED},
    AgentTaskStatus.RUNNING: {
        AgentTaskStatus.WAITING_HUMAN, AgentTaskStatus.WAITING_CLIENT,
        AgentTaskStatus.SUCCEEDED, AgentTaskStatus.FAILED, AgentTaskStatus.CANCELLED,
    },
    AgentTaskStatus.WAITING_HUMAN: {AgentTaskStatus.RUNNING, AgentTaskStatus.FAILED, AgentTaskStatus.CANCELLED},
    AgentTaskStatus.WAITING_CLIENT: {AgentTaskStatus.RUNNING, AgentTaskStatus.FAILED, AgentTaskStatus.CANCELLED},
    AgentTaskStatus.FAILED: {AgentTaskStatus.READY},
    AgentTaskStatus.SUCCEEDED: set(),
    AgentTaskStatus.CANCELLED: set(),
    AgentTaskStatus.SKIPPED: set(),
}


@dataclass(frozen=True, slots=True)
class AgentTaskDAG:
    run_id: str
    tasks: tuple[AgentTask, ...]

    def __post_init__(self):
        object.__setattr__(self, "tasks", tuple(self.tasks))
        if not isinstance(self.run_id, str) or not self.run_id.strip():
            raise ValueError("run_id is required")
        if not self.tasks or any(not isinstance(task, AgentTask) for task in self.tasks):
            raise ValueError("DAG must contain AgentTask values")
        if len(self.tasks) > 128:
            raise ValueError("DAG task count exceeds the limit")
        self._validate_task_ids()
        self._validate_dependencies()
        self._validate_acyclic()

    @property
    def task_map(self) -> Mapping[str, AgentTask]:
        return MappingProxyType({task.task_id: task for task in self.tasks})

    def validate(self, registered_agents: set[str], input_validator: Callable[[str, Any, Mapping[str, Any]], bool]):
        for task in self.tasks:
            self._validate_task(task, registered_agents, input_validator)

    def ready_tasks(self) -> tuple[AgentTask, ...]:
        tasks = self.task_map
        return tuple(
            task for task in self.tasks
            if task.status in {AgentTaskStatus.PENDING, AgentTaskStatus.READY}
            and all(tasks[item].status == AgentTaskStatus.SUCCEEDED for item in task.dependencies)
        )

    def _validate_task_ids(self):
        ids = [task.task_id for task in self.tasks]
        if len(set(ids)) != len(ids):
            raise ValueError("task IDs must be unique")
        if any(task.run_id != self.run_id for task in self.tasks):
            raise ValueError("all tasks must belong to the DAG run")

    def _validate_dependencies(self):
        ids = set(self.task_map)
        if any(dependency not in ids for task in self.tasks for dependency in task.dependencies):
            raise ValueError("task dependency references an unknown task")

    def _validate_acyclic(self):
        tasks = self.task_map
        indegree = {task.task_id: len(task.dependencies) for task in self.tasks}
        dependents = {task.task_id: [] for task in self.tasks}
        for task in self.tasks:
            for dependency in task.dependencies:
                dependents[dependency].append(task.task_id)
        self._assert_acyclic(indegree, dependents)

    @staticmethod
    def _assert_acyclic(indegree, dependents):
        ready = [task_id for task_id, degree in indegree.items() if degree == 0]
        visited = 0
        while ready:
            task_id = ready.pop()
            visited += 1
            for dependent in dependents[task_id]:
                indegree[dependent] -= 1
                if indegree[dependent] == 0:
                    ready.append(dependent)
        if visited != len(indegree):
            raise ValueError("task dependencies contain a cycle")

    @staticmethod
    def _validate_task(task, registered_agents, input_validator):
        if task.agent_name not in registered_agents:
            raise ValueError(f"agent is not registered: {task.agent_name}")
        if not callable(input_validator) or not input_validator(task.agent_name, task.input, task.input_schema):
            raise ValueError(f"task input does not match schema: {task.task_id}")
