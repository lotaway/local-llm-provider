from dataclasses import dataclass, field
from datetime import datetime
from types import MappingProxyType
from typing import Any, Mapping

from domain.runtime.task_dag import AgentTaskStatus


@dataclass(frozen=True, slots=True)
class TaskResult:
    task_id: str
    run_id: str
    agent_name: str
    status: AgentTaskStatus
    result_ref: str | None
    error_code: str | None
    retry_count: int
    started_at: datetime
    finished_at: datetime | None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))
        self._validate_identity()
        self._validate_result()
        self._validate_timestamps()

    def _validate_identity(self):
        values = (self.task_id, self.run_id, self.agent_name)
        if any(not isinstance(value, str) or not value.strip() for value in values):
            raise ValueError("task result identity fields are required")
        if isinstance(self.retry_count, bool) or not isinstance(self.retry_count, int) or self.retry_count < 0:
            raise ValueError("task result retry_count is invalid")

    def _validate_result(self):
        if self.status == AgentTaskStatus.SUCCEEDED and not self._valid_text(self.result_ref):
            raise ValueError("successful task result requires result_ref")
        if self.status == AgentTaskStatus.FAILED and not self._valid_text(self.error_code):
            raise ValueError("failed task result requires error_code")
        if self.status not in {
            AgentTaskStatus.SUCCEEDED,
            AgentTaskStatus.FAILED,
            AgentTaskStatus.WAITING_HUMAN,
            AgentTaskStatus.WAITING_CLIENT,
            AgentTaskStatus.CANCELLED,
            AgentTaskStatus.SKIPPED,
        }:
            raise ValueError("task result status is invalid")

    def _validate_timestamps(self):
        if not isinstance(self.started_at, datetime) or self.started_at.tzinfo is None:
            raise ValueError("task result started_at must be timezone-aware")
        if self.finished_at is not None and (
            not isinstance(self.finished_at, datetime) or self.finished_at.tzinfo is None
        ):
            raise ValueError("task result timestamps must be timezone-aware")
        terminal = {
            AgentTaskStatus.SUCCEEDED, AgentTaskStatus.FAILED,
            AgentTaskStatus.CANCELLED, AgentTaskStatus.SKIPPED,
        }
        if self.status in terminal and self.finished_at is None:
            raise ValueError("terminal task result requires finished_at")
        if self.finished_at and self.finished_at < self.started_at:
            raise ValueError("task result finished_at precedes started_at")

    @staticmethod
    def _valid_text(value):
        return isinstance(value, str) and bool(value.strip())
