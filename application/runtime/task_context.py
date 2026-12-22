from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from domain.runtime.task_dag import AgentTask


SHARED_CONTEXT_KEYS = frozenset({
    "run_id",
    "session_id",
    "owner_id",
    "client_id",
    "client_role",
    "authorized_capabilities",
    "client_capabilities",
    "original_query",
    "current_input",
    "initial_input",
    "conversation_history",
    "session_summary",
    "relevant_memories",
    "context_snapshot",
    "context_policy",
    "available_mcp_tools",
    "available_figma_tools",
    "available_skills",
    "capabilities",
    "planning_hints",
    "completed_task_results",
    "planning_policy",
    "runtime_environment_version",
})
TASK_CONTEXT_KEYS = frozenset({
    "current_round_input",
    "planning_feedback",
    "previous_plan",
    "replan_reason",
    "session_files",
    "skill_catalog",
    "tool_results",
    "skill_results",
})
FORBIDDEN_TASK_CONTEXT_KEYS = frozenset({
    "operation_approvals",
    "_active_operation_approval",
    "_approved_tool_execution",
    "pending_human_tool",
    "pending_client_execution",
    "permission_grants",
    "tool_permissions",
    "authorization_context",
    "approval_token",
    "approval_agent",
    "tool_arguments",
    "task_pending_registry",
    "last_tool_result",
    "last_client_execution",
    "task_results",
    "completed_tasks",
    "current_task",
    "task_id",
    "task_input",
})


@dataclass(slots=True)
class TaskExecutionContext:
    task_id: str
    run_id: str
    agent_name: str
    shared_context: Mapping[str, Any]
    task_context: dict[str, Any]
    private_context: dict[str, Any]

    def agent_context(self) -> dict[str, Any]:
        context = _clone(self.task_context)
        context.update(self.shared_context)
        context["shared_run_context"] = self.shared_context
        return context


class TaskContextFactory:
    def __init__(self, run_id: str, runtime_context: Mapping[str, Any], private_contexts: Mapping[str, Any] | None = None):
        if not isinstance(run_id, str) or not run_id.strip():
            raise ValueError("run_id is required")
        if not isinstance(runtime_context, Mapping):
            raise TypeError("runtime_context must be a mapping")
        self._run_id = run_id
        self._shared_context = self._build_shared_context(runtime_context)
        self._task_seed = self._build_task_seed(runtime_context)
        self._private_contexts = _clone(private_contexts or {})

    def create(self, task: AgentTask) -> TaskExecutionContext:
        if task.run_id != self._run_id:
            raise ValueError("task belongs to another Run")
        task_context = _clone(self._task_seed)
        task_context.update({
            "task_id": task.task_id,
            "current_task": _clone(task.input),
            "task_input": _clone(task.input),
        })
        private_context = _clone(self._private_contexts.get(task.agent_name) or {})
        return TaskExecutionContext(
            task_id=task.task_id,
            run_id=self._run_id,
            agent_name=task.agent_name,
            shared_context=self._shared_context,
            task_context=task_context,
            private_context=private_context,
        )

    def commit_private_context(self, agent_name: str, private_context: Mapping[str, Any]) -> None:
        if not isinstance(agent_name, str) or not agent_name.strip() or not isinstance(private_context, Mapping):
            raise ValueError("private context commit is invalid")
        self._private_contexts[agent_name] = _clone(private_context)

    @staticmethod
    def _build_shared_context(runtime_context):
        shared = {
            key: runtime_context[key]
            for key in SHARED_CONTEXT_KEYS
            if key in runtime_context
        }
        return _freeze(shared)

    @staticmethod
    def _build_task_seed(runtime_context):
        return _clone({
            key: runtime_context[key]
            for key in TASK_CONTEXT_KEYS
            if key in runtime_context and key not in FORBIDDEN_TASK_CONTEXT_KEYS
        })


def _freeze(value):
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_freeze(item) for item in value)
    if isinstance(value, tuple):
        return tuple(_freeze(item) for item in value)
    if isinstance(value, set):
        return frozenset(_freeze(item) for item in value)
    return value


def _clone(value):
    if isinstance(value, Mapping):
        return {key: _clone(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_clone(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_clone(item) for item in value)
    if isinstance(value, set):
        return {_clone(item) for item in value}
    return value
