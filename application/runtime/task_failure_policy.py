from dataclasses import dataclass
from enum import Enum

from domain.runtime.task_dag import AgentTask


class TaskFailureCategory(str, Enum):
    RETRYABLE = "retryable"
    PERMISSION_DENIED = "permission_denied"
    USER_REJECTED = "user_rejected"
    CLIENT_OFFLINE = "client_offline"
    PROVIDER_FAULT = "provider_fault"
    SIDE_EFFECT_UNKNOWN = "side_effect_unknown"
    SIDE_EFFECT_COMMITTED = "side_effect_committed"
    PERMANENT = "permanent"
    INFRASTRUCTURE_FAILURE = "infrastructure_failure"


class TaskFailureDisposition(str, Enum):
    RETRY = "retry"
    SKIP = "skip"
    BLOCK = "block"
    PARTIAL_SUCCESS = "partial_success"
    REPLAN = "replan"


@dataclass(frozen=True, slots=True)
class TaskFailureAssessment:
    category: TaskFailureCategory
    disposition: TaskFailureDisposition
    required: bool
    retryable: bool


class TaskFailurePolicy:
    _PERMISSION_ERRORS = frozenset({
        "agent_unauthorized",
        "authorization_denied",
        "authorization_failed",
        "capability_denied",
        "client_capability_denied",
        "input_schema_mismatch",
        "invalid_pending",
    })
    _USER_REJECTION_ERRORS = frozenset({"pending_rejected", "user_rejected"})
    _CLIENT_ERRORS = frozenset({"client_offline"})
    _PROVIDER_ERRORS = frozenset({
        "provider_disconnected",
        "provider_connection_lost",
        "provider_timeout",
        "rate_limited",
        "service_unavailable",
        "task_timeout",
        "agent_execution_failed",
    })
    _PERMANENT_ERRORS = frozenset({
        "agent_not_registered",
        "agent_unavailable",
        "agent_not_delegable",
        "agent_creation_failed",
        "dependency_result_missing",
        "dependency_result_invalid",
        "dependency_result_too_large",
    })
    _OUTPUT_VALIDATION_ERRORS = frozenset({
        "task output does not match schema",
        "task output does not match its declared output schema",
        "task output is missing required fields",
        "task output contains unsupported fields",
        "task output is outside its declared enum",
        "task output does not match its declared output schema",
        "task output is missing required fields",
        "task output contains unsupported fields",
        "task output is outside its declared enum",
        "task output does not match its declared output schema",
        "task output is missing required fields",
        "task output contains unsupported fields",
        "task output is outside its declared enum",
        "output_quality_below_threshold",
        "output_quality_score_invalid",
    })
    _INFRASTRUCTURE_ERRORS = frozenset({
        "dependency_result_store_unavailable",
        "verification_budget_exhausted",
        "verification_execution_failed",
    })

    @classmethod
    def assess(cls, task: AgentTask, error: str | None = None) -> TaskFailureAssessment:
        if not isinstance(task, AgentTask):
            raise TypeError("task must be an AgentTask")
        error_code = str(error if error is not None else task.error or "").split(":", 1)[0].lower()
        effect = task.input.get("effect")
        idempotent = effect == "idempotent_write" and bool(task.input.get("idempotency_key"))
        required = task.input.get("required", True) is not False
        if error_code in cls._PERMISSION_ERRORS:
            category = TaskFailureCategory.PERMISSION_DENIED
        elif error_code in cls._USER_REJECTION_ERRORS:
            category = TaskFailureCategory.USER_REJECTED
        elif error_code in cls._CLIENT_ERRORS:
            category = TaskFailureCategory.CLIENT_OFFLINE
        elif error_code in cls._PROVIDER_ERRORS or error_code.startswith("provider_disconnected"):
            category = TaskFailureCategory.PROVIDER_FAULT
        elif error_code in cls._PERMANENT_ERRORS:
            category = TaskFailureCategory.PERMANENT
        elif error_code in cls._OUTPUT_VALIDATION_ERRORS:
            category = TaskFailureCategory.RETRYABLE
        elif error_code in cls._INFRASTRUCTURE_ERRORS:
            category = TaskFailureCategory.INFRASTRUCTURE_FAILURE
        elif error_code == "task_execution_error":
            category = TaskFailureCategory.RETRYABLE
        elif error_code == "client_execution_failed":
            category = TaskFailureCategory.PERMANENT
        else:
            category = TaskFailureCategory.PERMANENT
        write_effect = effect in {"idempotent_write", "non_idempotent_write"}
        attempts_remain = task.retry_count + 1 < task.retry_policy.max_attempts
        if task.side_effect_state == "uncertain" and not (
            idempotent
            and category in {TaskFailureCategory.RETRYABLE, TaskFailureCategory.PROVIDER_FAULT}
            and attempts_remain
        ):
            category = TaskFailureCategory.SIDE_EFFECT_UNKNOWN
        elif write_effect and task.side_effect_state == "committed":
            category = TaskFailureCategory.SIDE_EFFECT_COMMITTED
        side_effect_safe = task.side_effect_state in {"none", "not_started"} or idempotent
        retryable = (
            category in {TaskFailureCategory.RETRYABLE, TaskFailureCategory.PROVIDER_FAULT}
            and attempts_remain
            and side_effect_safe
        )
        if retryable:
            disposition = TaskFailureDisposition.RETRY
        elif category in {TaskFailureCategory.SIDE_EFFECT_UNKNOWN, TaskFailureCategory.SIDE_EFFECT_COMMITTED}:
            disposition = TaskFailureDisposition.BLOCK
        elif required and category == TaskFailureCategory.INFRASTRUCTURE_FAILURE:
            disposition = TaskFailureDisposition.BLOCK
        elif required and category in {TaskFailureCategory.PROVIDER_FAULT, TaskFailureCategory.PERMANENT, TaskFailureCategory.RETRYABLE}:
            disposition = TaskFailureDisposition.REPLAN
        elif required:
            disposition = TaskFailureDisposition.BLOCK
        elif category in {TaskFailureCategory.USER_REJECTED, TaskFailureCategory.CLIENT_OFFLINE}:
            disposition = TaskFailureDisposition.SKIP
        else:
            disposition = TaskFailureDisposition.PARTIAL_SUCCESS
        return TaskFailureAssessment(category, disposition, required, retryable)
