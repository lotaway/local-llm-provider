import pytest

from application.runtime.task_failure_policy import (
    TaskFailureCategory,
    TaskFailureDisposition,
    TaskFailurePolicy,
)
from domain.runtime.task_dag import AgentTask, TaskRetryPolicy


def task(error, *, required=True, effect=None, side_effect_state="none", idempotency_key=None, attempts=3, retry_count=0):
    value = {"required": required, "effect": effect}
    if idempotency_key:
        value["idempotency_key"] = idempotency_key
    return AgentTask(
        task_id="T1",
        run_id="run-1",
        agent_name="task_llm",
        input=value,
        error=error,
        retry_count=retry_count,
        retry_policy=TaskRetryPolicy(max_attempts=attempts),
        side_effect_state=side_effect_state,
        input_schema={"type": "object"},
    )


@pytest.mark.parametrize(("error", "category"), [
    ("authorization_denied", TaskFailureCategory.PERMISSION_DENIED),
    ("pending_rejected", TaskFailureCategory.USER_REJECTED),
    ("client_offline", TaskFailureCategory.CLIENT_OFFLINE),
    ("provider_disconnected:ConnectionError", TaskFailureCategory.PROVIDER_FAULT),
    ("task_timeout", TaskFailureCategory.PROVIDER_FAULT),
    ("agent_not_registered", TaskFailureCategory.PERMANENT),
])
def test_failure_policy_classifies_failure_sources(error, category):
    assessment = TaskFailurePolicy.assess(task(error))
    assert assessment.category == category


def test_provider_fault_retries_only_with_remaining_attempts():
    assert TaskFailurePolicy.assess(task("provider_timeout")).disposition == TaskFailureDisposition.RETRY
    exhausted = TaskFailurePolicy.assess(task("provider_timeout", attempts=1, retry_count=1))
    assert exhausted.retryable is False
    assert exhausted.disposition == TaskFailureDisposition.REPLAN


def test_non_idempotent_uncertain_side_effect_blocks_retry_and_replan():
    assessment = TaskFailurePolicy.assess(task(
        "provider_disconnected:ConnectionError",
        effect="non_idempotent_write",
        side_effect_state="uncertain",
    ))
    assert assessment.category == TaskFailureCategory.SIDE_EFFECT_UNKNOWN
    assert assessment.disposition == TaskFailureDisposition.BLOCK
    assert assessment.retryable is False


def test_idempotent_write_retries_only_with_an_idempotency_key():
    unsafe = TaskFailurePolicy.assess(task(
        "provider_timeout",
        effect="idempotent_write",
        side_effect_state="uncertain",
    ))
    safe = TaskFailurePolicy.assess(task(
        "provider_timeout",
        effect="idempotent_write",
        side_effect_state="uncertain",
        idempotency_key="key-1",
    ))
    assert unsafe.retryable is False
    assert safe.retryable is True


def test_optional_failures_become_skip_or_partial_success():
    rejected = TaskFailurePolicy.assess(task("pending_rejected", required=False))
    permanent = TaskFailurePolicy.assess(task("invalid_output", required=False))
    assert rejected.disposition == TaskFailureDisposition.SKIP
    assert permanent.disposition == TaskFailureDisposition.PARTIAL_SUCCESS


def test_required_provider_failure_is_replanable_after_retry_budget_is_exhausted():
    assessment = TaskFailurePolicy.assess(task("provider_timeout", attempts=1, retry_count=1))
    assert assessment.disposition == TaskFailureDisposition.REPLAN


def test_permission_denial_is_blocked_instead_of_replanned():
    assessment = TaskFailurePolicy.assess(task("authorization_denied"))
    assert assessment.disposition == TaskFailureDisposition.BLOCK


def test_idempotent_uncertain_write_becomes_blocked_after_retry_budget_is_exhausted():
    assessment = TaskFailurePolicy.assess(task(
        "provider_timeout",
        effect="idempotent_write",
        side_effect_state="uncertain",
        idempotency_key="key-1",
        attempts=1,
        retry_count=1,
    ))
    assert assessment.category == TaskFailureCategory.SIDE_EFFECT_UNKNOWN
    assert assessment.disposition == TaskFailureDisposition.BLOCK
    assert assessment.retryable is False


def test_committed_idempotent_write_is_not_replanned():
    assessment = TaskFailurePolicy.assess(task(
        "output_quality_below_threshold",
        effect="idempotent_write",
        side_effect_state="committed",
        idempotency_key="key-1",
    ))
    assert assessment.category == TaskFailureCategory.SIDE_EFFECT_COMMITTED
    assert assessment.disposition == TaskFailureDisposition.BLOCK


def test_client_offline_is_not_replanned():
    assessment = TaskFailurePolicy.assess(task("client_offline", attempts=1, retry_count=1))
    assert assessment.category == TaskFailureCategory.CLIENT_OFFLINE
    assert assessment.disposition == TaskFailureDisposition.BLOCK


def test_dependency_result_store_failure_blocks_replanning():
    assessment = TaskFailurePolicy.assess(task("dependency_result_store_unavailable", attempts=1, retry_count=1))
    assert assessment.category == TaskFailureCategory.INFRASTRUCTURE_FAILURE
    assert assessment.disposition == TaskFailureDisposition.BLOCK
    assert assessment.retryable is False


def test_missing_dependency_result_can_trigger_replanning():
    assessment = TaskFailurePolicy.assess(task("dependency_result_missing", attempts=1, retry_count=1))
    assert assessment.category == TaskFailureCategory.PERMANENT
    assert assessment.disposition == TaskFailureDisposition.REPLAN
    assert assessment.retryable is False


def test_retry_count_tracks_failed_attempts_against_total_attempt_limit():
    assessment = TaskFailurePolicy.assess(task("provider_timeout", attempts=3, retry_count=2))
    exhausted = TaskFailurePolicy.assess(task("provider_timeout", attempts=3, retry_count=3))

    assert assessment.retryable is True
    assert exhausted.retryable is False
