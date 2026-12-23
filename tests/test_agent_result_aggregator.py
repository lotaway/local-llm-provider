import asyncio
from dataclasses import replace
from datetime import datetime, timezone

import pytest

from application.runtime.task_result_aggregator import (
    AggregationStatus,
    ResolvedTaskOutput,
    RunFinalResultConflictError,
    RunFinalResultRegistry,
    TaskResultAggregator,
)
from domain.runtime.task_dag import AgentTask, AgentTaskDAG, AgentTaskStatus, TaskRetryPolicy


def task(task_id, schema=None):
    now = datetime.now(timezone.utc)
    return AgentTask(
        task_id=task_id,
        run_id="run-1",
        agent_name="task_llm",
        input={"description": task_id},
        status=AgentTaskStatus.SUCCEEDED,
        result_ref=f"result://{task_id}",
        created_at=now,
        started_at=now,
        finished_at=now,
        input_schema={"type": "object"},
        output_schema=schema or {"type": "object", "required": ["answer"], "properties": {"answer": {"type": "string"}}},
    )


def output(task_id, value, quality=1.0):
    return ResolvedTaskOutput("run-1", task_id, f"result://{task_id}", value, quality)


def test_aggregation_validates_outputs_by_task_schema_not_completion_order():
    dag = AgentTaskDAG("run-1", (
        task("later"),
        task("earlier"),
    ))
    values = {
        "result://later": output("later", {"answer": "second"}),
        "result://earlier": output("earlier", {"answer": "first"}),
    }
    aggregator = TaskResultAggregator(values.get)

    report = asyncio.run(aggregator.aggregate(dag))

    assert report.status == AggregationStatus.READY
    assert list(report.outputs) == ["later", "earlier"]
    assert report.outputs["later"]["answer"] == "second"


def test_aggregation_preserves_missing_failed_and_skipped_task_reasons():
    now = datetime.now(timezone.utc)
    failed = AgentTask(
        "failed", "run-1", "task_llm", {}, status=AgentTaskStatus.FAILED,
        error="provider_timeout", retry_count=1, created_at=now, started_at=now, finished_at=now,
        input_schema={"type": "object"},
    )
    skipped = AgentTask(
        "skipped", "run-1", "task_llm", {}, status=AgentTaskStatus.SKIPPED,
        created_at=now, finished_at=now, input_schema={"type": "object"},
    )
    dag = AgentTaskDAG("run-1", (failed, skipped))
    report = asyncio.run(TaskResultAggregator(lambda ref: None).aggregate(dag))

    assert report.status == AggregationStatus.INCOMPLETE
    assert report.failures == {"failed": "task_failed", "skipped": "task_skipped"}


def test_aggregation_detects_missing_conflicting_and_low_quality_outputs():
    first = task("a")
    second = task("b")
    duplicate = AgentTask(
        task_id="b",
        run_id="run-1",
        agent_name="task_llm",
        input={},
        status=AgentTaskStatus.SUCCEEDED,
        result_ref="result://a",
        created_at=first.created_at,
        started_at=first.started_at,
        finished_at=first.finished_at,
        input_schema={"type": "object"},
        output_schema=first.output_schema,
    )
    dag = AgentTaskDAG("run-1", (first, duplicate))
    aggregator = TaskResultAggregator(lambda ref: output("a", {"answer": "ok"}))

    report = asyncio.run(aggregator.aggregate(dag))

    assert report.failures["a"] == "duplicate_result_reference"
    assert report.failures["b"] == "duplicate_result_reference"

    low = TaskResultAggregator(
        lambda ref: output("a", {"answer": "weak"}, quality=0.1),
        min_quality=0.5,
    )
    low_report = asyncio.run(low.aggregate(AgentTaskDAG("run-1", (first,))))
    assert low_report.failures["a"] == "output_quality_below_threshold"


def test_quality_evaluator_rejects_non_finite_and_out_of_range_scores():
    item = task("quality")
    values = {
        "result://quality": output("quality", {"answer": "ok"}),
    }

    for score in (float("nan"), float("inf"), -0.1, 1.1, True, "0.9"):
        aggregator = TaskResultAggregator(
            values.get,
            quality_evaluator=lambda value, current_task, score=score: score,
        )
        report = asyncio.run(aggregator.aggregate(AgentTaskDAG("run-1", (item,))))

        assert report.status == AggregationStatus.INCOMPLETE
        assert report.failures["quality"] == "output_quality_score_invalid"


def test_quality_evaluator_supports_async_verification():
    item = task("quality")
    values = {
        "result://quality": output("quality", {"answer": "verified"}),
    }

    async def verify(value, current_task):
        await asyncio.sleep(0)
        assert current_task.task_id == "quality"
        return 0.9

    report = asyncio.run(
        TaskResultAggregator(values.get, quality_evaluator=verify).aggregate(
            AgentTaskDAG("run-1", (item,))
        )
    )

    assert report.status == AggregationStatus.READY
    assert report.outputs["quality"]["answer"] == "verified"


def test_verification_budget_exhaustion_blocks_replanning():
    from application.runtime.llm_budget import LLMBudgetExceededError
    from application.runtime.task_failure_policy import TaskFailureDisposition, TaskFailurePolicy

    item = task("quality")
    values = {
        "result://quality": output("quality", {"answer": "ok"}),
    }

    async def verify(value, current_task):
        raise LLMBudgetExceededError("llm_request_limit_exceeded")

    report = asyncio.run(
        TaskResultAggregator(
            values.get,
            quality_evaluator=verify,
            max_replans=3,
        ).aggregate(AgentTaskDAG("run-1", (item,)))
    )

    assert report.status == AggregationStatus.INCOMPLETE
    assert report.failures["quality"] == "verification_budget_exhausted"
    assert report.can_replan is False
    assessment = TaskFailurePolicy.assess(item, report.failures["quality"])
    assert assessment.disposition == TaskFailureDisposition.BLOCK


def test_verification_execution_failure_blocks_replanning():
    from application.runtime.task_result_aggregator import VerificationExecutionError
    from application.runtime.task_failure_policy import TaskFailureDisposition, TaskFailurePolicy

    item = task("quality")
    values = {
        "result://quality": output("quality", {"answer": "ok"}),
    }

    async def verify(value, current_task):
        raise VerificationExecutionError("verification_execution_failed")

    report = asyncio.run(
        TaskResultAggregator(
            values.get,
            quality_evaluator=verify,
            max_replans=3,
        ).aggregate(AgentTaskDAG("run-1", (item,)))
    )

    assert report.status == AggregationStatus.INCOMPLETE
    assert report.failures["quality"] == "verification_execution_failed"
    assert report.can_replan is False
    assessment = TaskFailurePolicy.assess(item, report.failures["quality"])
    assert assessment.disposition == TaskFailureDisposition.BLOCK


def test_aggregation_rejects_wrong_result_identity_and_output_schema():
    item = task("a")
    wrong_identity = TaskResultAggregator(lambda ref: output("other", {"answer": "ok"}))
    report = asyncio.run(wrong_identity.aggregate(AgentTaskDAG("run-1", (item,))))
    assert "identity" in report.failures["a"]

    invalid_schema = task("b", {"type": "integer"})
    invalid = TaskResultAggregator(lambda ref: output("b", {"answer": "wrong"}))
    invalid_report = asyncio.run(invalid.aggregate(AgentTaskDAG("run-1", (invalid_schema,))))
    assert "schema" in invalid_report.failures["b"]


def test_aggregation_waits_until_all_tasks_are_terminal():
    pending = AgentTask(
        task_id="a",
        run_id="run-1",
        agent_name="task_llm",
        input={},
        input_schema={"type": "object"},
    )
    report = asyncio.run(TaskResultAggregator(lambda ref: None).aggregate(AgentTaskDAG("run-1", (pending,))))

    assert report.status == AggregationStatus.WAITING
    assert report.outputs == {}


def test_finalization_is_once_per_run_and_never_writes_task_results_to_conversation():
    registry = RunFinalResultRegistry()
    aggregator = TaskResultAggregator(
        lambda ref: output("a", {"answer": "done"}),
        final_result_registry=registry,
    )
    dag = AgentTaskDAG("run-1", (task("a"),))
    report = asyncio.run(aggregator.aggregate(dag))
    calls = []

    async def finalizer(value):
        calls.append(value)
        return value.outputs["a"]["answer"]

    async def finalize():
        first = await aggregator.finalize(report, finalizer)
        second = await aggregator.finalize(report, finalizer)
        return first, second

    first, second = asyncio.run(finalize())

    assert first == second
    assert first.final_answer == "done"
    assert first.idempotency_key == "run-1:final:v1"
    assert len(calls) == 1


def test_validation_failures_can_retry_only_with_remaining_task_attempts():
    retryable = task("retryable")
    retryable = replace(retryable, retry_policy=TaskRetryPolicy(max_attempts=2))
    exhausted = AgentTask(
        "exhausted", "run-1", "task_llm", {},
        status=AgentTaskStatus.SUCCEEDED,
        result_ref="result://exhausted",
        retry_count=0,
        retry_policy=TaskRetryPolicy(max_attempts=1),
        created_at=retryable.created_at,
        started_at=retryable.started_at,
        finished_at=retryable.finished_at,
        input_schema={"type": "object"},
        output_schema=retryable.output_schema,
    )
    dag = AgentTaskDAG("run-1", (retryable, exhausted))
    aggregator = TaskResultAggregator(
        lambda ref: output("retryable", {"answer": "weak"}, quality=0.1),
        min_quality=0.5,
    )
    report = asyncio.run(aggregator.aggregate(dag))

    assert report.retryable_task_ids == ("retryable",)
    assert report.can_replan is True


def test_finalization_rejects_incomplete_aggregation():
    now = datetime.now(timezone.utc)
    failed = AgentTask(
        "a", "run-1", "task_llm", {}, status=AgentTaskStatus.FAILED,
        error="provider_error", retry_count=1, created_at=now, started_at=now,
        finished_at=now, input_schema={"type": "object"},
    )
    report = asyncio.run(TaskResultAggregator(lambda ref: None).aggregate(AgentTaskDAG("run-1", (failed,))))

    with pytest.raises(ValueError, match="fully validated"):
        asyncio.run(TaskResultAggregator(lambda ref: None).finalize(report, lambda value: "answer"))



def test_uncertain_side_effect_prevents_automatic_task_retry_or_finalization():
    item = AgentTask(
        "write", "run-1", "task_mcp", {},
        status=AgentTaskStatus.FAILED,
        error="task_timeout",
        retry_count=0,
        created_at=datetime.now(timezone.utc),
        started_at=datetime.now(timezone.utc),
        finished_at=datetime.now(timezone.utc),
        input_schema={"type": "object"},
        side_effect_state="uncertain",
    )
    report = asyncio.run(TaskResultAggregator(lambda ref: None).aggregate(AgentTaskDAG("run-1", (item,))))

    assert report.failures["write"] == "side_effect_uncertain"
    assert report.retryable_task_ids == ()



def test_uncertain_side_effect_requires_reconciliation_before_replanning():
    item = AgentTask(
        "write", "run-1", "task_mcp", {},
        status=AgentTaskStatus.FAILED,
        error="task_timeout",
        retry_count=1,
        created_at=datetime.now(timezone.utc),
        started_at=datetime.now(timezone.utc),
        finished_at=datetime.now(timezone.utc),
        input_schema={"type": "object"},
        side_effect_state="uncertain",
    )
    report = asyncio.run(TaskResultAggregator(lambda ref: None).aggregate(AgentTaskDAG("run-1", (item,))))

    assert report.can_replan is False


def test_optional_task_failure_allows_partial_success_finalization():
    required = task("required")
    optional = AgentTask(
        task_id="optional",
        run_id="run-1",
        agent_name="task_llm",
        input={"description": "optional", "required": False},
        status=AgentTaskStatus.FAILED,
        error="provider_timeout",
        retry_count=1,
        created_at=required.created_at,
        started_at=required.started_at,
        finished_at=required.finished_at,
        input_schema={"type": "object"},
        output_schema=required.output_schema,
    )
    aggregator = TaskResultAggregator(lambda ref: output("required", {"answer": "usable"}))
    report = asyncio.run(aggregator.aggregate(AgentTaskDAG("run-1", (required, optional))))

    assert report.status == AggregationStatus.READY
    assert report.failures == {}
    assert report.outputs["required"]["answer"] == "usable"
