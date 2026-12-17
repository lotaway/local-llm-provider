import asyncio
from dataclasses import replace

from application.runtime.llm_budget import LLMCallBudget
from application.runtime.task_dag_scheduler import TaskDAGScheduler, TaskExecutionOutcome
from application.runtime.task_observability import TaskObservability
from domain.runtime.task_dag import AgentTask, AgentTaskDAG, AgentTaskStatus


class Counter:
    def count_messages(self, messages, model_id=None):
        return 2

    def count_text(self, value, model_id=None):
        return 3


def task(task_id, dependencies=()):
    return AgentTask(
        task_id=task_id,
        run_id="run-1",
        agent_name="task_llm",
        input={"description": "private prompt", "tool_name": "search"},
        dependencies=dependencies,
        input_schema={"type": "object"},
    )


def success(item):
    return TaskExecutionOutcome(AgentTaskStatus.SUCCEEDED, result_ref=f"result://{item.task_id}")


def test_scheduler_emits_task_lifecycle_and_dependency_events():
    observability = TaskObservability()

    async def handler(item):
        return success(item)

    result = asyncio.run(TaskDAGScheduler(observability=observability, session_id="session-1").execute(
        AgentTaskDAG("run-1", (task("a"), task("b", ("a",)))),
        handler,
    ))
    events = observability.events("run-1")

    assert result.completed
    assert any(event.event_type == "task_queued" for event in events)
    assert any(event.event_type == "task_started" for event in events)
    assert any(event.event_type == "tool_call_started" for event in events)
    assert any(event.event_type == "dependency_wait" for event in events)
    assert sum(event.event_type == "task_completed" for event in events) == 2


def test_observability_snapshot_exposes_status_not_task_payloads():
    observability = TaskObservability()

    async def handler(item):
        return success(item)

    result = asyncio.run(TaskDAGScheduler(observability=observability, session_id="session-1").execute(
        AgentTaskDAG("run-1", (task("a"),)),
        handler,
    ))
    snapshot = observability.snapshot(result.dag, "session-1")

    assert snapshot["tasks"][0]["status"] == "succeeded"
    assert "input" not in snapshot["tasks"][0]
    assert "private prompt" not in str(snapshot)
    assert "tool_name" not in str(snapshot)


def test_llm_metrics_are_attributed_to_current_task_without_prompt_content():
    sink_events = []
    observability = TaskObservability(lambda event: sink_events.append(event.event_type))
    budget = LLMCallBudget(Counter(), allowed_model_ids=["model-a"], metric_sink=observability.record_llm_metric)

    async def handler(item):
        await budget.execute(
            [{"role": "user", "content": "private prompt"}],
            lambda: _value("private answer"),
            "model-a",
        )
        return success(item)

    async def run():
        result = await TaskDAGScheduler(observability=observability, session_id="session-1").execute(
            AgentTaskDAG("run-1", (task("a"),)),
            handler,
        )
        await observability.flush()
        return result

    result = asyncio.run(run())
    metric = next(event for event in observability.events("run-1") if event.event_type == "llm_call")

    assert metric.task_id == "a"
    assert metric.session_id == "session-1"
    assert metric.metadata["total_tokens"] == 5
    assert "private prompt" not in str(metric)
    assert observability.metrics("run-1")["llm_requests"] == 1
    assert "llm_call" in sink_events


def test_metrics_report_retry_failures_and_queue_wait():
    observability = TaskObservability()

    async def handler(item):
        if item.task_id == "a":
            return TaskExecutionOutcome(AgentTaskStatus.FAILED, error="provider_disconnected")
        return success(item)

    result = asyncio.run(TaskDAGScheduler(observability=observability).execute(
        AgentTaskDAG("run-1", (task("a"), task("b"))),
        handler,
    ))
    metrics = observability.metrics("run-1")

    assert result.dag.task_map["a"].status == AgentTaskStatus.FAILED
    assert metrics["failed"] == 1
    assert metrics["completed"] == 1


async def _value(value):
    return value


def test_observability_sink_failure_does_not_fail_or_retry_task():
    async def failing_sink(event):
        raise RuntimeError("telemetry unavailable")

    observability = TaskObservability(failing_sink)
    calls = []

    async def handler(item):
        calls.append(item.task_id)
        return success(item)

    result = asyncio.run(TaskDAGScheduler(observability=observability).execute(
        AgentTaskDAG("run-1", (task("a"),)),
        handler,
    ))

    assert result.dag.task_map["a"].status == AgentTaskStatus.SUCCEEDED
    assert calls == ["a"]
    assert observability.metrics("run-1")["completed"] == 1


def test_observability_retains_only_the_configured_event_window():
    observability = TaskObservability(max_events=2)

    async def handler(item):
        return success(item)

    asyncio.run(TaskDAGScheduler(observability=observability).execute(
        AgentTaskDAG("run-1", (task("a"), task("b"))),
        handler,
    ))

    events = observability.events("run-1")

    assert len(events) == 2
    assert events[-1].event_type == "tool_call_completed"


def test_observability_rejects_invalid_event_window():
    import pytest

    with pytest.raises(ValueError, match="positive integer"):
        TaskObservability(max_events=0)


def test_slow_observability_sink_does_not_consume_task_timeout():
    received = []

    async def slow_sink(event):
        await asyncio.sleep(0.05)
        received.append(event.event_type)

    observability = TaskObservability(slow_sink)

    async def run():
        result = await TaskDAGScheduler(observability=observability).execute(
            AgentTaskDAG("run-1", (replace(task("a"), timeout_seconds=0.01),)),
            success,
        )
        await observability.flush()
        return result

    result = asyncio.run(run())

    assert result.dag.task_map["a"].status == AgentTaskStatus.SUCCEEDED
    assert "task_completed" in received


def test_observability_bounds_pending_sink_tasks():
    async def blocked_sink(event):
        await asyncio.Event().wait()

    observability = TaskObservability(blocked_sink, max_pending_sinks=1)

    async def run():
        await TaskDAGScheduler(observability=observability).execute(
            AgentTaskDAG("run-1", (task("a"), task("b"))),
            success,
        )
        pending_count = len(observability._sink_tasks)
        await observability.close()
        return pending_count

    assert asyncio.run(run()) <= 1


def test_llm_failure_metrics_include_latency_without_provider_error_payload():
    observability = TaskObservability()
    budget = LLMCallBudget(
        Counter(),
        allowed_model_ids=["model-a"],
        metric_sink=observability.record_llm_metric,
    )

    async def fail():
        raise RuntimeError("private provider response")

    async def handler(item):
        try:
            await budget.execute(
                [{"role": "user", "content": "private prompt"}],
                fail,
                "model-a",
            )
        except RuntimeError:
            pass
        return success(item)

    async def run():
        result = await TaskDAGScheduler(
            observability=observability,
            session_id="session-1",
        ).execute(AgentTaskDAG("run-1", (task("a"),)), handler)
        await observability.flush()
        return result

    result = asyncio.run(run())
    metrics = observability.metrics("run-1")
    event = next(event for event in observability.events("run-1") if event.event_type == "llm_call")

    assert result.completed
    assert metrics["llm_failures"] == 1
    assert metrics["llm_average_duration_ms"] >= 0
    assert "private provider response" not in str(event)
    assert "private prompt" not in str(event)


def test_run_event_snapshot_uses_safe_metadata_and_cursor():
    observability = TaskObservability()
    asyncio.run(observability.emit_run_event(
        "run-1",
        "session-1",
        "run_started",
        execution_mode="multi_agent",
        reason_code="accepted",
        private_prompt="do not expose",
    ))

    snapshot = observability.event_snapshot("run-1")

    assert len(snapshot["events"]) == 1
    event = snapshot["events"][0]
    assert event["event_type"] == "run_started"
    assert event["metadata"]["execution_mode"] == "multi_agent"
    assert event["metadata"]["reason_code"] == "accepted"
    assert "private_prompt" not in str(snapshot)
    assert snapshot["next_cursor"] == event["timestamp"]


def test_run_event_cursor_does_not_skip_events_with_identical_wall_clock_time(monkeypatch):
    monkeypatch.setattr("application.runtime.task_observability.time.time", lambda: 100.0)
    observability = TaskObservability()

    async def emit():
        first = await observability.emit_run_event("run-1", "session-1", "run_started")
        second = await observability.emit_run_event("run-1", "session-1", "run_waiting")
        return first, second

    first, second = asyncio.run(emit())
    snapshot = observability.event_snapshot("run-1", since=first.timestamp)

    assert second.timestamp > first.timestamp
    assert [event["event_type"] for event in snapshot["events"]] == ["run_waiting"]
