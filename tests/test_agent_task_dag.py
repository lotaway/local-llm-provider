from datetime import datetime, timezone

import pytest

from domain.runtime.task_dag import AgentTask, AgentTaskDAG, AgentTaskStatus, TaskRetryPolicy


def task(task_id, dependencies=(), **kwargs):
    return AgentTask(
        task_id=task_id,
        run_id="run-1",
        agent_name="llm",
        input={"query": task_id},
        dependencies=dependencies,
        input_schema={"type": "object"},
        **kwargs,
    )


def test_dag_validates_dependencies_agents_and_input_schema():
    dag = AgentTaskDAG("run-1", (task("a"), task("b", ("a",))))

    dag.validate({"llm"}, lambda agent, value, schema: agent == "llm" and schema["type"] == "object")

    with pytest.raises(ValueError, match="not registered"):
        dag.validate({"rag"}, lambda *args: True)
    with pytest.raises(ValueError, match="does not match schema"):
        dag.validate({"llm"}, lambda *args: False)


def test_dag_rejects_unknown_duplicate_and_cross_run_dependencies():
    with pytest.raises(ValueError, match="unknown task"):
        AgentTaskDAG("run-1", (task("a", ("missing",)),))
    with pytest.raises(ValueError, match="unique"):
        AgentTaskDAG("run-1", (task("a"), task("a")))
    with pytest.raises(ValueError, match="belong"):
        AgentTaskDAG("run-1", (task("a"), AgentTask(
            task_id="b", run_id="run-2", agent_name="llm", input={}, input_schema={"type": "object"}
        )))


def test_dag_rejects_cycles_and_self_dependencies():
    with pytest.raises(ValueError, match="cycle"):
        AgentTaskDAG("run-1", (task("a", ("b",)), task("b", ("a",))))
    with pytest.raises(ValueError, match="cannot include itself"):
        task("a", ("a",))


def test_ready_tasks_only_include_successful_dependencies():
    first = task("a").transition(AgentTaskStatus.READY).transition(AgentTaskStatus.RUNNING)
    second = task("b", ("a",))
    dag = AgentTaskDAG("run-1", (first, second))

    assert dag.ready_tasks() == ()
    completed = first.transition(AgentTaskStatus.SUCCEEDED, result_ref="result://a")
    ready = AgentTaskDAG("run-1", (completed, second)).ready_tasks()

    assert [item.task_id for item in ready] == ["b"]


def test_task_state_machine_tracks_timestamps_and_results():
    created = task("a")
    ready = created.transition(AgentTaskStatus.READY)
    running = ready.transition(AgentTaskStatus.RUNNING)
    waiting = running.transition(AgentTaskStatus.WAITING_HUMAN)
    resumed = waiting.transition(AgentTaskStatus.RUNNING)
    completed = resumed.transition(AgentTaskStatus.SUCCEEDED, result_ref="result://a")

    assert ready.started_at is None
    assert running.started_at is not None
    assert waiting.finished_at is None
    assert completed.finished_at is not None
    assert completed.result_ref == "result://a"
    with pytest.raises(ValueError, match="invalid task status transition"):
        completed.transition(AgentTaskStatus.RUNNING)


def test_failed_task_retries_only_within_policy():
    retryable = task("a", retry_policy=TaskRetryPolicy(max_attempts=2))
    failed = retryable.transition(AgentTaskStatus.READY).transition(AgentTaskStatus.RUNNING).transition(
        AgentTaskStatus.FAILED, error="provider timeout"
    )
    retried = failed.transition(AgentTaskStatus.READY)

    assert failed.retry_count == 1
    assert retried.status == AgentTaskStatus.READY
    exhausted = retried.transition(AgentTaskStatus.RUNNING).transition(
        AgentTaskStatus.FAILED, error="provider timeout"
    )
    with pytest.raises(ValueError, match="retry limit"):
        exhausted.transition(AgentTaskStatus.READY)


def test_task_requires_timezone_aware_timestamps_and_schema():
    with pytest.raises(ValueError, match="timezone-aware"):
        task("a", created_at=datetime.now())
    with pytest.raises(ValueError, match="input_schema"):
        AgentTask("a", "run-1", "llm", {}, input_schema={})



def test_failed_and_succeeded_transitions_require_a_result_or_error_reference():
    running = task("a").transition(AgentTaskStatus.READY).transition(AgentTaskStatus.RUNNING)

    with pytest.raises(ValueError, match="require an error"):
        running.transition(AgentTaskStatus.FAILED)
    with pytest.raises(ValueError, match="require a result_ref"):
        running.transition(AgentTaskStatus.SUCCEEDED)


def test_dag_rejects_more_than_128_tasks():
    tasks = tuple(task(f"task-{index}") for index in range(129))

    with pytest.raises(ValueError, match="task count exceeds"):
        AgentTaskDAG("run-1", tasks)


def test_task_rejects_oversized_input_payload():
    with pytest.raises(ValueError, match="task input exceeds"):
        AgentTask(
            task_id="large",
            run_id="run-1",
            agent_name="llm",
            input={"query": "x" * 131073},
            input_schema={"type": "object"},
        )


def test_task_timeout_and_retry_budget_are_bounded():
    with pytest.raises(ValueError, match="timeout_seconds must be between"):
        task("slow", timeout_seconds=3601)

    with pytest.raises(ValueError, match="max_attempts must be between"):
        TaskRetryPolicy(max_attempts=11)

    with pytest.raises(ValueError, match="retry backoff range"):
        TaskRetryPolicy(max_attempts=2, max_backoff_seconds=301)



def test_failed_waiting_task_gets_valid_execution_timestamps():
    from domain.runtime.task_dag import AgentTaskStatus

    task = AgentTask(
        task_id="T1",
        run_id="run-1",
        agent_name="task_llm",
        input={"task_id": "T1", "description": "wait for approval", "agent_type": "llm", "dependencies": []},
        input_schema={"type": "object"},
        output_schema={"type": "string"},
        status=AgentTaskStatus.WAITING_HUMAN,
    )

    failed = task.transition(AgentTaskStatus.FAILED, error="pending approval expired")

    assert failed.started_at == task.created_at
    assert failed.finished_at is not None
    assert failed.finished_at >= failed.started_at



def test_task_execution_metadata_is_validated_and_preserved_across_transitions():
    created = task(
        "long-running",
        execution_mode="long_running",
        requires_wait=True,
        estimated_duration_seconds=120,
    )
    ready = created.transition(AgentTaskStatus.READY)

    assert ready.execution_mode == "long_running"
    assert ready.requires_wait is True
    assert ready.estimated_duration_seconds == 120

    with pytest.raises(ValueError, match="execution_mode"):
        task("invalid-mode", execution_mode="single_agent")
    with pytest.raises(ValueError, match="requires_wait"):
        task("invalid-wait", requires_wait="yes")
    with pytest.raises(ValueError, match="estimated_duration_seconds"):
        task("invalid-estimate", estimated_duration_seconds=float("inf"))
