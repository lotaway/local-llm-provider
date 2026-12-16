# Dependency-aware Agent Task Scheduler

## Execution model

The scheduler executes one AgentTaskDAG within its Run. It does not create Sessions or AgentRuntime instances. Tasks with no dependencies, or whose dependencies have succeeded, are eligible for dispatch. A dependent task never starts before all dependency tasks reach succeeded.

## Concurrency and fairness

- max_concurrency bounds active tasks in one Run.
- An optional shared asyncio semaphore applies a process-wide concurrency bound across scheduler instances.
- Ready tasks are ordered by descending priority, then creation time and task ID. The scheduler dispatches at most max_concurrency tasks per batch.
- An optional resource predicate can defer tasks whose required resources are unavailable. Deferred tasks remain pending and do not block unrelated eligible work.

## Outcomes and failure behavior

Handlers return TaskExecutionOutcome with succeeded, failed, waiting_human, waiting_client, or cancelled status. Success requires a result_ref; failure requires an error code. Results remain task-scoped and are not merged into the Run final result.

A failed dependency causes its pending descendants to become skipped. Independent tasks continue. Task timeouts and classified handler errors use the task retry policy with bounded exponential backoff. Exhausted tasks remain failed. If a task enters waiting_human or waiting_client, the scheduler returns a suspended DAG and does not dispatch new dependent work.

Cancellation propagates through asyncio.TaskGroup to active handlers and marks active tasks cancelled before propagating cancellation to the caller.


## Run cancellation and uncertain side effects

Cancelling a Run cancels the scheduler task, lets asyncio.TaskGroup cancel and await active handlers, marks queued and waiting tasks cancelled, cancels their pending records, and persists the final DAG snapshot through the configured state persister before propagating CancelledError. cancel_dag provides the same state transition for a suspended DAG with no active scheduler coroutine.

A per-task timeout is caught inside that task's execution wrapper. It does not cancel unrelated tasks in the same batch. Provider disconnections, client-offline failures, and timeouts receive distinct error codes. Retries remain bounded by TaskRetryPolicy.

Writes carry side_effect_state: not_started, committed, or uncertain. Cancellation/timeout during an active write marks it uncertain; a successful write marks it committed. Uncertain or committed writes are not automatically retried unless the operation is explicitly idempotent and carries a server-validated idempotency key. Aggregation preserves uncertainty and blocks finalization until the Orchestrator resolves it.
