# Task Result Aggregation and Run Finalization

## Deterministic aggregation

TaskResultAggregator collects task records by task_id, not by completion order. Each successful result_ref is resolved through an injected result loader and checked against run_id, task_id, result_ref, and the task's declared output_schema. Duplicate result references, missing or mismatched records, schema violations, loader failures, and quality scores below the configured threshold become explicit per-task failures.

The report preserves every TaskResult, output, failure reason, retryable task ID, plan version, and whether bounded replanning remains available. Failed, cancelled, and skipped tasks are retained rather than silently omitted. Aggregation waits until all tasks are terminal.

## Finalization

Only a READY report can be finalized. The injected Aggregator or Verification Agent receives the complete deterministic report and produces one non-empty Run final answer. RunFinalResultRegistry serializes finalization per Run and enforces the idempotency key run_id:final:v1; repeated calls return the same final result and never call the finalizer again.

The aggregator has no Conversation repository dependency and never writes subtask messages. The Agent Host persists only the single successful Run final answer through the existing final-message persistence path. Task outputs remain in their task result store.

## Recovery policy

Output/schema/quality failures expose retryable_task_ids according to each Task's retry budget. Failures that cannot be retried expose can_replan while the Run remains below max_replans. The Orchestrator decides whether to retry selected tasks, replan, or fail the Run; aggregation itself does not mutate task state or launch new side effects.
