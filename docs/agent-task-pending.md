# Parallel Task HITL and Client Execution Protocol

## Pending identity

Each suspended AgentTask has its own Pending record bound to run_id, task_id, agent_name, pending_id, execution_id, and execution_subject. Human approval is bound to the authenticated owner; client execution results are bound to the authenticated client identity. A Run may contain multiple pending tasks, but one task may have only one active pending decision.

## State and idempotency

Pending records transition pending -> claimed -> completed. Expired records transition to expired. A decision must match the Run, task, Agent, execution subject, pending ID, decision kind, and expiry. decision_id and a canonical decision/result fingerprint make retries idempotent. Replaying the same completed decision returns the stored record without re-executing the task; a different decision or result for the same pending ID conflicts.

The registry distinguishes missing, expired, unauthorized, and conflicting records so the HTTP layer can map them to 404, 410, 403, and 409 respectively. A failed resume releases the claim so the same decision can be retried safely.

## Scheduler behavior

A task returning waiting_human or waiting_client must include a pending ID, Agent name, execution subject, pending kind, and payload. The scheduler registers it and stores the pending identity on the corresponding AgentTask. Multiple tasks in one dispatch batch may suspend independently.

When one task suspends, all other tasks already running in that batch are allowed to finish or suspend. The scheduler then stops dispatching new batches until pending decisions are resolved. This avoids silently running additional side effects while the Run is awaiting user/client action.

resume_pending claims only the addressed pending ID and resumes only its bound task. Approval resumes the same task through the supplied resume handler; rejection marks only that task failed; cancellation marks only that task cancelled. Other pending and runnable tasks retain their state. Calling execute again after resolution resumes dependency scheduling.

## Legacy compatibility and recovery

The existing single pending_human_tool and pending_client_execution fields remain for the legacy sequential Runtime path. DAG execution uses TaskPendingRegistry and TaskDAGScheduler. The registry is currently in-memory and must be persisted by the later recovery/persistence task before process-restart recovery is enabled.
