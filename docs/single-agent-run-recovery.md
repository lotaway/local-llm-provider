# Single-Agent Run recovery

Single-Agent Runtime steps use the shared Task Execution Lease Store when the Host uses the Redis Run Store and has a configured worker identity and public URL.

## Execution protocol

1. The Run snapshot records the active Agent, deterministic step ID, continuation input, budget usage, and absolute deadline before Agent execution begins.
2. The worker claims a task lease using the current Run owner epoch. Each claim increments the Task epoch.
3. Agent and Callable Tool checkpoint callbacks persist execution phase, input fingerprint, tool identity, schema version, arguments fingerprint, stable operation ID, observation, and side-effect state through lease-version CAS.
4. The worker renews the Task lease while the Agent executes. A failed renewal cancels the local execution. The Host persists the Run continuation after each Agent result.
5. A replacement Host claims the Run snapshot with a higher Run owner epoch and claims the same deterministic step ID. Old worker checkpoint and completion writes are rejected by the Task lease token/epoch checks.
6. A completed Agent result or tool observation is restored without repeating the completed work. A read-only interrupted step may be replayed. An idempotent write may be retried with the same operation ID.
7. An interrupted non-idempotent write becomes uncertain and creates a write_outcome_confirmation Pending. It is never replayed automatically. mark_completed requires a supplied result; confirm_retry records an operator reconciliation decision before the same operation ID is retried under a new lease.
8. Human and client Pending records retain the originating step identity. Approval replay and client-result replay resume that step under a new lease rather than starting an unrelated step.

## Recovery boundaries

- Run owner CAS, Task lease epoch, and Provider resource fencing are separate protections. The Host passes (run_id, task_id, run_owner_epoch, task_epoch) to fenced Providers when available.
- A Provider is protected against stale writes only if it atomically enforces the supplied fencing identity at its own side-effect commit boundary.
- Tool checkpoint restoration validates the current registered tool identity, Provider, transport, schema version, argument fingerprint, and operation ID. Identity drift fails closed.
- LLM and RAG intermediate reasoning is not persisted. A read-only interrupted inference may be replayed; a completed result is restored from its checkpoint.
- Single-Agent recovery is disabled unless the Run Store is shared Redis state. File-backed Run snapshots do not authorize cross-worker takeover.
- The absolute single-Agent deadline is stored in the Run snapshot and remains in force after takeover and Pending resumption.
