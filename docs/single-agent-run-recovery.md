# Single-Agent Run Recovery

## Checkpoint contract

A non-orchestrated Run becomes eligible for cross-Worker recovery only after it has persisted a `single_agent_checkpoint` with schema version 1. The checkpoint records:

- Agent name and deterministic task id
- Task epoch and Run owner epoch
- Input fingerprint
- Execution phase and, when applicable, the history index of the completed AgentResult
- Current Worker identity
- LLM and tool budget snapshots plus the optional absolute Run deadline

The Run state also persists the current step input and per-Agent private checkpoint. Agent and Tool checkpoint callbacks persist through the same owner-fenced Run store callback.

## Recovery phases

| Phase | Recovery behavior |
|---|---|
| `agent_execution_started` | Resume the same task and task epoch. Re-execution is safe before a tool write has started. |
| `tool_execution_started` | Read tools may be retried. A write is uncertain and must fail closed into reconciliation. |
| `tool_execution_completed` | Restore the observation only when Tool identity, arguments, operation id, task identity and owner epoch are compatible. |
| `agent_result_completed` without history index | Re-enter the Agent; its private Agent checkpoint must restore the result. |
| `agent_result_completed` with history index | Restore the recorded AgentResult and replay only the local result transition, without invoking the Agent again. |
| `pending` | Preserve the original task identity while waiting for client or human continuation. |
| `step_completed` | Start the next Agent step with a new task epoch and the persisted next input. |

A Run that is still marked running but has no valid Single-Agent checkpoint is not resumable. It remains fail-closed rather than guessing whether the Agent or a tool already executed. Budget snapshots must match the restored budget configuration; a mismatch fails the Run. An expired or malformed deadline also fails the Run rather than extending its lifetime during takeover.

## Ownership and fencing

- The shared Run snapshot's owner Worker id and owner epoch must match the local runtime before each checkpoint write.
- The shared-store version is refreshed only after owner identity is verified; the final write still uses compare-and-set, so a takeover racing with a checkpoint cannot be overwritten by the old Worker.
- Takeover increments the Run owner epoch. The new runtime adopts that epoch before it starts, while previously committed checkpoints remain valid evidence from the older epoch.
- Every Single-Agent step receives a deterministic task id, task epoch and `agent_fencing` context.
- A Single-Agent write is allowed only when a distributed resource lock manager is configured and the Provider declares atomic fencing. Otherwise it fails before invoking the Provider.
- A stale Worker cannot persist new Agent, Tool, Pending or result checkpoints. Provider-side atomic fencing remains the final guard against a write already in flight when ownership changes.

## Pending continuation

Client and human Pending states retain the original task id and epoch. A client result resumes the same task so MCP client-result handling can complete the original Agent operation. A human decision may resume the same Agent or start a new task if the decision transitions to another Agent. If a client capability is revoked after a write may have run, the Pending outcome is marked uncertain rather than cancelled as if no side effect occurred.
An interrupted non-idempotent Single-Agent write becomes a `write_outcome_confirmation` Pending. `mark_completed` converts its checkpoint to committed evidence; `confirm_retry` moves it to `reconciled_retry` and requires a fresh operation approval. Both resolutions validate the original task, tool, argument, operation and owner identity.
