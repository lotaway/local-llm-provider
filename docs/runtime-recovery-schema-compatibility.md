# Runtime recovery schema compatibility

Recovery payloads are versioned independently. The outer Run snapshot version does not replace the versions owned by nested payloads.

| Payload | Current schema | Migration owner | Recovery rule |
| --- | ---: | --- | --- |
| Run orchestration snapshot | 2 | `application.runtime.recovery_schema` | Version 1 is accepted only when no Run budget is configured; unknown versions fail closed. |
| Task DAG snapshot | 1 | `application.orchestration.planning` | Legacy unversioned snapshots are normalized with safe defaults, then fully validated as a DAG. |
| Task Pending snapshot | 1 | `application.runtime.task_pending` | Legacy pending records are normalized only when identity, payload, and expiry can be recovered. |
| Task execution checkpoint | 2 | `application.runtime.task_execution_lease` | Legacy read checkpoints may replay; ambiguous write checkpoints fail closed. |
| Agent result checkpoint | 1 | `clients.agents.agent_base` | A legacy completed read result can migrate when agent identity, input fingerprint, and result are present. |
| Tool execution checkpoint | 1 | `clients.agents.callable_tool_agent` and `application.runtime.recovery_schema` | Tool and identity schema versions must match; effect and side-effect state must be consistent. |
| Tool identity | 1 | Tool registration and dispatcher recovery | Provider, transport, schema, identity fingerprint, and argument fingerprint bind the restored observation to the registered operation. |

## Compatibility and rollback

- A migration may preserve a checkpoint only when its execution identity and side-effect meaning remain provable.
- Unknown future schema versions are rejected. Workers must not downgrade or reinterpret a payload they do not understand.
- Legacy read work may be replayed when no result can be safely restored.
- A legacy write without stable operation identity or authoritative side-effect state is not replayed automatically.
- A Run snapshot created with budget enforcement cannot be restored from a version that did not persist budget usage.
- Mixed-version workers are safe only when every worker understands the payload version it may claim. During rollout, deploy readers before writers and do not roll back to a worker that cannot read the newly written schema.
- Rollback must preserve the shared Redis records. Do not delete or rewrite unknown checkpoint payloads as a rollback shortcut.
- Pending decisions and external provider operations retain their own authorization, identity, expiry, and reconciliation checks after migration.
