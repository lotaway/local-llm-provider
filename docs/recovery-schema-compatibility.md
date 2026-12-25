# Recovery Schema Compatibility

## Version registry

| Artifact | Current version | Legacy version | Migration policy |
|---|---:|---:|---|
| Run snapshot | 2 | 1 | Version 1 migrates to 2 only when Run-level LLM and tool budgets are disabled; an empty budget snapshot is materialized. |
| Task DAG snapshot | 2 | 0 and 1 | Versions 0 and 1 migrate task defaults and execution metadata (`execution_mode`, `requires_wait`, `estimated_duration_seconds`) to version 2; unknown versions fail closed. |
| Task execution lease | 1 | Unversioned version 1 | Missing version is interpreted as version 1; unsupported versions are rejected. |
| Task execution checkpoint envelope | 2 | 0 and 1 | Lease claim migrates supported legacy phases and persists the migrated checkpoint with a CAS update. |
| Agent result checkpoint | 1 | Unversioned version 0 | Legacy read results may infer side-effect state `none`; write results require explicit `committed`. |
| Tool execution checkpoint | 1 | Unversioned version 0 | Requires complete tool identity, argument fingerprint and operation id. Completed reads may infer `none`; completed writes require explicit `committed`. |
| Tool identity | 1 | Unversioned version 0 | Legacy checkpoints and Pending payloads normalize to identity version 1; unknown identity versions are rejected. |
| Pending snapshot | 2 | 0 and 1 | Legacy identity fields and execution id are normalized; nested tool identity is migrated and validated. |

## Recovery invariants

- `tool_schema_version` is the Provider tool schema version. It is distinct from `tool_checkpoint_schema_version` and `tool_identity_schema_version`.
- A write checkpoint in `tool_execution_started` is uncertain and cannot be replayed automatically.
- A completed write checkpoint is reusable only when its side-effect state is `committed` and tool identity, arguments fingerprint, operation id and schema versions match the currently registered tool.
- A legacy write checkpoint without an explicit committed state, or with changed identity, fails closed and enters reconciliation instead of invoking the tool again.
- Permission revocation is enforced before checkpoint restoration. Client capability revocation cancels the corresponding Pending action and fails the Run.
- A legacy Run snapshot cannot be restored with active Run-level budgets because it lacks consumed budget state. The Run is marked failed with a stable recovery error.
- Provider outcome `unknown` remains `uncertain/Pending`; it is not converted to success and is never automatically retried.

## Mixed-version deployment

| Reader | Writer | Policy |
|---|---|---|
| New | Old | Supported only for explicitly listed legacy versions and migration rules. |
| New | New | Supported; writers emit current versions. |
| Old | New | Not generally supported. Deploy readers before enabling new checkpoint writers. |
| Old Worker | New Worker | Do not mix across checkpoint changes unless the old Worker understands the new envelope and side-effect fields. Drain old Workers before enabling a new writer version. |

## Rollback

1. Stop scheduling new write tasks.
2. Drain active Workers and resolve or retain all uncertain operations.
3. Roll back only to a reader that understands every schema version already persisted.
4. Keep a compatible newer reader available when the rollback target cannot read a persisted checkpoint. Never delete or downgrade a checkpoint to make an older reader accept it.
5. Resume writes only after the active reader fleet supports the persisted versions and Provider fencing contract.
