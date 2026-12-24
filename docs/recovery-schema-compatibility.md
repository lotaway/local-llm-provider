# Recovery Schema Compatibility

## Version registry

| Persisted artifact | Current version | Accepted legacy version | Migration behavior |
|---|---:|---:|---|
| Run snapshot | 2 | 1 | Version 1 migrates to version 2 only when neither Run budget is enabled; empty budget state is materialized. |
| Task DAG snapshot | 1 | Unversioned | Missing version is interpreted as the original version 1 and normalized to an explicit version field. |
| Task execution lease | 1 | Unversioned version 1 | Missing version is normalized to 1. Unknown lease versions are rejected. |
| Task execution checkpoint envelope | 2 | 0 and 1 | Legacy checkpoint payloads are migrated by phase. Unknown envelope versions or checkpoint phases are rejected. |
| Agent result checkpoint | 1 | Unversioned version 0 | Read-only checkpoints migrate with side-effect state `none`; write checkpoints require explicit `committed` state. |
| Tool execution checkpoint | 1 | Unversioned version 0 | Complete identity and operation fields are required. Legacy read observations may infer `none`; write observations require explicit `committed`. |
| Tool identity contract | 1 | Unversioned version 0 | Legacy checkpoint and Pending payloads normalize to identity version 1. Unknown identity versions are rejected. |
| Pending snapshot | 1 | Unversioned version 0 | Legacy snapshots normalize execution_id from pending_id and migrate nested tool identity metadata. |

## Resume invariants

- `tool_schema_version` is the Provider tool input/output schema version. It is not the same as `tool_checkpoint_schema_version` or `tool_identity_schema_version`.
- A committed write checkpoint whose tool identity, arguments fingerprint, operation id, or schema identity no longer matches must not invoke the tool again. The Agent returns an uncertain failure for reconciliation.
- A legacy write checkpoint without explicit committed side-effect state is not safely migratable and fails closed.
- A legacy Run snapshot cannot be restored when Run-level LLM or tool budgets are enabled because the old snapshot does not contain consumed budget state.
- Unknown schema versions and unsupported checkpoint phases fail closed. They are never treated as the latest schema.
- Pending payloads carrying a tool identity fingerprint must carry a supported tool identity schema version after migration.

## Mixed-version deployment

| Reader | Writer | Policy |
|---|---|---|
| New | Old | Supported only for the explicitly listed legacy versions and migration rules above. |
| New | New | Supported; writers emit current versions. |
| Old | New | Not generally supported. Upgrade readers before enabling new checkpoint writers. |
| Old worker | New worker | Do not mix across a checkpoint schema change unless the old worker is documented to understand the new envelope and side-effect fields. Drain old workers before enabling a new writer version. |

## Rollback

1. Stop scheduling new write tasks.
2. Drain active Workers and resolve or retain all uncertain operations.
3. Roll back only to a reader that understands every persisted schema version currently present.
4. If the rollback reader cannot read a newer checkpoint, keep the newer reader available for recovery; do not delete or rewrite the checkpoint to make the older reader accept it.
5. Resume writes only after the active reader fleet supports the persisted versions and Provider fencing contract.
