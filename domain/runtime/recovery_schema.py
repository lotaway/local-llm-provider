from collections.abc import Mapping
from typing import Any


CURRENT_RUN_SNAPSHOT_SCHEMA_VERSION = 2
CURRENT_DAG_SNAPSHOT_SCHEMA_VERSION = 1
CURRENT_TASK_LEASE_SCHEMA_VERSION = 1
CURRENT_TASK_LEASE_CHECKPOINT_SCHEMA_VERSION = 2
CURRENT_AGENT_CHECKPOINT_SCHEMA_VERSION = 1
CURRENT_TOOL_CHECKPOINT_SCHEMA_VERSION = 1
CURRENT_TOOL_IDENTITY_SCHEMA_VERSION = 1
CURRENT_PENDING_SNAPSHOT_SCHEMA_VERSION = 1
WRITE_EFFECTS = frozenset({"write", "idempotent_write", "non_idempotent_write"})


class RecoverySchemaError(ValueError):
    def __init__(self, schema_name: str, message: str):
        super().__init__(message)
        self.schema_name = schema_name


def validate_tool_identity_schema_version(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value != CURRENT_TOOL_IDENTITY_SCHEMA_VERSION:
        raise RecoverySchemaError("tool_identity", "Tool identity schema version is unsupported")
    return value


def _copy_mapping(value: Any, schema_name: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise RecoverySchemaError(schema_name, f"{schema_name} payload must be an object")
    return dict(value)


def _read_version(payload: Mapping[str, Any], field: str, default: int, schema_name: str) -> int:
    value = payload.get(field, default)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise RecoverySchemaError(schema_name, f"{schema_name} version is invalid")
    return value


def migrate_run_snapshot(payload: Any, *, budgets_enabled: bool) -> dict[str, Any]:
    snapshot = _copy_mapping(payload, "run_snapshot")
    version = _read_version(snapshot, "schema_version", 1, "run_snapshot")
    if version not in {1, CURRENT_RUN_SNAPSHOT_SCHEMA_VERSION}:
        raise RecoverySchemaError("run_snapshot", "run snapshot schema version is unsupported")
    if version == 1:
        if budgets_enabled:
            raise RecoverySchemaError("run_snapshot", "legacy run snapshot does not contain Run budget usage")
        legacy_budgets = snapshot.get("budgets")
        if legacy_budgets is not None and legacy_budgets != {}:
            raise RecoverySchemaError("run_snapshot", "legacy Run snapshot contains an unsupported budget payload")
        snapshot["schema_version"] = CURRENT_RUN_SNAPSHOT_SCHEMA_VERSION
        snapshot["budgets"] = {"llm": None, "tool": None}
    return snapshot


def migrate_dag_snapshot(payload: Any) -> dict[str, Any]:
    snapshot = _copy_mapping(payload, "dag_snapshot")
    version = _read_version(snapshot, "schema_version", 1, "dag_snapshot")
    if version != CURRENT_DAG_SNAPSHOT_SCHEMA_VERSION:
        raise RecoverySchemaError("dag_snapshot", "DAG snapshot schema version is unsupported")
    snapshot["schema_version"] = CURRENT_DAG_SNAPSHOT_SCHEMA_VERSION
    return snapshot


def migrate_agent_checkpoint(payload: Any) -> dict[str, Any]:
    checkpoint = _copy_mapping(payload, "agent_checkpoint")
    if checkpoint.get("phase") != "agent_result_completed":
        return checkpoint
    version = _read_version(
        checkpoint,
        "agent_checkpoint_schema_version",
        0,
        "agent_checkpoint",
    )
    if version not in {0, CURRENT_AGENT_CHECKPOINT_SCHEMA_VERSION}:
        raise RecoverySchemaError("agent_checkpoint", "Agent checkpoint schema version is unsupported")
    required = ("agent_name", "input_fingerprint", "result_data")
    if any(key not in checkpoint for key in required):
        raise RecoverySchemaError("agent_checkpoint", "Agent checkpoint identity or result is incomplete")
    effect = str(checkpoint.get("effect") or "read")
    state = checkpoint.get("side_effect_state")
    if state is None and version == 0 and effect == "read":
        state = "none"
    if state not in {"none", "committed", "uncertain"}:
        raise RecoverySchemaError("agent_checkpoint", "Agent checkpoint side-effect state is invalid")
    if effect in WRITE_EFFECTS and state != "committed":
        raise RecoverySchemaError("agent_checkpoint", "committed Agent write checkpoint is required")
    if effect == "read" and state != "none":
        raise RecoverySchemaError("agent_checkpoint", "read-only Agent checkpoint cannot contain a write state")
    checkpoint["effect"] = effect
    checkpoint["side_effect_state"] = state
    checkpoint["agent_checkpoint_schema_version"] = CURRENT_AGENT_CHECKPOINT_SCHEMA_VERSION
    return checkpoint


def migrate_tool_checkpoint(payload: Any) -> dict[str, Any]:
    checkpoint = _copy_mapping(payload, "tool_checkpoint")
    phase = checkpoint.get("phase")
    if phase not in {"tool_execution_started", "tool_execution_completed"}:
        return checkpoint
    version = _read_version(
        checkpoint,
        "tool_checkpoint_schema_version",
        0,
        "tool_checkpoint",
    )
    if version not in {0, CURRENT_TOOL_CHECKPOINT_SCHEMA_VERSION}:
        raise RecoverySchemaError("tool_checkpoint", "Tool checkpoint schema version is unsupported")
    identity_version = _read_version(
        checkpoint,
        "tool_identity_schema_version",
        CURRENT_TOOL_IDENTITY_SCHEMA_VERSION if version == 0 else -1,
        "tool_identity",
    )
    if identity_version != CURRENT_TOOL_IDENTITY_SCHEMA_VERSION:
        raise RecoverySchemaError("tool_identity", "Tool identity schema version is unsupported")
    required = (
        "tool_name",
        "effect",
        "transport",
        "tool_schema_version",
        "tool_identity_fingerprint",
        "arguments_fingerprint",
        "operation_id",
    )
    if any(not isinstance(checkpoint.get(key), str) or not checkpoint.get(key) for key in required):
        raise RecoverySchemaError("tool_checkpoint", "Tool checkpoint identity is incomplete")
    if not isinstance(checkpoint.get("provider"), str):
        raise RecoverySchemaError("tool_checkpoint", "Tool checkpoint provider identity is invalid")
    if phase == "tool_execution_completed":
        if "observation" not in checkpoint:
            raise RecoverySchemaError("tool_checkpoint", "Completed tool checkpoint has no observation")
        state = checkpoint.get("side_effect_state")
        if state is None and version == 0 and checkpoint.get("effect") == "read":
            state = "none"
        if state not in {"none", "committed"}:
            raise RecoverySchemaError("tool_checkpoint", "Completed tool checkpoint side-effect state is invalid")
        if checkpoint.get("effect") in WRITE_EFFECTS and state != "committed":
            raise RecoverySchemaError("tool_checkpoint", "Completed write checkpoint is not committed")
        if checkpoint.get("effect") == "read" and state != "none":
            raise RecoverySchemaError("tool_checkpoint", "Read-only tool checkpoint has a write state")
        checkpoint["side_effect_state"] = state
    operation = checkpoint.get("operation")
    if operation is not None and not isinstance(operation, Mapping):
        raise RecoverySchemaError("tool_checkpoint", "Tool checkpoint operation is invalid")
    checkpoint["tool_checkpoint_schema_version"] = CURRENT_TOOL_CHECKPOINT_SCHEMA_VERSION
    checkpoint["tool_identity_schema_version"] = CURRENT_TOOL_IDENTITY_SCHEMA_VERSION
    return checkpoint


def migrate_task_checkpoint(payload: Any) -> dict[str, Any]:
    checkpoint = _copy_mapping(payload, "task_checkpoint")
    phase = checkpoint.get("phase")
    if phase == "agent_result_completed":
        return migrate_agent_checkpoint(checkpoint)
    if phase in {"tool_execution_started", "tool_execution_completed"}:
        return migrate_tool_checkpoint(checkpoint)
    allowed = {
        "agent_execution_started",
        "resume_execution_started",
        "agent_checkpoint",
        "waiting",
        "result_persisted",
        "reconciled_retry",
        "reconciled_failed",
    }
    if phase not in allowed:
        raise RecoverySchemaError("task_checkpoint", "Task checkpoint phase is unsupported")
    return checkpoint


def migrate_task_lease_record(payload: Any) -> dict[str, Any]:
    record = _copy_mapping(payload, "task_lease")
    schema_version = _read_version(record, "schema_version", 1, "task_lease")
    checkpoint_version = _read_version(record, "checkpoint_schema_version", 0, "task_lease_checkpoint")
    if schema_version != CURRENT_TASK_LEASE_SCHEMA_VERSION:
        raise RecoverySchemaError("task_lease", "Task execution lease schema version is unsupported")
    record["schema_version"] = CURRENT_TASK_LEASE_SCHEMA_VERSION
    if checkpoint_version not in {0, 1, CURRENT_TASK_LEASE_CHECKPOINT_SCHEMA_VERSION}:
        raise RecoverySchemaError("task_lease_checkpoint", "Task execution checkpoint schema version is unsupported")
    checkpoint = record.get("checkpoint")
    if checkpoint is not None:
        record["checkpoint"] = migrate_task_checkpoint(checkpoint)
        record["checkpoint_schema_version"] = CURRENT_TASK_LEASE_CHECKPOINT_SCHEMA_VERSION
    elif checkpoint_version == 0:
        record["checkpoint_schema_version"] = 0
    return record


def migrate_pending_snapshot(payload: Any) -> dict[str, Any]:
    snapshot = _copy_mapping(payload, "pending_snapshot")
    version = _read_version(
        snapshot,
        "pending_schema_version",
        0,
        "pending_snapshot",
    )
    if version not in {0, CURRENT_PENDING_SNAPSHOT_SCHEMA_VERSION}:
        raise RecoverySchemaError("pending_snapshot", "Pending snapshot schema version is unsupported")
    required = (
        "run_id",
        "task_id",
        "agent_name",
        "pending_id",
        "execution_subject",
        "kind",
        "payload",
        "expires_at",
    )
    if any(key not in snapshot for key in required):
        raise RecoverySchemaError("pending_snapshot", "Pending snapshot identity is incomplete")
    if version == 0:
        snapshot.setdefault("execution_id", snapshot.get("pending_id"))
    elif not snapshot.get("execution_id"):
        raise RecoverySchemaError("pending_snapshot", "Current Pending snapshot has no execution id")
    nested = snapshot.get("payload")
    if isinstance(nested, Mapping) and nested.get("tool_identity_fingerprint"):
        nested = dict(nested)
        if version == 0:
            nested.setdefault("tool_identity_schema_version", CURRENT_TOOL_IDENTITY_SCHEMA_VERSION)
        identity_version = _read_version(
            nested,
            "tool_identity_schema_version",
            CURRENT_TOOL_IDENTITY_SCHEMA_VERSION if version == 0 else -1,
            "tool_identity",
        )
        if identity_version != CURRENT_TOOL_IDENTITY_SCHEMA_VERSION:
            raise RecoverySchemaError("tool_identity", "Pending tool identity schema version is unsupported")
        snapshot["payload"] = nested
    snapshot["pending_schema_version"] = CURRENT_PENDING_SNAPSHOT_SCHEMA_VERSION
    return snapshot
