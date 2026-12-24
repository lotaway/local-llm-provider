from collections.abc import Mapping
from typing import Any


CURRENT_RUN_SNAPSHOT_SCHEMA_VERSION = 2
CURRENT_SINGLE_AGENT_CHECKPOINT_SCHEMA_VERSION = 1
CURRENT_AGENT_CHECKPOINT_SCHEMA_VERSION = 1
CURRENT_TOOL_CHECKPOINT_SCHEMA_VERSION = 1
CURRENT_TOOL_IDENTITY_SCHEMA_VERSION = 1
WRITE_EFFECTS = frozenset({"idempotent_write", "non_idempotent_write"})


class RecoverySchemaError(ValueError):
    def __init__(self, schema_name: str, message: str):
        super().__init__(message)
        self.schema_name = schema_name


def _copy_mapping(value: Any, schema_name: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise RecoverySchemaError(schema_name, f"{schema_name} payload must be an object")
    return dict(value)


def _read_version(payload: Mapping[str, Any], field: str, default: int, schema_name: str) -> int:
    value = payload.get(field, default)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise RecoverySchemaError(schema_name, f"{schema_name} version is invalid")
    return value


def validate_tool_identity_schema_version(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value != CURRENT_TOOL_IDENTITY_SCHEMA_VERSION:
        raise RecoverySchemaError("tool_identity", "Tool identity schema version is unsupported")
    return value


def migrate_run_snapshot(payload: Any, *, budgets_enabled: bool) -> dict[str, Any]:
    snapshot = _copy_mapping(payload, "run_snapshot")
    version = _read_version(snapshot, "schema_version", 1, "run_snapshot")
    if version not in {1, CURRENT_RUN_SNAPSHOT_SCHEMA_VERSION}:
        raise RecoverySchemaError("run_snapshot", "Run snapshot schema version is unsupported")
    if version == 1:
        if budgets_enabled:
            raise RecoverySchemaError("run_snapshot", "Legacy Run snapshot has no budget usage state")
        legacy_budgets = snapshot.get("budgets")
        if legacy_budgets is not None and legacy_budgets != {}:
            raise RecoverySchemaError("run_snapshot", "Legacy Run snapshot has an unsupported budget payload")
        snapshot["schema_version"] = CURRENT_RUN_SNAPSHOT_SCHEMA_VERSION
        snapshot["budgets"] = {"llm": None, "tool": None}
    return snapshot


def migrate_agent_checkpoint(payload: Any) -> dict[str, Any]:
    checkpoint = _copy_mapping(payload, "agent_checkpoint")
    if checkpoint.get("phase") != "agent_result_completed":
        return checkpoint
    version = _read_version(checkpoint, "agent_checkpoint_schema_version", 0, "agent_checkpoint")
    if version not in {0, CURRENT_AGENT_CHECKPOINT_SCHEMA_VERSION}:
        raise RecoverySchemaError("agent_checkpoint", "Agent checkpoint schema version is unsupported")
    if any(key not in checkpoint for key in ("agent_name", "input_fingerprint", "result_data")):
        raise RecoverySchemaError("agent_checkpoint", "Agent checkpoint identity or result is incomplete")
    if "task_id" in checkpoint and (not isinstance(checkpoint["task_id"], str) or not checkpoint["task_id"]):
        raise RecoverySchemaError("agent_checkpoint", "Agent checkpoint task identity is invalid")
    for field in ("task_epoch", "run_owner_epoch"):
        value = checkpoint.get(field)
        if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 1):
            raise RecoverySchemaError("agent_checkpoint", "Agent checkpoint fencing epoch is invalid")
    effect = str(checkpoint.get("effect") or "read")
    if effect != "read" and effect not in WRITE_EFFECTS:
        raise RecoverySchemaError("agent_checkpoint", "Agent checkpoint effect is unsupported")
    state = checkpoint.get("side_effect_state")
    if state is None and version == 0 and effect == "read":
        state = "none"
    if state not in {"none", "committed", "uncertain"}:
        raise RecoverySchemaError("agent_checkpoint", "Agent checkpoint side-effect state is invalid")
    if effect in WRITE_EFFECTS and state != "committed":
        raise RecoverySchemaError("agent_checkpoint", "Agent write checkpoint is not committed")
    if effect == "read" and state != "none":
        raise RecoverySchemaError("agent_checkpoint", "Read-only Agent checkpoint has a write state")
    checkpoint["effect"] = effect
    checkpoint["side_effect_state"] = state
    checkpoint["agent_checkpoint_schema_version"] = CURRENT_AGENT_CHECKPOINT_SCHEMA_VERSION
    return checkpoint


def migrate_tool_checkpoint(payload: Any) -> dict[str, Any]:
    checkpoint = _copy_mapping(payload, "tool_checkpoint")
    phase = checkpoint.get("phase")
    if phase not in {"tool_execution_started", "tool_execution_completed"}:
        return checkpoint
    version = _read_version(checkpoint, "tool_checkpoint_schema_version", 0, "tool_checkpoint")
    if version not in {0, CURRENT_TOOL_CHECKPOINT_SCHEMA_VERSION}:
        raise RecoverySchemaError("tool_checkpoint", "Tool checkpoint schema version is unsupported")
    identity_version = _read_version(
        checkpoint,
        "tool_identity_schema_version",
        CURRENT_TOOL_IDENTITY_SCHEMA_VERSION if version == 0 else -1,
        "tool_identity",
    )
    validate_tool_identity_schema_version(identity_version)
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
    if checkpoint.get("effect") != "read" and checkpoint.get("effect") not in WRITE_EFFECTS:
        raise RecoverySchemaError("tool_checkpoint", "Tool checkpoint effect is unsupported")
    if not isinstance(checkpoint.get("provider"), str):
        raise RecoverySchemaError("tool_checkpoint", "Tool checkpoint provider identity is invalid")
    if "task_id" in checkpoint and (not isinstance(checkpoint["task_id"], str) or not checkpoint["task_id"]):
        raise RecoverySchemaError("tool_checkpoint", "Tool checkpoint task identity is invalid")
    for field in ("task_epoch", "run_owner_epoch"):
        value = checkpoint.get(field)
        if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 1):
            raise RecoverySchemaError("tool_checkpoint", "Tool checkpoint fencing epoch is invalid")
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
