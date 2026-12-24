from __future__ import annotations

from collections.abc import Mapping
from typing import Any

RUN_SNAPSHOT_SCHEMA_VERSION = 2
DAG_SNAPSHOT_SCHEMA_VERSION = 1
TASK_PENDING_SCHEMA_VERSION = 1
TASK_EXECUTION_CHECKPOINT_SCHEMA_VERSION = 2
AGENT_CHECKPOINT_SCHEMA_VERSION = 1
TOOL_CHECKPOINT_SCHEMA_VERSION = 1
TOOL_IDENTITY_SCHEMA_VERSION = 1

SCHEMA_VERSIONS = {
    "run_snapshot": RUN_SNAPSHOT_SCHEMA_VERSION,
    "dag_snapshot": DAG_SNAPSHOT_SCHEMA_VERSION,
    "task_pending": TASK_PENDING_SCHEMA_VERSION,
    "task_execution_checkpoint": TASK_EXECUTION_CHECKPOINT_SCHEMA_VERSION,
    "agent_checkpoint": AGENT_CHECKPOINT_SCHEMA_VERSION,
    "tool_checkpoint": TOOL_CHECKPOINT_SCHEMA_VERSION,
    "tool_identity": TOOL_IDENTITY_SCHEMA_VERSION,
}


class RecoverySchemaError(ValueError):
    pass


def migrate_run_snapshot(value: Any, budgets_configured: bool) -> dict[str, Any]:
    snapshot = _require_mapping(value, "Run snapshot")
    version = _version(snapshot, "Run snapshot")
    if version == 1:
        if budgets_configured:
            raise RecoverySchemaError("legacy Run snapshot does not contain Run budget usage")
        migrated = dict(snapshot)
        migrated["schema_version"] = RUN_SNAPSHOT_SCHEMA_VERSION
        migrated["budgets"] = {"llm": None, "tool": None}
        return migrated
    if version != RUN_SNAPSHOT_SCHEMA_VERSION:
        raise RecoverySchemaError("Run snapshot schema version is unsupported")
    return dict(snapshot)


def migrate_agent_checkpoint(value: Any) -> dict[str, Any] | None:
    if not isinstance(value, Mapping):
        return None
    checkpoint = dict(value)
    version = checkpoint.get("agent_checkpoint_schema_version", 0)
    if isinstance(version, bool) or not isinstance(version, int) or version not in {0, AGENT_CHECKPOINT_SCHEMA_VERSION}:
        return None
    if checkpoint.get("phase") != "agent_result_completed" or checkpoint.get("effect", "read") != "read":
        return None
    if not {"agent_name", "input_fingerprint", "result_data"}.issubset(checkpoint):
        return None
    checkpoint["agent_checkpoint_schema_version"] = AGENT_CHECKPOINT_SCHEMA_VERSION
    return checkpoint


def validate_tool_checkpoint(value: Any) -> dict[str, Any] | None:
    if not isinstance(value, Mapping):
        return None
    checkpoint = dict(value)
    if checkpoint.get("tool_checkpoint_schema_version") != TOOL_CHECKPOINT_SCHEMA_VERSION:
        return None
    if checkpoint.get("tool_identity_schema_version") != TOOL_IDENTITY_SCHEMA_VERSION:
        return None
    required = (
        "tool_name",
        "tool_identity_fingerprint",
        "tool_schema_version",
        "arguments_fingerprint",
        "operation_id",
        "effect",
    )
    if any(not isinstance(checkpoint.get(key), str) or not checkpoint[key] for key in required):
        return None
    side_effect_state = checkpoint.get("side_effect_state")
    if side_effect_state is not None and checkpoint["effect"] == "read" and side_effect_state != "none":
        return None
    if side_effect_state is not None and checkpoint["effect"] in {"idempotent_write", "non_idempotent_write"} and side_effect_state not in {"committed", "uncertain"}:
        return None
    if checkpoint["effect"] not in {"read", "idempotent_write", "non_idempotent_write"}:
        return None
    return checkpoint


def _require_mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise RecoverySchemaError(f"{label} must be an object")
    return value


def _version(value: Mapping[str, Any], label: str) -> int:
    version = value.get("schema_version", 0)
    if isinstance(version, bool) or not isinstance(version, int):
        raise RecoverySchemaError(f"{label} schema version is invalid")
    return version
