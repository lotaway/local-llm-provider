import pytest

from application.runtime.recovery_schema import (
    AGENT_CHECKPOINT_SCHEMA_VERSION,
    RUN_SNAPSHOT_SCHEMA_VERSION,
    RecoverySchemaError,
    migrate_agent_checkpoint,
    migrate_run_snapshot,
    validate_tool_checkpoint,
)


def test_legacy_run_snapshot_migrates_without_budget_configuration():
    migrated = migrate_run_snapshot(
        {"schema_version": 1, "dag": {"schema_version": 1}},
        budgets_configured=False,
    )

    assert migrated["schema_version"] == RUN_SNAPSHOT_SCHEMA_VERSION
    assert migrated["budgets"] == {"llm": None, "tool": None}


def test_legacy_run_snapshot_fails_closed_when_budget_is_configured():
    with pytest.raises(RecoverySchemaError, match="budget usage"):
        migrate_run_snapshot({"schema_version": 1}, budgets_configured=True)


def test_unknown_run_snapshot_version_fails_closed():
    with pytest.raises(RecoverySchemaError, match="unsupported"):
        migrate_run_snapshot({"schema_version": 999}, budgets_configured=False)


def test_legacy_completed_read_agent_checkpoint_migrates():
    migrated = migrate_agent_checkpoint({
        "phase": "agent_result_completed",
        "effect": "read",
        "agent_name": "llm",
        "input_fingerprint": "fingerprint",
        "result_data": "answer",
    })

    assert migrated["agent_checkpoint_schema_version"] == AGENT_CHECKPOINT_SCHEMA_VERSION


def test_agent_checkpoint_rejects_legacy_write_or_incomplete_result():
    assert migrate_agent_checkpoint({
        "phase": "agent_result_completed",
        "effect": "non_idempotent_write",
        "agent_name": "tool",
        "input_fingerprint": "fingerprint",
        "result_data": "result",
    }) is None
    assert migrate_agent_checkpoint({
        "phase": "agent_result_completed",
        "effect": "read",
        "agent_name": "llm",
    }) is None


def test_tool_checkpoint_requires_supported_identity_versions():
    checkpoint = {
        "tool_checkpoint_schema_version": 1,
        "tool_identity_schema_version": 1,
        "tool_name": "provider.write",
        "tool_identity_fingerprint": "identity",
        "tool_schema_version": "2",
        "arguments_fingerprint": "arguments",
        "operation_id": "operation",
        "effect": "non_idempotent_write",
        "side_effect_state": "committed",
    }

    assert validate_tool_checkpoint(checkpoint) == checkpoint
    assert validate_tool_checkpoint({**checkpoint, "tool_identity_schema_version": 2}) is None
    assert validate_tool_checkpoint({**checkpoint, "side_effect_state": "none"}) is None
