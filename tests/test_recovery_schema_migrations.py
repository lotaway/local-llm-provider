import pytest

from application.runtime.task_execution_lease import RedisTaskExecutionLeaseStore
from domain.runtime.recovery_schema import (
    CURRENT_AGENT_CHECKPOINT_SCHEMA_VERSION,
    CURRENT_TOOL_CHECKPOINT_SCHEMA_VERSION,
    CURRENT_TOOL_IDENTITY_SCHEMA_VERSION,
    RecoverySchemaError,
    migrate_agent_checkpoint,
    migrate_run_snapshot,
    migrate_tool_checkpoint,
    validate_tool_identity_schema_version,
)


def test_legacy_run_snapshot_migrates_only_without_active_budgets():
    migrated = migrate_run_snapshot(
        {"schema_version": 1, "dag": {}},
        budgets_enabled=False,
    )

    assert migrated["schema_version"] == 2
    assert migrated["budgets"] == {"llm": None, "tool": None}

    with pytest.raises(RecoverySchemaError):
        migrate_run_snapshot({"schema_version": 1, "dag": {}}, budgets_enabled=True)

    with pytest.raises(RecoverySchemaError):
        migrate_run_snapshot({"schema_version": 8}, budgets_enabled=False)


def test_legacy_read_agent_checkpoint_migrates_to_current_schema():
    migrated = migrate_agent_checkpoint({
        "phase": "agent_result_completed",
        "agent_name": "llm",
        "input_fingerprint": "fingerprint",
        "result_data": "answer",
        "effect": "read",
    })

    assert migrated["agent_checkpoint_schema_version"] == CURRENT_AGENT_CHECKPOINT_SCHEMA_VERSION
    assert migrated["side_effect_state"] == "none"


def test_legacy_write_agent_checkpoint_without_committed_state_fails_closed():
    with pytest.raises(RecoverySchemaError):
        migrate_agent_checkpoint({
            "phase": "agent_result_completed",
            "agent_name": "mcp",
            "input_fingerprint": "fingerprint",
            "result_data": "result",
            "effect": "non_idempotent_write",
        })


def test_legacy_read_tool_checkpoint_migrates_to_current_identity_schema():
    migrated = migrate_tool_checkpoint({
        "phase": "tool_execution_completed",
        "tool_name": "lookup",
        "effect": "read",
        "provider": "",
        "transport": "callable",
        "tool_schema_version": "1",
        "tool_identity_fingerprint": "identity",
        "arguments_fingerprint": "arguments",
        "operation_id": "operation",
        "observation": {"value": 1},
    })

    assert migrated["tool_checkpoint_schema_version"] == CURRENT_TOOL_CHECKPOINT_SCHEMA_VERSION
    assert migrated["tool_identity_schema_version"] == CURRENT_TOOL_IDENTITY_SCHEMA_VERSION
    assert migrated["side_effect_state"] == "none"


def test_legacy_write_tool_checkpoint_without_committed_state_fails_closed():
    with pytest.raises(RecoverySchemaError):
        migrate_tool_checkpoint({
            "phase": "tool_execution_completed",
            "tool_name": "write",
            "effect": "non_idempotent_write",
            "provider": "test",
            "transport": "mcp",
            "tool_schema_version": "1",
            "tool_identity_fingerprint": "identity",
            "arguments_fingerprint": "arguments",
            "operation_id": "operation",
            "observation": {"ok": True},
        })


def test_unknown_tool_identity_schema_fails_closed():
    with pytest.raises(RecoverySchemaError):
        validate_tool_identity_schema_version(2)


def test_legacy_committed_agent_checkpoint_is_migrated_by_lease_store():
    record = RedisTaskExecutionLeaseStore._normalize_checkpoint_record({
        "schema_version": 1,
        "checkpoint_schema_version": 1,
        "checkpoint": {
            "phase": "agent_result_completed",
            "agent_name": "mcp",
            "input_fingerprint": "fingerprint",
            "result_data": "client result",
            "effect": "non_idempotent_write",
            "side_effect_state": "committed",
        },
    })

    assert record["checkpoint"]["agent_checkpoint_schema_version"] == CURRENT_AGENT_CHECKPOINT_SCHEMA_VERSION
    assert record["checkpoint"].get("recovery_disposition") is None
    assert record["checkpoint_migrated_from_schema_version"] == 1


def test_legacy_tool_write_checkpoint_requires_committed_state_before_recovery():
    record = RedisTaskExecutionLeaseStore._normalize_checkpoint_record({
        "schema_version": 1,
        "checkpoint_schema_version": 1,
        "checkpoint": {
            "phase": "tool_execution_completed",
            "tool_name": "write",
            "effect": "non_idempotent_write",
            "provider": "test",
            "transport": "mcp",
            "tool_schema_version": "1",
            "tool_identity_fingerprint": "identity",
            "arguments_fingerprint": "arguments",
            "operation_id": "operation",
            "observation": {"ok": True},
        },
    })

    assert record["checkpoint"]["recovery_disposition"] == "fail_closed"
