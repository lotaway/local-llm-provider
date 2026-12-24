import asyncio
import time

import pytest

from application.runtime.task_pending import TaskPendingRegistry
from domain.runtime.recovery_schema import (
    CURRENT_AGENT_CHECKPOINT_SCHEMA_VERSION,
    CURRENT_PENDING_SNAPSHOT_SCHEMA_VERSION,
    CURRENT_TOOL_CHECKPOINT_SCHEMA_VERSION,
    CURRENT_TOOL_IDENTITY_SCHEMA_VERSION,
    RecoverySchemaError,
    migrate_agent_checkpoint,
    migrate_dag_snapshot,
    migrate_pending_snapshot,
    migrate_run_snapshot,
    migrate_task_lease_record,
    migrate_tool_checkpoint,
)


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


def test_legacy_write_agent_checkpoint_without_commit_state_fails_closed():
    with pytest.raises(RecoverySchemaError):
        migrate_agent_checkpoint({
            "phase": "agent_result_completed",
            "agent_name": "mcp",
            "input_fingerprint": "fingerprint",
            "result_data": "result",
            "effect": "non_idempotent_write",
        })


def test_unknown_agent_checkpoint_version_fails_closed():
    with pytest.raises(RecoverySchemaError):
        migrate_agent_checkpoint({
            "phase": "agent_result_completed",
            "agent_checkpoint_schema_version": 9,
            "agent_name": "llm",
            "input_fingerprint": "fingerprint",
            "result_data": "answer",
            "effect": "read",
            "side_effect_state": "none",
        })


def test_legacy_read_tool_checkpoint_migrates_identity_and_checkpoint_versions():
    migrated = migrate_tool_checkpoint({
        "phase": "tool_execution_completed",
        "tool_name": "lookup",
        "effect": "read",
        "provider": "test",
        "transport": "mcp",
        "tool_schema_version": "3",
        "tool_identity_fingerprint": "identity",
        "arguments_fingerprint": "arguments",
        "operation_id": "operation",
        "observation": {"value": 1},
    })

    assert migrated["tool_checkpoint_schema_version"] == CURRENT_TOOL_CHECKPOINT_SCHEMA_VERSION
    assert migrated["tool_identity_schema_version"] == CURRENT_TOOL_IDENTITY_SCHEMA_VERSION
    assert migrated["side_effect_state"] == "none"


def test_legacy_write_tool_checkpoint_without_commit_state_fails_closed():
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
        migrate_tool_checkpoint({
            "phase": "tool_execution_started",
            "tool_checkpoint_schema_version": 1,
            "tool_identity_schema_version": 2,
            "tool_name": "lookup",
            "effect": "read",
            "provider": "test",
            "transport": "mcp",
            "tool_schema_version": "1",
            "tool_identity_fingerprint": "identity",
            "arguments_fingerprint": "arguments",
            "operation_id": "operation",
        })


def test_legacy_pending_snapshot_migrates_execution_and_tool_identity_versions():
    migrated = migrate_pending_snapshot({
        "run_id": "run-1",
        "task_id": "task-1",
        "agent_name": "mcp",
        "pending_id": "pending-1",
        "execution_subject": "subject",
        "kind": "tool_approval",
        "payload": {"tool_identity_fingerprint": "identity"},
        "expires_at": 9999999999,
    })

    assert migrated["pending_schema_version"] == CURRENT_PENDING_SNAPSHOT_SCHEMA_VERSION
    assert migrated["execution_id"] == "pending-1"
    assert migrated["payload"]["tool_identity_schema_version"] == CURRENT_TOOL_IDENTITY_SCHEMA_VERSION


def test_unknown_pending_schema_fails_closed():
    with pytest.raises(RecoverySchemaError):
        migrate_pending_snapshot({
            "pending_schema_version": 8,
            "run_id": "run-1",
            "task_id": "task-1",
            "agent_name": "mcp",
            "pending_id": "pending-1",
            "execution_subject": "subject",
            "kind": "tool_approval",
            "payload": {},
            "expires_at": 9999999999,
        })


def test_run_snapshot_legacy_budget_boundary_is_explicit():
    legacy = {"schema_version": 1, "dag": {}}

    migrated = migrate_run_snapshot(legacy, budgets_enabled=False)
    assert migrated["schema_version"] == 2
    assert migrated["budgets"] == {"llm": None, "tool": None}

    with pytest.raises(RecoverySchemaError):
        migrate_run_snapshot(legacy, budgets_enabled=True)

    assert migrate_run_snapshot({"schema_version": 2, "dag": {}, "budgets": {}}, budgets_enabled=True)["schema_version"] == 2

    with pytest.raises(RecoverySchemaError):
        migrate_run_snapshot({"schema_version": 3}, budgets_enabled=False)


def test_dag_snapshot_rejects_unknown_schema_version():
    assert migrate_dag_snapshot({"schema_version": 1, "run_id": "run-1", "tasks": []})["schema_version"] == 1

    with pytest.raises(RecoverySchemaError):
        migrate_dag_snapshot({"schema_version": 2, "run_id": "run-1", "tasks": []})


def test_task_lease_migrates_legacy_read_checkpoint_and_rejects_unknown_versions():
    migrated = migrate_task_lease_record({
        "schema_version": 1,
        "checkpoint_schema_version": 1,
        "checkpoint": {
            "phase": "tool_execution_completed",
            "tool_name": "lookup",
            "effect": "read",
            "provider": "test",
            "transport": "mcp",
            "tool_schema_version": "1",
            "tool_identity_fingerprint": "identity",
            "arguments_fingerprint": "arguments",
            "operation_id": "operation",
            "observation": {"value": 1},
        },
    })

    assert migrated["checkpoint_schema_version"] == 2
    assert migrated["checkpoint"]["tool_checkpoint_schema_version"] == 1

    with pytest.raises(RecoverySchemaError):
        migrate_task_lease_record({"schema_version": 2, "checkpoint_schema_version": 0})

    with pytest.raises(RecoverySchemaError):
        migrate_task_lease_record({"schema_version": 1, "checkpoint_schema_version": 9})


def test_pending_registry_emits_and_restores_versioned_snapshots():
    registry = TaskPendingRegistry()
    pending = asyncio.run(registry.register(
        "run-1",
        "task-1",
        "mcp",
        "pending-1",
        "browser",
        "tool_approval",
        {"tool_identity_fingerprint": "identity"},
        expires_at=time.time() + 600,
    ))
    snapshot = asyncio.run(registry.snapshot_run("run-1"))

    assert snapshot[0]["pending_schema_version"] == CURRENT_PENDING_SNAPSHOT_SCHEMA_VERSION
    assert snapshot[0]["payload"]["tool_identity_schema_version"] == CURRENT_TOOL_IDENTITY_SCHEMA_VERSION

    restored = asyncio.run(TaskPendingRegistry().restore_run("run-1", snapshot))

    assert len(restored) == 1
    assert restored[0].execution_id == "pending-1"


def test_pending_registry_can_cancel_one_revoked_execution():
    registry = TaskPendingRegistry()
    asyncio.run(registry.register(
        "run-1",
        "task-1",
        "mcp",
        "pending-1",
        "browser",
        "tool_approval",
        {"required_capability": "filesystem"},
        expires_at=time.time() + 600,
    ))

    cancelled = asyncio.run(registry.cancel_pending("pending-1"))

    assert cancelled.status == "cancelled"
    assert asyncio.run(registry.get("pending-1")).status == "cancelled"
