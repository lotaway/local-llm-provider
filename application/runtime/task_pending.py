import hashlib
import json
import math
import time
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Any, Mapping
from domain.runtime.recovery_schema import CURRENT_TOOL_IDENTITY_SCHEMA_VERSION, validate_tool_identity_schema_version


TASK_PENDING_SCHEMA_VERSION = 2


class TaskPendingError(ValueError):
    pass


class TaskPendingNotFoundError(TaskPendingError):
    pass


class TaskPendingConflictError(TaskPendingError):
    pass


class TaskPendingExpiredError(TaskPendingError):
    pass


class TaskPendingAuthorizationError(TaskPendingError):
    pass


@dataclass(frozen=True, slots=True)
class TaskPending:
    run_id: str
    task_id: str
    agent_name: str
    pending_id: str
    execution_id: str
    execution_subject: str
    kind: str
    payload: Mapping[str, Any]
    status: str
    created_at: float
    expires_at: float
    decision_id: str | None = None
    decision: str | None = None
    decision_fingerprint: str | None = None
    result_fingerprint: str | None = None
    task_outcome: Mapping[str, Any] | None = None

    def __post_init__(self):
        object.__setattr__(self, "payload", _freeze_payload(self.payload))
        if self.task_outcome is not None:
            object.__setattr__(self, "task_outcome", _freeze_payload(self.task_outcome))


class TaskPendingRegistry:
    ALLOWED_DECISIONS = {
        "operation_approval": {"approve", "reject", "cancel"},
        "tool_approval": {"approve", "reject", "cancel"},
        "write_outcome_confirmation": {"mark_completed", "confirm_retry", "cancel"},
        "mcp_auth_required": {"authorization_completed", "reject", "cancel"},
        "client_execution_required": {"client_result", "cancel"},
    }

    def __init__(self):
        import asyncio
        self._lock = asyncio.Lock()
        self._records = {}

    async def register(
        self,
        run_id: str,
        task_id: str,
        agent_name: str,
        pending_id: str,
        execution_subject: str,
        kind: str,
        payload: Mapping[str, Any],
        expires_at: float | None = None,
        execution_id: str | None = None,
    ) -> TaskPending:
        self._validate_registration(run_id, task_id, agent_name, pending_id, execution_subject, kind, payload, execution_id)
        payload = _freeze_payload(payload)
        if payload.get("tool_identity_fingerprint"):
            payload = _freeze_payload({
                **dict(payload),
                "tool_identity_schema_version": CURRENT_TOOL_IDENTITY_SCHEMA_VERSION,
            })
        if expires_at is None:
            expiry = time.time() + 600
        elif isinstance(expires_at, bool) or not isinstance(expires_at, (int, float)) or not math.isfinite(expires_at):
            raise TaskPendingError("task pending expiry must be a finite timestamp")
        else:
            expiry = float(expires_at)
        if expiry <= time.time():
            raise TaskPendingExpiredError("task pending expiry must be in the future")
        async with self._lock:
            return self._register_locked(run_id, task_id, agent_name, pending_id, execution_subject, kind, payload, expiry, execution_id)

    def _register_locked(self, run_id, task_id, agent_name, pending_id, subject, kind, payload, expiry, execution_id):
        resolved_execution_id = pending_id if execution_id is None else execution_id
        existing = self._records.get(pending_id)
        if existing:
            if self._same_registration(existing, run_id, task_id, agent_name, subject, kind, payload, resolved_execution_id):
                return existing
            raise TaskPendingConflictError("pending_id is already bound to another task")
        self._assert_execution_id_available(run_id, pending_id, resolved_execution_id)
        self._assert_task_has_no_pending(run_id, task_id)
        record = TaskPending(
            run_id, task_id, agent_name, pending_id, resolved_execution_id,
            subject, kind, payload, "pending", time.time(), expiry,
        )
        self._records[pending_id] = record
        return record

    async def claim_decision(
        self,
        run_id: str,
        task_id: str,
        agent_name: str,
        pending_id: str,
        execution_subject: str,
        decision: str,
        decision_id: str,
        result: Any = None,
    ) -> tuple[TaskPending, bool]:
        fingerprint = self._fingerprint(decision, result)
        result_fingerprint = self._fingerprint("result", result)
        async with self._lock:
            record = self._require_record(pending_id)
            self._validate_identity(record, run_id, task_id, agent_name, execution_subject)
            self._validate_decision(record, decision)
            if record.status == "expired":
                raise TaskPendingExpiredError("task pending has expired")
            if record.status == "cancelled":
                raise TaskPendingConflictError("task pending was cancelled")
            if record.status == "completed":
                self._assert_replay(record, decision_id, fingerprint)
                return record, True
            if record.status != "pending":
                raise TaskPendingConflictError("task pending decision is already in progress")
            if record.expires_at <= time.time():
                self._records[pending_id] = replace(record, status="expired")
                raise TaskPendingExpiredError("task pending has expired")
            if not isinstance(decision_id, str) or not decision_id.strip():
                raise TaskPendingError("decision_id is required")
            updated = replace(
                record,
                status="claimed",
                decision_id=decision_id,
                decision=decision,
                decision_fingerprint=fingerprint,
                result_fingerprint=result_fingerprint,
            )
            self._records[pending_id] = updated
            return updated, False

    async def complete(
        self,
        pending_id: str,
        decision_id: str,
        result: Any = None,
        task_outcome: Mapping[str, Any] | None = None,
    ) -> TaskPending:
        async with self._lock:
            record = self._require_record(pending_id)
            if record.status != "claimed" or record.decision_id != decision_id:
                raise TaskPendingConflictError("task pending claim does not match")
            result_fingerprint = self._fingerprint("result", result)
            if record.result_fingerprint != result_fingerprint:
                raise TaskPendingConflictError("completion result differs from claimed result")
            if task_outcome is not None and not isinstance(task_outcome, Mapping):
                raise TaskPendingError("completed task outcome must be an object")
            frozen_outcome = _freeze_payload(task_outcome) if task_outcome is not None else None
            updated = replace(record, status="completed", task_outcome=frozen_outcome)
            self._records[pending_id] = updated
            return updated

    async def release(self, pending_id: str, decision_id: str) -> TaskPending:
        async with self._lock:
            record = self._require_record(pending_id)
            if record.status != "claimed" or record.decision_id != decision_id:
                raise TaskPendingConflictError("task pending claim does not match")
            status = "expired" if record.expires_at <= time.time() else "pending"
            updated = replace(record, status=status, decision_id=None, decision=None, decision_fingerprint=None)
            self._records[pending_id] = updated
            return updated

    async def cancel_pending(self, pending_id: str, *, uncertain: bool = False) -> TaskPending:
        async with self._lock:
            record = self._require_record(pending_id)
            if record.status == "pending" and not uncertain:
                updated = replace(
                    record,
                    status="cancelled",
                    decision_id=None,
                    decision=None,
                    decision_fingerprint=None,
                )
                self._records[pending_id] = updated
                return updated
            if record.status in {"pending", "claimed"}:
                updated = replace(
                    record,
                    status="expired",
                    decision_id=None,
                    decision=None,
                    decision_fingerprint=None,
                    task_outcome={
                        "error": "claimed_action_interrupted" if record.status == "claimed" else "revoked_action_outcome_uncertain",
                        "side_effect_state": "uncertain",
                    },
                )
                self._records[pending_id] = updated
                return updated
            return record

    async def cancel_run(self, run_id: str) -> tuple[TaskPending, ...]:
        async with self._lock:
            cancelled = []
            for pending_id, record in tuple(self._records.items()):
                if record.run_id != run_id or record.status not in {"pending", "claimed"}:
                    continue
                updated = replace(
                    record,
                    status="cancelled",
                    decision_id=None,
                    decision=None,
                    decision_fingerprint=None,
                )
                self._records[pending_id] = updated
                cancelled.append(updated)
            return tuple(cancelled)

    async def snapshot_run(self, run_id: str) -> list[dict[str, Any]]:
        if not isinstance(run_id, str) or not run_id.strip():
            raise TaskPendingError("run_id is required")
        async with self._lock:
            self._expire_due_locked()
            records = [record for record in self._records.values() if record.run_id == run_id]
            return [
                {
                    "schema_version": TASK_PENDING_SCHEMA_VERSION,
                    "run_id": record.run_id,
                    "task_id": record.task_id,
                    "agent_name": record.agent_name,
                    "pending_id": record.pending_id,
                    "execution_id": record.execution_id,
                    "execution_subject": record.execution_subject,
                    "kind": record.kind,
                    "payload": _thaw_payload(record.payload),
                    "status": record.status,
                    "created_at": record.created_at,
                    "expires_at": record.expires_at,
                    "decision_id": record.decision_id,
                    "decision": record.decision,
                    "decision_fingerprint": record.decision_fingerprint,
                    "result_fingerprint": record.result_fingerprint,
                    "task_outcome": _thaw_payload(record.task_outcome) if record.task_outcome is not None else None,
                }
                for record in records
            ]

    @staticmethod
    def _migrate_snapshot(item: Mapping[str, Any], run_id: str, now: float) -> dict[str, Any]:
        version = item.get("schema_version", 0)
        if isinstance(version, bool) or not isinstance(version, int):
            raise TaskPendingError("task pending snapshot schema version is invalid")
        if version not in {0, 1, TASK_PENDING_SCHEMA_VERSION}:
            raise TaskPendingError("task pending snapshot schema version is unsupported")
        migrated = dict(item)
        if version in {0, 1}:
            payload = migrated.get("payload")
            if not isinstance(payload, Mapping):
                raise TaskPendingError("legacy task pending payload is invalid")
            if not migrated.get("task_id"):
                migrated["task_id"] = payload.get("task_id")
            if not migrated.get("agent_name"):
                migrated["agent_name"] = payload.get("agent_name") or payload.get("agent")
            if not migrated.get("pending_id"):
                migrated["pending_id"] = payload.get("pending_id")
            if not migrated.get("execution_id"):
                migrated["execution_id"] = migrated.get("pending_id")
            if not migrated.get("kind"):
                migrated["kind"] = payload.get("kind") or payload.get("action")
            if not migrated.get("execution_subject"):
                migrated["execution_subject"] = payload.get("client_id") or payload.get("owner_id")
            if not migrated.get("status"):
                migrated["status"] = "pending"
            if migrated.get("expires_at") is None:
                migrated["expires_at"] = payload.get("expires_at")
            if migrated.get("expires_at") is None:
                raise TaskPendingError("legacy task pending expiry is missing")
            if migrated.get("created_at") is None:
                migrated["created_at"] = min(now, float(migrated["expires_at"]))
            nested_payload = migrated.get("payload")
            if isinstance(nested_payload, Mapping) and nested_payload.get("tool_identity_fingerprint"):
                nested_payload = dict(nested_payload)
                nested_payload.setdefault("tool_identity_schema_version", CURRENT_TOOL_IDENTITY_SCHEMA_VERSION)
                migrated["payload"] = nested_payload
            migrated.setdefault("execution_id", migrated.get("pending_id"))
            migrated["schema_version"] = TASK_PENDING_SCHEMA_VERSION
        nested_payload = migrated.get("payload")
        if isinstance(nested_payload, Mapping) and nested_payload.get("tool_identity_fingerprint"):
            try:
                validate_tool_identity_schema_version(
                    nested_payload.get("tool_identity_schema_version", -1)
                )
            except ValueError as error:
                raise TaskPendingError("pending tool identity schema version is unsupported") from error
        if migrated.get("run_id") != run_id:
            raise TaskPendingError("task pending snapshot belongs to another Run")
        return migrated

    async def restore_run(self, run_id: str, snapshots: Any) -> tuple[TaskPending, ...]:
        if not isinstance(run_id, str) or not run_id.strip():
            raise TaskPendingError("run_id is required")
        if not isinstance(snapshots, (list, tuple)) or len(snapshots) > 256:
            raise TaskPendingError("task pending snapshot list is invalid")
        restored = []
        now = time.time()
        async with self._lock:
            for raw_item in snapshots:
                if not isinstance(raw_item, Mapping):
                    raise TaskPendingError("task pending snapshot is invalid")
                item = self._migrate_snapshot(raw_item, run_id, now)
                status = str(item.get("status") or "pending")
                if status not in {"pending", "claimed", "completed", "cancelled", "expired"}:
                    raise TaskPendingError("task pending snapshot status is invalid")
                payload = item.get("payload")
                outcome = item.get("task_outcome")
                if outcome is not None and not isinstance(outcome, Mapping):
                    raise TaskPendingError("task pending outcome snapshot is invalid")
                self._validate_registration(
                    run_id,
                    item.get("task_id"),
                    item.get("agent_name"),
                    item.get("pending_id"),
                    item.get("execution_subject"),
                    item.get("kind"),
                    payload,
                    item.get("execution_id"),
                )
                expires_at = item.get("expires_at")
                created_at = item.get("created_at", now)
                if isinstance(expires_at, bool) or not isinstance(expires_at, (int, float)) or not math.isfinite(expires_at):
                    raise TaskPendingError("task pending snapshot expiry is invalid")
                if isinstance(created_at, bool) or not isinstance(created_at, (int, float)) or not math.isfinite(created_at):
                    raise TaskPendingError("task pending snapshot creation time is invalid")
                if status == "claimed":
                    status = "expired"
                    outcome = {
                        "status": "failed",
                        "error": "claimed_action_interrupted",
                        "side_effect_state": "uncertain" if (payload or {}).get("effect") in {"write", "idempotent_write", "non_idempotent_write"} else "none",
                    }
                if float(expires_at) <= now and status == "pending":
                    status = "expired"
                record = TaskPending(
                    run_id=run_id,
                    task_id=item["task_id"],
                    agent_name=item["agent_name"],
                    pending_id=item["pending_id"],
                    execution_id=item.get("execution_id") or item["pending_id"],
                    execution_subject=item["execution_subject"],
                    kind=item["kind"],
                    payload=payload,
                    status=status,
                    created_at=float(created_at),
                    expires_at=float(expires_at),
                    decision_id=item.get("decision_id") if status == "completed" else None,
                    decision=item.get("decision") if status == "completed" else None,
                    decision_fingerprint=item.get("decision_fingerprint") if status == "completed" else None,
                    result_fingerprint=item.get("result_fingerprint") if status == "completed" else None,
                    task_outcome=outcome,
                )
                existing = self._records.get(record.pending_id)
                if existing is not None:
                    if existing != record:
                        raise TaskPendingConflictError("restored pending conflicts with an existing record")
                    restored.append(existing)
                    continue
                self._assert_execution_id_available(run_id, record.pending_id, record.execution_id)
                if record.status == "pending":
                    self._assert_task_has_no_pending(run_id, record.task_id)
                self._records[record.pending_id] = record
                restored.append(record)
        return tuple(restored)


    async def get(self, pending_id: str) -> TaskPending:
        async with self._lock:
            self._expire_due_locked()
            return self._require_record(pending_id)

    async def list_pending(self, run_id: str) -> tuple[TaskPending, ...]:
        async with self._lock:
            self._expire_due_locked()
            return tuple(record for record in self._records.values() if record.run_id == run_id and record.status == "pending")

    def _expire_due_locked(self):
        now = time.time()
        for pending_id, record in tuple(self._records.items()):
            if record.status == "pending" and record.expires_at <= now:
                self._records[pending_id] = replace(record, status="expired")

    @staticmethod
    def _validate_registration(run_id, task_id, agent_name, pending_id, subject, kind, payload, execution_id):
        values = (run_id, task_id, agent_name, pending_id, subject, kind)
        if any(not isinstance(value, str) or not value.strip() for value in values):
            raise TaskPendingError("task pending identity fields are required")
        if execution_id is not None and (not isinstance(execution_id, str) or not execution_id.strip()):
            raise TaskPendingError("execution_id must be a non-empty string")
        if kind not in TaskPendingRegistry.ALLOWED_DECISIONS or not isinstance(payload, Mapping):
            raise TaskPendingError("task pending kind or payload is invalid")

    def _assert_execution_id_available(self, run_id, pending_id, execution_id):
        if any(
            item.run_id == run_id and item.pending_id != pending_id and item.execution_id == execution_id
            for item in self._records.values()
        ):
            raise TaskPendingConflictError("execution_id is already bound to another pending")

    def _assert_task_has_no_pending(self, run_id, task_id):
        if any(item.run_id == run_id and item.task_id == task_id and item.status == "pending" for item in self._records.values()):
            raise TaskPendingConflictError("task already has an active pending decision")

    @staticmethod
    def _same_registration(record, run_id, task_id, agent_name, subject, kind, payload, execution_id):
        return (
            record.run_id == run_id and record.task_id == task_id
            and record.agent_name == agent_name and record.execution_subject == subject
            and record.kind == kind and record.execution_id == execution_id
            and _thaw_payload(record.payload) == _thaw_payload(payload)
        )

    def _require_record(self, pending_id):
        record = self._records.get(pending_id)
        if record is None:
            raise TaskPendingNotFoundError("task pending was not found")
        return record

    @staticmethod
    def _validate_identity(record, run_id, task_id, agent_name, subject):
        if (record.run_id, record.task_id, record.agent_name, record.execution_subject) != (run_id, task_id, agent_name, subject):
            raise TaskPendingAuthorizationError("task pending identity does not match")

    @staticmethod
    def _validate_decision(record, decision):
        if not isinstance(decision, str) or not decision.strip():
            raise TaskPendingError("decision must be a non-empty string")
        if decision not in TaskPendingRegistry.ALLOWED_DECISIONS[record.kind]:
            raise TaskPendingError("decision is not allowed for this pending kind")

    @staticmethod
    def _assert_replay(record, decision_id, fingerprint):
        if record.decision_id != decision_id or record.decision_fingerprint != fingerprint:
            raise TaskPendingConflictError("pending decision replay conflicts with the completed decision")

    @staticmethod
    def _fingerprint(decision, result):
        if not isinstance(decision, str) or not decision.strip():
            raise TaskPendingError("decision must be a non-empty string")
        try:
            normalized_result = _thaw_payload(_freeze_payload(result))
            value = json.dumps(
                {"decision": decision, "result": normalized_result},
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
                allow_nan=False,
            )
        except (TypeError, ValueError) as error:
            raise TaskPendingError("decision result must contain finite JSON values") from error
        return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _freeze_payload(value):
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise TaskPendingError("task pending payload keys must be strings")
        return MappingProxyType({key: _freeze_payload(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_payload(item) for item in value)
    if value is None or isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return value
    raise TaskPendingError("task pending payload must contain finite JSON values")


def _thaw_payload(value):
    if isinstance(value, Mapping):
        return {key: _thaw_payload(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw_payload(item) for item in value]
    return value
