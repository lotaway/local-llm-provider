import hashlib
import json
import math
import time
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Any, Mapping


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
