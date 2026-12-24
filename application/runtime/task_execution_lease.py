from __future__ import annotations

import hashlib
import json
import os
import uuid
from dataclasses import dataclass
from typing import Any, Mapping

from domain.sensitive_data import redact_persisted_data
from domain.runtime.recovery_schema import RecoverySchemaError, WRITE_EFFECTS, migrate_agent_checkpoint, migrate_tool_checkpoint


_CLAIM_SCRIPT = """
local current = redis.call("GET", KEYS[1])
local now_parts = redis.call("TIME")
local now = tonumber(now_parts[1]) + tonumber(now_parts[2]) / 1000000
local previous = nil
if current then
    previous = cjson.decode(current)
    local schema_version = tonumber(previous.schema_version or 1)
    local checkpoint_schema_version = tonumber(previous.checkpoint_schema_version or 0)
    if schema_version ~= 1 or (checkpoint_schema_version ~= 0 and checkpoint_schema_version ~= 1 and checkpoint_schema_version ~= 2) then
        return false
    end
    local previous_owner_epoch = tonumber(previous.run_owner_epoch or 0)
    local incoming_owner_epoch = tonumber(ARGV[6])
    if previous.status == "completed" or previous.status == "failed" or previous.status == "uncertain" then
        return false
    end
    if previous_owner_epoch > incoming_owner_epoch then
        return false
    end
    if previous.status == "running" and previous_owner_epoch >= incoming_owner_epoch and tonumber(previous.expires_at or 0) > now then
        return false
    end
end
local epoch = 1
local checkpoint = nil
local checkpoint_version = 0
if previous then
    epoch = tonumber(previous.epoch or 0) + 1
    checkpoint = previous.checkpoint
    checkpoint_version = tonumber(previous.checkpoint_version or 0)
end
local lease_seconds = tonumber(ARGV[3]) / 1000
local record = {
    run_id = ARGV[1],
    task_id = ARGV[2],
    worker_id = ARGV[4],
    token = ARGV[5],
    epoch = epoch,
    run_owner_epoch = tonumber(ARGV[6]),
    schema_version = 1,
    checkpoint_schema_version = previous and tonumber(previous.checkpoint_schema_version or 0) or 0,
    status = "running",
    expires_at = now + lease_seconds,
    checkpoint = checkpoint,
    checkpoint_version = checkpoint_version
}
redis.call("SET", KEYS[1], cjson.encode(record), "PX", 604800000)
return cjson.encode(record)
"""

_RENEW_SCRIPT = """
local current = redis.call("GET", KEYS[1])
if not current then
    return false
end
local record = cjson.decode(current)
local schema_version = tonumber(record.schema_version or 1)
local checkpoint_schema_version = tonumber(record.checkpoint_schema_version or 0)
if schema_version ~= 1 or (checkpoint_schema_version ~= 0 and checkpoint_schema_version ~= 1 and checkpoint_schema_version ~= 2) then
    return false
end
local now_parts = redis.call("TIME")
local now = tonumber(now_parts[1]) + tonumber(now_parts[2]) / 1000000
if record.status ~= "running" or record.worker_id ~= ARGV[1] or record.token ~= ARGV[2] or tonumber(record.epoch) ~= tonumber(ARGV[3]) or tonumber(record.expires_at) <= now or tonumber(record.run_owner_epoch or 0) ~= tonumber(ARGV[5]) then
    return false
end
record.expires_at = now + tonumber(ARGV[4]) / 1000
redis.call("SET", KEYS[1], cjson.encode(record), "PX", 604800000)
return cjson.encode(record)
"""

_CHECKPOINT_SCRIPT = """
local current = redis.call("GET", KEYS[1])
if not current then
    return false
end
local record = cjson.decode(current)
local schema_version = tonumber(record.schema_version or 1)
local checkpoint_schema_version = tonumber(record.checkpoint_schema_version or 0)
if schema_version ~= 1 or (checkpoint_schema_version ~= 0 and checkpoint_schema_version ~= 1 and checkpoint_schema_version ~= 2) then
    return false
end
local now_parts = redis.call("TIME")
local now = tonumber(now_parts[1]) + tonumber(now_parts[2]) / 1000000
if record.status ~= "running" or record.worker_id ~= ARGV[1] or record.token ~= ARGV[2] or tonumber(record.epoch) ~= tonumber(ARGV[3]) or tonumber(record.expires_at) <= now or tonumber(record.run_owner_epoch or 0) ~= tonumber(ARGV[6]) then
    return false
end
local expected = tonumber(ARGV[4])
local version = tonumber(record.checkpoint_version or 0)
if version ~= expected then
    return false
end
record.checkpoint = cjson.decode(ARGV[5])
record.checkpoint_schema_version = 2
record.checkpoint_version = version + 1
record.updated_at = now
redis.call("SET", KEYS[1], cjson.encode(record), "PX", 604800000)
return cjson.encode(record)
"""

_COMPLETE_SCRIPT = """
local current = redis.call("GET", KEYS[1])
if not current then
    return false
end
local record = cjson.decode(current)
local schema_version = tonumber(record.schema_version or 1)
local checkpoint_schema_version = tonumber(record.checkpoint_schema_version or 0)
if schema_version ~= 1 or (checkpoint_schema_version ~= 0 and checkpoint_schema_version ~= 1 and checkpoint_schema_version ~= 2) then
    return false
end
local now_parts = redis.call("TIME")
local now = tonumber(now_parts[1]) + tonumber(now_parts[2]) / 1000000
if record.status ~= "running" or record.worker_id ~= ARGV[1] or record.token ~= ARGV[2] or tonumber(record.epoch) ~= tonumber(ARGV[3]) or tonumber(record.expires_at) <= now or tonumber(record.run_owner_epoch or 0) ~= tonumber(ARGV[6]) then
    return false
end
record.status = "completed"
record.result_ref = ARGV[4]
record.completed_at = now
record.expires_at = now + tonumber(ARGV[5]) / 1000
redis.call("SET", KEYS[1], cjson.encode(record), "PX", ARGV[5])
return cjson.encode(record)
"""


_RELEASE_SCRIPT = """
local current = redis.call("GET", KEYS[1])
if not current then
    return false
end
local record = cjson.decode(current)
local schema_version = tonumber(record.schema_version or 1)
local checkpoint_schema_version = tonumber(record.checkpoint_schema_version or 0)
if schema_version ~= 1 or (checkpoint_schema_version ~= 0 and checkpoint_schema_version ~= 1 and checkpoint_schema_version ~= 2) then
    return false
end
local now_parts = redis.call("TIME")
local now = tonumber(now_parts[1]) + tonumber(now_parts[2]) / 1000000
if record.status ~= "running" or record.worker_id ~= ARGV[1] or record.token ~= ARGV[2] or tonumber(record.epoch) ~= tonumber(ARGV[3]) or tonumber(record.expires_at) <= now or tonumber(record.run_owner_epoch or 0) ~= tonumber(ARGV[7]) then
    return false
end
local next_status = ARGV[4]
if next_status ~= "available" and next_status ~= "waiting" and next_status ~= "uncertain" and next_status ~= "failed" then
    return false
end
record.status = next_status
record.worker_id = nil
record.token = nil
record.expires_at = now + tonumber(ARGV[5]) / 1000
record.last_error_code = ARGV[6]
redis.call("SET", KEYS[1], cjson.encode(record), "PX", ARGV[5])
return 1
"""

_RESOLVE_UNCERTAIN_SCRIPT = """
local current = redis.call("GET", KEYS[1])
if not current then
    return false
end
local record = cjson.decode(current)
local schema_version = tonumber(record.schema_version or 1)
local checkpoint_schema_version = tonumber(record.checkpoint_schema_version or 0)
if schema_version ~= 1 or (checkpoint_schema_version ~= 0 and checkpoint_schema_version ~= 1 and checkpoint_schema_version ~= 2) then
    return false
end
if record.status ~= "uncertain" or tonumber(record.epoch) ~= tonumber(ARGV[1]) or tonumber(record.run_owner_epoch or 0) ~= tonumber(ARGV[5]) then
    return false
end
local resolution = ARGV[2]
local resolution_data = cjson.decode(ARGV[6])
if resolution == "retry" then
    record.status = "available"
elseif resolution == "failed" then
    record.status = "failed"
elseif resolution == "completed" then
    if ARGV[3] == "" then
        return false
    end
    record.status = "completed"
    record.result_ref = ARGV[3]
else
    return false
end
record.reconciliation = resolution_data.evidence
record.checkpoint = resolution_data.checkpoint
record.checkpoint_schema_version = 2
local now_parts = redis.call("TIME")
local now = tonumber(now_parts[1]) + tonumber(now_parts[2]) / 1000000
record.resolved_at = now
record.expires_at = now + tonumber(ARGV[4]) / 1000
redis.call("SET", KEYS[1], cjson.encode(record), "PX", ARGV[4])
return 1
"""


@dataclass(frozen=True, slots=True)
class TaskExecutionLease:
    run_id: str
    task_id: str
    worker_id: str
    token: str
    epoch: int
    lease_ms: int
    run_owner_epoch: int = 1
    checkpoint: dict[str, Any] | None = None
    checkpoint_version: int = 0


class RedisTaskExecutionLeaseStore:
    def __init__(
        self,
        client: Any,
        key_prefix: str = "agent_task_execution:",
        max_checkpoint_bytes: int = 524288,
        completed_retention_seconds: int = 2592000,
    ):
        self.client = client
        self.key_prefix = key_prefix.rstrip(":") or "agent_task_execution"
        if isinstance(max_checkpoint_bytes, bool) or not isinstance(max_checkpoint_bytes, int) or not 1024 <= max_checkpoint_bytes <= 4 * 1024 * 1024:
            raise ValueError("max_checkpoint_bytes must be between 1024 and 4194304")
        if isinstance(completed_retention_seconds, bool) or not isinstance(completed_retention_seconds, int) or completed_retention_seconds < 60:
            raise ValueError("completed_retention_seconds must be at least 60")
        self.max_checkpoint_bytes = max_checkpoint_bytes
        self.completed_retention_seconds = completed_retention_seconds

    @staticmethod
    def _normalize_checkpoint_record(record: dict[str, Any]) -> dict[str, Any]:
        schema_version = record.get("schema_version", 1)
        checkpoint_schema_version = record.get("checkpoint_schema_version", 0)
        if (
            isinstance(schema_version, bool)
            or not isinstance(schema_version, int)
            or isinstance(checkpoint_schema_version, bool)
            or not isinstance(checkpoint_schema_version, int)
        ):
            raise ValueError("task execution lease schema version is invalid")
        if schema_version != 1:
            raise ValueError("unsupported task execution lease schema version")
        if checkpoint_schema_version not in {0, 1, 2}:
            raise ValueError("unsupported task execution checkpoint schema version")
        checkpoint = record.get("checkpoint")
        if checkpoint is None:
            record["checkpoint_schema_version"] = 2
            return record
        if not isinstance(checkpoint, dict):
            raise ValueError("task execution checkpoint must be an object")
        if checkpoint_schema_version in {0, 1}:
            phase = checkpoint.get("phase")
            effect = checkpoint.get("effect") or "unknown"
            if phase == "waiting":
                if not isinstance(checkpoint.get("pending_record"), Mapping):
                    checkpoint["recovery_disposition"] = "fail_closed"
            elif phase == "result_persisted":
                required = {
                    "result_ref",
                    "value",
                    "quality_score",
                    "agent_name",
                    "retry_count",
                    "side_effect_state",
                    "effect",
                }
                if not required.issubset(checkpoint):
                    checkpoint["recovery_disposition"] = "fail_closed"
                elif checkpoint.get("effect") != "read" and checkpoint.get("effect") not in WRITE_EFFECTS:
                    checkpoint["recovery_disposition"] = "fail_closed"
                elif checkpoint.get("effect") in WRITE_EFFECTS and checkpoint.get("side_effect_state") != "committed":
                    checkpoint["recovery_disposition"] = "fail_closed"
                elif checkpoint.get("effect") == "read" and checkpoint.get("side_effect_state") != "none":
                    checkpoint["recovery_disposition"] = "fail_closed"
            elif (
                phase == "resume_execution_started"
                and isinstance(checkpoint.get("resume_checkpoint"), Mapping)
                and isinstance(checkpoint["resume_checkpoint"].get("pending_record"), Mapping)
            ):
                if effect != "read":
                    checkpoint["recovery_disposition"] = "fail_closed"
                else:
                    checkpoint.pop("recovery_disposition", None)
            elif phase == "agent_result_completed":
                try:
                    checkpoint.update(migrate_agent_checkpoint(checkpoint))
                except RecoverySchemaError:
                    checkpoint["recovery_disposition"] = "fail_closed"
                else:
                    checkpoint.setdefault("task_id", record.get("task_id"))
                    checkpoint.setdefault("task_epoch", record.get("epoch"))
                    checkpoint.setdefault("run_owner_epoch", record.get("run_owner_epoch"))
                    if checkpoint.get("effect") == "read" and checkpoint.get("side_effect_state") == "none":
                        checkpoint["recovery_disposition"] = "replay_read"
                    elif checkpoint.get("effect") in WRITE_EFFECTS and checkpoint.get("side_effect_state") == "committed":
                        checkpoint.pop("recovery_disposition", None)
                    else:
                        checkpoint["recovery_disposition"] = "fail_closed"
            elif phase in {"tool_execution_started", "tool_execution_completed"}:
                try:
                    checkpoint.update(migrate_tool_checkpoint(checkpoint))
                except RecoverySchemaError:
                    checkpoint["recovery_disposition"] = "fail_closed"
                else:
                    checkpoint.setdefault("task_id", record.get("task_id"))
                    checkpoint.setdefault("task_epoch", record.get("epoch"))
                    checkpoint.setdefault("run_owner_epoch", record.get("run_owner_epoch"))
                    effect = checkpoint.get("effect")
                    if effect == "read":
                        checkpoint["recovery_disposition"] = "replay_read"
                    elif (
                        phase == "tool_execution_completed"
                        and effect in WRITE_EFFECTS
                        and checkpoint.get("side_effect_state") == "committed"
                    ):
                        checkpoint.pop("recovery_disposition", None)
                    else:
                        checkpoint["recovery_disposition"] = "fail_closed"
            elif phase in {"agent_execution_started", "resume_execution_started", "agent_checkpoint"}:
                checkpoint["recovery_disposition"] = "replay_read" if effect == "read" else "fail_closed"
            elif phase == "reconciled_retry":
                if effect != "non_idempotent_write" or not checkpoint.get("operation_id") or not isinstance(checkpoint.get("retry_count"), int):
                    checkpoint["recovery_disposition"] = "fail_closed"
            elif phase == "reconciled_failed":
                if not checkpoint.get("error_code") or not checkpoint.get("side_effect_state"):
                    checkpoint["recovery_disposition"] = "fail_closed"
            else:
                checkpoint["recovery_disposition"] = "replay_read" if effect == "read" else "fail_closed"
            checkpoint["legacy_checkpoint_schema_version"] = checkpoint_schema_version
            record["checkpoint_migrated_from_schema_version"] = checkpoint_schema_version
            record["checkpoint_schema_version"] = 2
        return record

    def claim(
        self,
        run_id: str,
        task_id: str,
        worker_id: str,
        lease_seconds: int = 30,
        owner_epoch: int = 1,
    ) -> TaskExecutionLease | None:
        run_id = self._required_text(run_id, "run_id")
        task_id = self._required_text(task_id, "task_id")
        worker_id = self._required_text(worker_id, "worker_id")
        if isinstance(lease_seconds, bool) or not isinstance(lease_seconds, int) or not 5 <= lease_seconds <= 3600:
            raise ValueError("lease_seconds must be between 5 and 3600")
        if isinstance(owner_epoch, bool) or not isinstance(owner_epoch, int) or owner_epoch < 1:
            raise ValueError("owner_epoch must be a positive integer")
        token = uuid.uuid4().hex
        result = self.client.eval(
            _CLAIM_SCRIPT,
            1,
            self._key(run_id, task_id),
            run_id,
            task_id,
            lease_seconds * 1000,
            worker_id,
            token,
            owner_epoch,
        )
        if not result:
            return None
        record = self._normalize_checkpoint_record(self._decode(result))
        lease = TaskExecutionLease(
            run_id,
            task_id,
            worker_id,
            token,
            int(record["epoch"]),
            lease_seconds * 1000,
            int(record.get("run_owner_epoch") or owner_epoch),
            record.get("checkpoint") if isinstance(record.get("checkpoint"), dict) else None,
            int(record.get("checkpoint_version") or 0),
        )
        if record.get("checkpoint_migrated_from_schema_version") is not None and lease.checkpoint is not None:
            migrated_version = self.save_checkpoint(
                lease,
                lease.checkpoint,
                lease.checkpoint_version,
            )
            if migrated_version is None:
                raise RuntimeError("legacy task execution checkpoint migration lost its lease")
            lease = TaskExecutionLease(
                lease.run_id,
                lease.task_id,
                lease.worker_id,
                lease.token,
                lease.epoch,
                lease.lease_ms,
                lease.run_owner_epoch,
                lease.checkpoint,
                migrated_version,
            )
        return lease

    def renew(self, lease: TaskExecutionLease) -> bool:
        result = self.client.eval(
            _RENEW_SCRIPT,
            1,
            self._key(lease.run_id, lease.task_id),
            lease.worker_id,
            lease.token,
            lease.epoch,
            lease.lease_ms,
            lease.run_owner_epoch,
        )
        return bool(result)

    def save_checkpoint(
        self,
        lease: TaskExecutionLease,
        checkpoint: Mapping[str, Any],
        expected_version: int,
    ) -> int | None:
        if not isinstance(checkpoint, Mapping):
            raise TypeError("task checkpoint must be a mapping")
        if isinstance(expected_version, bool) or not isinstance(expected_version, int) or expected_version < 0:
            raise ValueError("expected_version must be a non-negative integer")
        safe_checkpoint = redact_persisted_data(dict(checkpoint))
        payload = json.dumps(safe_checkpoint, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        if len(payload.encode("utf-8")) > self.max_checkpoint_bytes:
            raise ValueError("task checkpoint exceeds configured size limit")
        result = self.client.eval(
            _CHECKPOINT_SCRIPT,
            1,
            self._key(lease.run_id, lease.task_id),
            lease.worker_id,
            lease.token,
            lease.epoch,
            expected_version,
            payload,
            lease.run_owner_epoch,
        )
        if not result:
            return None
        return int(self._decode(result).get("checkpoint_version", 0))

    def complete(self, lease: TaskExecutionLease, result_ref: str) -> bool:
        result_ref = self._required_text(result_ref, "result_ref")
        completed_retention_ms = self.completed_retention_seconds * 1000
        result = self.client.eval(
            _COMPLETE_SCRIPT,
            1,
            self._key(lease.run_id, lease.task_id),
            lease.worker_id,
            lease.token,
            lease.epoch,
            result_ref,
            completed_retention_ms,
            lease.run_owner_epoch,
        )
        return bool(result)

    def release(
        self,
        lease: TaskExecutionLease,
        next_status: str,
        error_code: str = "",
    ) -> bool:
        if next_status not in {"available", "waiting", "uncertain", "failed"}:
            raise ValueError("next_status is invalid")
        if error_code and (not isinstance(error_code, str) or len(error_code) > 128):
            raise ValueError("error_code is invalid")
        result = self.client.eval(
            _RELEASE_SCRIPT,
            1,
            self._key(lease.run_id, lease.task_id),
            lease.worker_id,
            lease.token,
            lease.epoch,
            next_status,
            self.completed_retention_seconds * 1000,
            error_code,
            lease.run_owner_epoch,
        )
        return bool(result)

    def resolve_uncertain(
        self,
        run_id: str,
        task_id: str,
        expected_epoch: int,
        resolution: str,
        result_ref: str = "",
        *,
        expected_owner_epoch: int = 1,
        reconciliation: Mapping[str, Any],
        checkpoint: Mapping[str, Any],
    ) -> bool:
        run_id = self._required_text(run_id, "run_id")
        task_id = self._required_text(task_id, "task_id")
        if isinstance(expected_epoch, bool) or not isinstance(expected_epoch, int) or expected_epoch < 1:
            raise ValueError("expected_epoch must be a positive integer")
        if isinstance(expected_owner_epoch, bool) or not isinstance(expected_owner_epoch, int) or expected_owner_epoch < 1:
            raise ValueError("expected_owner_epoch must be a positive integer")
        if resolution not in {"retry", "failed", "completed"}:
            raise ValueError("resolution is invalid")
        if resolution == "completed":
            result_ref = self._required_text(result_ref, "result_ref")
        if not isinstance(reconciliation, Mapping) or not isinstance(checkpoint, Mapping):
            raise TypeError("reconciliation evidence and checkpoint must be mappings")
        source = reconciliation.get("source")
        outcome = reconciliation.get("outcome")
        evidence_ref = reconciliation.get("evidence_ref")
        if source not in {"provider", "operator"}:
            raise ValueError("reconciliation source is invalid")
        expected_outcomes = {
            "retry": {"not_applied"},
            "completed": {"completed"},
            "failed": {"failed", "not_applied", "unknown"},
        }
        if outcome not in expected_outcomes[resolution]:
            raise ValueError("reconciliation outcome does not match resolution")
        self._required_text(evidence_ref, "evidence_ref")
        if source == "operator":
            self._required_text(reconciliation.get("decision_id"), "decision_id")
        if resolution == "retry":
            retry_count = checkpoint.get("retry_count")
            if checkpoint.get("phase") != "reconciled_retry":
                raise ValueError("retry resolution requires a reconciled_retry checkpoint")
            if isinstance(retry_count, bool) or not isinstance(retry_count, int) or retry_count < 1:
                raise ValueError("retry resolution requires a positive retry_count")
        if resolution == "completed":
            if checkpoint.get("phase") != "result_persisted":
                raise ValueError("completed resolution requires a result_persisted checkpoint")
            if "value" not in checkpoint or checkpoint.get("side_effect_state") != "committed":
                raise ValueError("completed resolution requires a committed result checkpoint")
        if resolution == "failed" and checkpoint.get("phase") != "reconciled_failed":
            raise ValueError("failed resolution requires a reconciled_failed checkpoint")
        resolution_data = redact_persisted_data({
            "evidence": dict(reconciliation),
            "checkpoint": dict(checkpoint),
        })
        payload = json.dumps(resolution_data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        if len(payload.encode("utf-8")) > self.max_checkpoint_bytes:
            raise ValueError("reconciliation payload exceeds configured size limit")
        result = self.client.eval(
            _RESOLVE_UNCERTAIN_SCRIPT,
            1,
            self._key(run_id, task_id),
            expected_epoch,
            resolution,
            result_ref,
            self.completed_retention_seconds * 1000,
            expected_owner_epoch,
            payload,
        )
        return bool(result)

    def get(self, run_id: str, task_id: str) -> dict[str, Any] | None:
        run_id = self._required_text(run_id, "run_id")
        task_id = self._required_text(task_id, "task_id")
        value = self.client.get(self._key(run_id, task_id))
        if value is None:
            return None
        record = self._normalize_checkpoint_record(self._decode(value))
        if record.get("run_id") != run_id or record.get("task_id") != task_id:
            raise ValueError("task execution lease identity mismatch")
        record.pop("token", None)
        return record

    @staticmethod
    def _required_text(value: str, name: str) -> str:
        if not isinstance(value, str) or not value.strip() or len(value) > 256:
            raise ValueError(f"{name} must be a non-empty string of at most 256 characters")
        return value.strip()

    @staticmethod
    def _decode(value: Any) -> dict[str, Any]:
        if isinstance(value, bytes):
            value = value.decode("utf-8")
        record = json.loads(value)
        if not isinstance(record, dict):
            raise ValueError("task execution lease record is invalid")
        return record

    def _key(self, run_id: str, task_id: str) -> str:
        identity = f"{run_id}\0{task_id}".encode("utf-8")
        digest = hashlib.sha256(identity).hexdigest()
        return f"{self.key_prefix}:task:{digest}"


_REDIS_TASK_EXECUTION_LEASE_STORE = None


def get_redis_task_execution_lease_store() -> RedisTaskExecutionLeaseStore:
    global _REDIS_TASK_EXECUTION_LEASE_STORE
    if _REDIS_TASK_EXECUTION_LEASE_STORE is not None:
        return _REDIS_TASK_EXECUTION_LEASE_STORE
    redis_url = os.getenv("REDIS_URL", "").strip()
    if not redis_url:
        raise RuntimeError("REDIS_URL is required for Redis task execution leases")
    import redis

    client = redis.Redis.from_url(
        redis_url,
        decode_responses=True,
        socket_connect_timeout=2,
        socket_timeout=2,
    )
    client.ping()
    prefix = os.getenv("TASK_EXECUTION_LEASE_REDIS_PREFIX", "agent_task_execution:")
    _REDIS_TASK_EXECUTION_LEASE_STORE = RedisTaskExecutionLeaseStore(client, prefix)
    return _REDIS_TASK_EXECUTION_LEASE_STORE
