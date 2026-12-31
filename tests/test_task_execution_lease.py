import json

import pytest

from application.runtime.task_execution_lease import RedisTaskExecutionLeaseStore


class FakeRedis:
    def __init__(self):
        self.values = {}
        self.now = 1000.0

    def get(self, key):
        return self.values.get(key)

    def eval(self, script, numkeys, key, *args):
        current = self.values.get(key)
        record = json.loads(current) if current is not None else None

        if "local epoch = 1" in script:
            run_id, task_id, lease_ms, worker_id, token, owner_epoch = args
            if record and record.get("schema_version", 1) != 1:
                return None
            if record and record.get("checkpoint_schema_version", 0) not in {0, 1, 2}:
                return None
            if record and record["status"] in {"completed", "failed", "uncertain"}:
                return None
            if record and record["run_owner_epoch"] > int(owner_epoch):
                return None
            if (
                record
                and record["status"] == "running"
                and record["run_owner_epoch"] >= int(owner_epoch)
                and record["expires_at"] > self.now
            ):
                return None
            epoch = int(record["epoch"]) + 1 if record else 1
            value = {
                "run_id": run_id,
                "task_id": task_id,
                "worker_id": worker_id,
                "token": token,
                "epoch": epoch,
                "run_owner_epoch": int(owner_epoch),
                "schema_version": 1,
                "checkpoint_schema_version": record.get("checkpoint_schema_version", 0) if record else 0,
                "status": "running",
                "expires_at": self.now + int(lease_ms) / 1000,
                "checkpoint": record.get("checkpoint") if record else None,
                "checkpoint_version": record.get("checkpoint_version", 0) if record else 0,
            }
            self.values[key] = json.dumps(value)
            return json.dumps(value)

        if "record.status ~= \"running\"" in script and "record.expires_at = now + tonumber(ARGV[4])" in script:
            worker_id, token, epoch, lease_ms, owner_epoch = args
            if not self._owns(record, worker_id, token, epoch, owner_epoch):
                return None
            if record["expires_at"] <= self.now:
                return None
            record["expires_at"] = self.now + int(lease_ms) / 1000
            self.values[key] = json.dumps(record)
            return json.dumps(record)

        if "local expected = tonumber(ARGV[4])" in script:
            worker_id, token, epoch, expected, payload, owner_epoch = args
            if not self._owns(record, worker_id, token, epoch, owner_epoch):
                return None
            if record["expires_at"] <= self.now or record["checkpoint_version"] != int(expected):
                return None
            record["checkpoint"] = json.loads(payload)
            record["checkpoint_schema_version"] = 2
            record["checkpoint_version"] += 1
            record["updated_at"] = self.now
            self.values[key] = json.dumps(record)
            return json.dumps(record)

        if "local next_status = ARGV[4]" in script:
            worker_id, token, epoch, next_status, retention_ms, error_code, owner_epoch = args
            if not self._owns(record, worker_id, token, epoch, owner_epoch) or record["expires_at"] <= self.now:
                return None
            record["status"] = next_status
            record.pop("worker_id", None)
            record.pop("token", None)
            record["expires_at"] = self.now + int(retention_ms) / 1000
            record["last_error_code"] = error_code
            self.values[key] = json.dumps(record)
            return 1

        if "local resolution_data = cjson.decode(ARGV[6])" in script:
            expected_epoch, resolution, result_ref, retention_ms, owner_epoch, payload = args
            if (
                not record
                or record["status"] != "uncertain"
                or record["epoch"] != int(expected_epoch)
                or record["run_owner_epoch"] != int(owner_epoch)
            ):
                return None
            resolution_data = json.loads(payload)
            record["status"] = {
                "retry": "available",
                "failed": "failed",
                "completed": "completed",
            }[resolution]
            if resolution == "completed":
                record["result_ref"] = result_ref
            record["reconciliation"] = resolution_data["evidence"]
            record["checkpoint"] = resolution_data["checkpoint"]
            record["checkpoint_schema_version"] = 2
            record["checkpoint_version"] += 1
            record["resolved_at"] = self.now
            record["expires_at"] = self.now + int(retention_ms) / 1000
            self.values[key] = json.dumps(record)
            return 1

        if 'record.status = "completed"' in script:
            worker_id, token, epoch, result_ref, retention_ms, owner_epoch = args
            if not self._owns(record, worker_id, token, epoch, owner_epoch):
                return None
            if record["expires_at"] <= self.now:
                return None
            record["status"] = "completed"
            record["result_ref"] = result_ref
            record["completed_at"] = self.now
            record["expires_at"] = self.now + int(retention_ms) / 1000
            self.values[key] = json.dumps(record)
            return json.dumps(record)

        raise AssertionError("unexpected Redis script")

    @staticmethod
    def _owns(record, worker_id, token, epoch, owner_epoch):
        return bool(
            record
            and record["status"] == "running"
            and record["worker_id"] == worker_id
            and record["token"] == token
            and record["epoch"] == int(epoch)
            and record["run_owner_epoch"] == int(owner_epoch)
        )


def test_task_execution_lease_prevents_concurrent_worker_claim():
    redis = FakeRedis()
    store = RedisTaskExecutionLeaseStore(redis)

    first = store.claim("run-1", "task-1", "worker-a", lease_seconds=10)
    second = store.claim("run-1", "task-1", "worker-b", lease_seconds=10)

    assert first is not None
    assert second is None
    assert store.get("run-1", "task-1")["worker_id"] == "worker-a"


def test_expired_task_lease_can_be_taken_over_with_incremented_fencing_epoch():
    redis = FakeRedis()
    store = RedisTaskExecutionLeaseStore(redis)
    first = store.claim("run-1", "task-1", "worker-a", lease_seconds=10)
    assert store.save_checkpoint(first, {"phase": "provider_response_received"}, 0) == 1

    redis.now += 11
    second = store.claim("run-1", "task-1", "worker-b", lease_seconds=10)

    assert second.epoch == first.epoch + 1
    assert second.checkpoint == {"phase": "provider_response_received"}
    assert second.checkpoint_version == 1
    assert store.get("run-1", "task-1")["checkpoint"] == {"phase": "provider_response_received"}
    assert store.get("run-1", "task-1")["worker_id"] == "worker-b"


def test_stale_worker_cannot_renew_checkpoint_or_complete_after_takeover():
    redis = FakeRedis()
    store = RedisTaskExecutionLeaseStore(redis)
    first = store.claim("run-1", "task-1", "worker-a", lease_seconds=5)
    redis.now += 6
    second = store.claim("run-1", "task-1", "worker-b", lease_seconds=5)

    assert store.renew(first) is False
    assert store.save_checkpoint(first, {"phase": "late"}, 0) is None
    assert store.complete(first, "result-old") is False
    assert store.complete(second, "result-new") is True
    assert store.get("run-1", "task-1")["result_ref"] == "result-new"


def test_task_checkpoint_uses_compare_and_set_version():
    redis = FakeRedis()
    store = RedisTaskExecutionLeaseStore(redis)
    lease = store.claim("run-1", "task-1", "worker-a", lease_seconds=10)

    assert store.save_checkpoint(lease, {"phase": "started"}, 0) == 1
    assert store.save_checkpoint(lease, {"phase": "stale"}, 0) is None
    assert store.save_checkpoint(lease, {"phase": "finished"}, 1) == 2
    assert store.get("run-1", "task-1")["checkpoint"] == {"phase": "finished"}


def test_task_execution_lease_cannot_be_reclaimed_after_completion():
    redis = FakeRedis()
    store = RedisTaskExecutionLeaseStore(redis)
    lease = store.claim("run-1", "task-1", "worker-a", lease_seconds=10)

    assert store.complete(lease, "result-1") is True
    redis.now += 100
    assert store.claim("run-1", "task-1", "worker-b", lease_seconds=10) is None


def test_task_execution_lease_rejects_oversized_checkpoint():
    store = RedisTaskExecutionLeaseStore(FakeRedis(), max_checkpoint_bytes=1024)
    lease = store.claim("run-1", "task-1", "worker-a", lease_seconds=10)

    with pytest.raises(ValueError, match="size limit"):
        store.save_checkpoint(lease, {"payload": "x" * 2000}, 0)


def test_task_execution_lease_validates_claim_identity_and_duration():
    store = RedisTaskExecutionLeaseStore(FakeRedis())

    with pytest.raises(ValueError):
        store.claim("run-1", "", "worker-a")

    with pytest.raises(ValueError):
        store.claim("run-1", "task-1", "worker-a", lease_seconds=4)


def test_releasing_retryable_task_allows_next_worker_to_claim_new_epoch():
    redis = FakeRedis()
    store = RedisTaskExecutionLeaseStore(redis)
    first = store.claim("run-1", "task-1", "worker-a", lease_seconds=10)

    assert store.release(first, "available", "provider_timeout") is True

    second = store.claim("run-1", "task-1", "worker-b", lease_seconds=10)

    assert second.epoch == first.epoch + 1
    assert store.get("run-1", "task-1")["status"] == "running"
    assert store.renew(first) is False


def test_uncertain_task_requires_explicit_resolution_before_reclaim():
    redis = FakeRedis()
    store = RedisTaskExecutionLeaseStore(redis)
    first = store.claim("run-1", "task-1", "worker-a", lease_seconds=10)

    assert store.release(first, "uncertain", "side_effect_uncertain") is True
    assert store.claim("run-1", "task-1", "worker-b", lease_seconds=10) is None
    assert store.resolve_uncertain("run-1", "task-1", first.epoch, "retry", expected_owner_epoch=first.run_owner_epoch, reconciliation={"source": "operator", "outcome": "not_applied", "evidence_ref": "decision-1", "decision_id": "decision-1"}, checkpoint={"phase": "reconciled_retry", "effect": "non_idempotent_write", "retry_count": 1}) is True

    second = store.claim("run-1", "task-1", "worker-b", lease_seconds=10)

    assert second.epoch == first.epoch + 1


def test_uncertain_task_can_be_resolved_as_completed_without_reexecution():
    redis = FakeRedis()
    store = RedisTaskExecutionLeaseStore(redis)
    first = store.claim("run-1", "task-1", "worker-a", lease_seconds=10)

    assert store.release(first, "uncertain", "provider_ack_lost") is True
    assert store.resolve_uncertain("run-1", "task-1", first.epoch, "completed", "result-1", expected_owner_epoch=first.run_owner_epoch, reconciliation={"source": "operator", "outcome": "completed", "evidence_ref": "decision-2", "decision_id": "decision-2"}, checkpoint={"phase": "result_persisted", "effect": "non_idempotent_write", "side_effect_state": "committed", "value": {"ok": True}}) is True
    assert store.claim("run-1", "task-1", "worker-b", lease_seconds=10) is None
    assert store.get("run-1", "task-1")["result_ref"] == "result-1"


def test_uncertain_resolution_rejects_stale_epoch():
    redis = FakeRedis()
    store = RedisTaskExecutionLeaseStore(redis)
    first = store.claim("run-1", "task-1", "worker-a", lease_seconds=10)
    store.release(first, "uncertain", "unknown_outcome")

    assert store.resolve_uncertain("run-1", "task-1", first.epoch + 1, "retry", expected_owner_epoch=first.run_owner_epoch, reconciliation={"source": "operator", "outcome": "not_applied", "evidence_ref": "decision-1", "decision_id": "decision-1"}, checkpoint={"phase": "reconciled_retry", "effect": "non_idempotent_write", "retry_count": 1}) is False
    with pytest.raises(ValueError, match="resolution is invalid"):
        store.resolve_uncertain(
            "run-1",
            "task-1",
            first.epoch,
            "invalid",
            expected_owner_epoch=first.run_owner_epoch,
            reconciliation={"source": "operator", "outcome": "not_applied", "evidence_ref": "decision-1", "decision_id": "decision-1"},
            checkpoint={"phase": "reconciled_retry"},
        )


def test_task_checkpoint_redacts_credentials_and_get_hides_lease_token():
    store = RedisTaskExecutionLeaseStore(FakeRedis())
    lease = store.claim("run-1", "task-1", "worker-a", lease_seconds=10)

    assert store.save_checkpoint(
        lease,
        {"phase": "waiting", "api_key": "secret", "nested": {"authorization": "Bearer secret"}},
        0,
    ) == 1

    record = store.get("run-1", "task-1")

    assert record["checkpoint"]["api_key"] == "[REDACTED]"
    assert record["checkpoint"]["nested"]["authorization"] == "[REDACTED]"
    assert "token" not in record


def test_task_execution_lease_renewal_extends_only_the_current_owner_lease():
    redis = FakeRedis()
    store = RedisTaskExecutionLeaseStore(redis)
    lease = store.claim("run-1", "task-1", "worker-a", lease_seconds=10)

    redis.now += 8

    assert store.renew(lease) is True
    assert store.get("run-1", "task-1")["expires_at"] == redis.now + 10
    assert store.claim("run-1", "task-1", "worker-b", lease_seconds=10) is None


def test_explicit_uncertain_retry_resets_interrupted_execution_checkpoint():
    redis = FakeRedis()
    store = RedisTaskExecutionLeaseStore(redis)
    first = store.claim("run-1", "task-1", "worker-a", lease_seconds=10)
    store.save_checkpoint(first, {"phase": "agent_execution_started"}, 0)
    store.release(first, "uncertain", "unknown_side_effect")

    assert store.resolve_uncertain("run-1", "task-1", first.epoch, "retry", expected_owner_epoch=first.run_owner_epoch, reconciliation={"source": "operator", "outcome": "not_applied", "evidence_ref": "decision-3", "decision_id": "decision-3"}, checkpoint={"phase": "reconciled_retry", "effect": "non_idempotent_write", "retry_count": 1}) is True

    second = store.claim("run-1", "task-1", "worker-b", lease_seconds=10)

    assert second.checkpoint == {
        "phase": "reconciled_retry",
        "effect": "non_idempotent_write",
        "retry_count": 1,
    }
    assert second.checkpoint_version == 2


def test_new_run_owner_epoch_can_take_over_before_old_task_lease_expires():
    redis = FakeRedis()
    store = RedisTaskExecutionLeaseStore(redis)
    old = store.claim("run-1", "task-1", "worker-a", lease_seconds=30, owner_epoch=1)

    replacement = store.claim("run-1", "task-1", "worker-b", lease_seconds=30, owner_epoch=2)

    assert replacement.epoch == old.epoch + 1
    assert replacement.run_owner_epoch == 2
    assert store.renew(old) is False
    assert store.save_checkpoint(old, {"phase": "stale"}, old.checkpoint_version) is None
    assert store.complete(old, "stale-result") is False
    assert store.release(old, "available", "stale_worker") is False
    assert store.complete(replacement, "current-result") is True


def test_task_lease_rejects_a_stale_run_owner_epoch():
    redis = FakeRedis()
    store = RedisTaskExecutionLeaseStore(redis)
    current = store.claim("run-1", "task-1", "worker-b", lease_seconds=30, owner_epoch=2)

    stale = store.claim("run-1", "task-1", "worker-a", lease_seconds=30, owner_epoch=1)

    assert stale is None
    assert store.get("run-1", "task-1")["worker_id"] == "worker-b"
    assert store.get("run-1", "task-1")["run_owner_epoch"] == 2


def test_task_execution_lease_rejects_unsupported_checkpoint_schema():
    redis = FakeRedis()
    store = RedisTaskExecutionLeaseStore(redis)
    key = store._key("run-1", "task-1")
    redis.values[key] = json.dumps({
        "run_id": "run-1",
        "task_id": "task-1",
        "schema_version": 1,
        "checkpoint_schema_version": 99,
        "checkpoint": {"phase": "future"},
    })

    with pytest.raises(ValueError, match="checkpoint schema version"):
        store.get("run-1", "task-1")


def test_uncertain_resolution_requires_auditable_evidence_and_current_run_owner():
    redis = FakeRedis()
    store = RedisTaskExecutionLeaseStore(redis)
    lease = store.claim("run-1", "task-1", "worker-a", lease_seconds=10)
    assert store.release(lease, "uncertain", "side_effect_uncertain") is True
    checkpoint = {
        "phase": "reconciled_retry",
        "effect": "non_idempotent_write",
        "retry_count": 1,
    }

    with pytest.raises(ValueError, match="evidence_ref"):
        store.resolve_uncertain(
            "run-1",
            "task-1",
            lease.epoch,
            "retry",
            expected_owner_epoch=lease.run_owner_epoch,
            reconciliation={
                "source": "operator",
                "outcome": "not_applied",
                "decision_id": "decision-1",
            },
            checkpoint=checkpoint,
        )

    assert store.resolve_uncertain(
        "run-1",
        "task-1",
        lease.epoch,
        "retry",
        expected_owner_epoch=lease.run_owner_epoch + 1,
        reconciliation={
            "source": "operator",
            "outcome": "not_applied",
            "evidence_ref": "decision-1",
            "decision_id": "decision-1",
        },
        checkpoint=checkpoint,
    ) is False
    assert store.get("run-1", "task-1")["status"] == "uncertain"


def test_uncertain_resolution_can_close_as_failed_when_provider_confirms_not_applied():
    redis = FakeRedis()
    store = RedisTaskExecutionLeaseStore(redis)
    lease = store.claim("run-1", "task-1", "worker-a", lease_seconds=10)
    assert store.release(lease, "uncertain", "side_effect_uncertain") is True

    assert store.resolve_uncertain(
        "run-1",
        "task-1",
        lease.epoch,
        "failed",
        expected_owner_epoch=lease.run_owner_epoch,
        reconciliation={
            "source": "provider",
            "outcome": "not_applied",
            "evidence_ref": "provider-operation-1",
        },
        checkpoint={
            "phase": "reconciled_failed",
            "effect": "non_idempotent_write",
            "retry_count": 1,
            "error_code": "retry_budget_exhausted",
            "side_effect_state": "not_started",
        },
    ) is True

    record = store.get("run-1", "task-1")
    assert record["status"] == "failed"
    assert record["checkpoint"]["phase"] == "reconciled_failed"


def test_legacy_v1_read_checkpoint_migrates_and_persists_replay_disposition():
    redis = FakeRedis()
    store = RedisTaskExecutionLeaseStore(redis)
    key = store._key("run-legacy", "task-legacy")
    redis.values[key] = json.dumps({
        "run_id": "run-legacy",
        "task_id": "task-legacy",
        "worker_id": "worker-old",
        "token": "old-token",
        "epoch": 1,
        "run_owner_epoch": 1,
        "schema_version": 1,
        "checkpoint_schema_version": 1,
        "status": "running",
        "expires_at": redis.now + 10,
        "checkpoint_version": 1,
        "checkpoint": {
            "phase": "tool_execution_started",
            "effect": "read",
            "tool_name": "search_records",
            "transport": "mcp",
            "tool_schema_version": "1",
            "tool_identity_fingerprint": "legacy-tool-fingerprint",
            "arguments_fingerprint": "legacy-arguments-fingerprint",
            "operation_id": "legacy-operation-1",
            "provider": "github",
            "tool_identity_schema_version": 1,
        },
    })

    record = store.get("run-legacy", "task-legacy")

    assert record["checkpoint_schema_version"] == 2
    assert record["checkpoint_migrated_from_schema_version"] == 1
    assert record["checkpoint"]["recovery_disposition"] == "replay_read"

    lease = store.claim("run-legacy", "task-legacy", "worker-new", owner_epoch=2)

    assert lease.checkpoint["recovery_disposition"] == "replay_read"
    persisted = json.loads(redis.values[key])
    assert persisted["checkpoint_schema_version"] == 2
    assert persisted["checkpoint"]["legacy_checkpoint_schema_version"] == 1


def test_legacy_v1_non_idempotent_write_checkpoint_migrates_fail_closed():
    redis = FakeRedis()
    store = RedisTaskExecutionLeaseStore(redis)
    key = store._key("run-legacy", "task-write")
    redis.values[key] = json.dumps({
        "run_id": "run-legacy",
        "task_id": "task-write",
        "worker_id": "worker-old",
        "token": "old-token",
        "epoch": 1,
        "run_owner_epoch": 1,
        "schema_version": 1,
        "checkpoint_schema_version": 1,
        "status": "running",
        "expires_at": redis.now + 10,
        "checkpoint_version": 1,
        "checkpoint": {
            "phase": "tool_execution_started",
            "effect": "non_idempotent_write",
            "tool_name": "write_record",
        },
    })

    record = store.get("run-legacy", "task-write")

    assert record["checkpoint"]["recovery_disposition"] == "fail_closed"

    lease = store.claim("run-legacy", "task-write", "worker-new", owner_epoch=2)

    assert lease.checkpoint["recovery_disposition"] == "fail_closed"
    persisted = json.loads(redis.values[key])
    assert persisted["checkpoint_schema_version"] == 2


def test_unknown_task_checkpoint_schema_version_is_rejected():
    redis = FakeRedis()
    store = RedisTaskExecutionLeaseStore(redis)
    key = store._key("run-legacy", "task-unknown")
    redis.values[key] = json.dumps({
        "run_id": "run-legacy",
        "task_id": "task-unknown",
        "schema_version": 1,
        "checkpoint_schema_version": 3,
        "status": "failed",
        "checkpoint": {"phase": "result_persisted"},
    })

    with pytest.raises(ValueError, match="unsupported task execution checkpoint schema"):
        store.get("run-legacy", "task-unknown")
