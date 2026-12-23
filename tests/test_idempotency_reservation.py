import json

from application.runtime.idempotency_reservation import RedisIdempotencyReservations


class FakeRedis:
    def __init__(self):
        self.values = {}

    def eval(self, script, numkeys, key, *args):
        current = self.values.get(key)
        existing = json.loads(current) if current is not None else None
        if "existing.fingerprint ~= fingerprint" in script:
            fingerprint, token, ttl = args
            if existing:
                if existing["fingerprint"] != fingerprint:
                    return [-1, existing.get("run_id", "")]
                if existing.get("run_id"):
                    return [0, existing["run_id"]]
                return [1, ""]
            self.values[key] = json.dumps({
                "fingerprint": fingerprint,
                "token": token,
                "run_id": "",
            })
            return [2, ""]
        if "existing.run_id = ARGV[3]" in script:
            token, fingerprint, run_id = args
            if not existing or existing["token"] != token or existing["fingerprint"] != fingerprint:
                return 0
            existing["run_id"] = run_id
            self.values[key] = json.dumps(existing)
            return 1
        if "existing.token ~= ARGV[1]" in script:
            token = args[0]
            if not existing or existing["token"] != token or existing.get("run_id"):
                return 0
            self.values.pop(key)
            return 1
        fingerprint = args[0]
        if not existing:
            return [0, "", ""]
        if existing["fingerprint"] != fingerprint:
            return [-1, existing.get("run_id", ""), ""]
        if existing.get("run_id"):
            return [1, existing["run_id"], ""]
        return [2, "", ""]


def test_reservation_is_acquired_and_committed_to_run_id():
    manager = RedisIdempotencyReservations(FakeRedis())

    result = manager.reserve("owner-1", "session-1", "request-1", "fingerprint-1")

    assert result.status == "acquired"
    assert result.reservation is not None
    assert manager.commit(result.reservation, "run-1")
    assert manager.lookup("owner-1", "session-1", "request-1", "fingerprint-1").run_id == "run-1"


def test_same_idempotency_key_with_different_fingerprint_conflicts():
    manager = RedisIdempotencyReservations(FakeRedis())
    reservation = manager.reserve("owner-1", "session-1", "request-1", "fingerprint-1").reservation

    result = manager.reserve("owner-1", "session-1", "request-1", "fingerprint-2")

    assert reservation is not None
    assert result.status == "conflict"


def test_duplicate_pending_reservation_does_not_create_second_owner():
    manager = RedisIdempotencyReservations(FakeRedis())
    first = manager.reserve("owner-1", "session-1", "request-1", "fingerprint-1")
    second = manager.reserve("owner-1", "session-1", "request-1", "fingerprint-1")

    assert first.status == "acquired"
    assert second.status == "in_progress"
    assert second.reservation is None


def test_release_only_removes_uncommitted_reservation_owned_by_token():
    manager = RedisIdempotencyReservations(FakeRedis())
    first = manager.reserve("owner-1", "session-1", "request-1", "fingerprint-1")
    assert first.reservation is not None

    assert manager.release(first.reservation)
    assert manager.reserve("owner-1", "session-1", "request-1", "fingerprint-1").status == "acquired"


def test_committed_reservation_cannot_be_released():
    manager = RedisIdempotencyReservations(FakeRedis())
    result = manager.reserve("owner-1", "session-1", "request-1", "fingerprint-1")
    assert result.reservation is not None
    assert manager.commit(result.reservation, "run-1")

    assert not manager.release(result.reservation)
    assert manager.reserve("owner-1", "session-1", "request-1", "fingerprint-1").run_id == "run-1"


def test_lookup_distinguishes_missing_reservation_from_in_progress():
    manager = RedisIdempotencyReservations(FakeRedis())

    result = manager.lookup("owner-1", "session-1", "request-1", "fingerprint-1")

    assert result.status == "missing"
