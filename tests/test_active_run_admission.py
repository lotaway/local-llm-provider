import time

import pytest

from application.runtime.active_run_admission import (
    ActiveRunLimitExceeded,
    InMemoryActiveRunAdmission,
    RedisActiveRunAdmission,
)


def test_in_memory_active_run_admission_enforces_owner_and_global_limits():
    admission = InMemoryActiveRunAdmission()
    first = admission.reserve("owner-1", 1, 2)

    with pytest.raises(ActiveRunLimitExceeded) as owner_error:
        admission.reserve("owner-1", 1, 2)

    assert owner_error.value.scope == "client"
    second = admission.reserve("owner-2", 1, 2)

    with pytest.raises(ActiveRunLimitExceeded) as global_error:
        admission.reserve("owner-3", 1, 2)

    assert global_error.value.scope == "global"
    admission.release(first)
    third = admission.reserve("owner-3", 1, 2)
    assert admission.renew(second) is True
    admission.release(third)


def test_in_memory_active_run_admission_expires_stale_leases():
    admission = InMemoryActiveRunAdmission()
    reservation = admission.reserve("owner-1", 1, 1, lease_seconds=1)
    time.sleep(1.05)

    next_reservation = admission.reserve("owner-1", 1, 1, lease_seconds=1)

    assert next_reservation.token != reservation.token
    assert admission.renew(reservation) is False


def test_redis_active_run_admission_uses_atomic_global_and_owner_sets():
    class RedisStub:
        def __init__(self):
            self.calls = []

        def eval(self, script, key_count, *values):
            self.calls.append((script, key_count, values))
            return 0 if "ZCARD" in script else 1

    redis = RedisStub()
    admission = RedisActiveRunAdmission(redis, key_prefix="test:", lease_seconds=30)
    reservation = admission.reserve("private-owner", 2, 8)

    assert admission.renew(reservation) is True
    admission.release(reservation)

    assert [call[1] for call in redis.calls] == [2, 2, 2]
    assert "private-owner" not in redis.calls[0][2][1]
    assert "{active-runs}" in redis.calls[0][2][0]
    assert "ZREMRANGEBYSCORE" in redis.calls[0][0]
    assert "ZADD" in redis.calls[0][0]
    assert "ZSCORE" in redis.calls[1][0]
    assert "ZREM" in redis.calls[2][0]


def test_redis_active_run_admission_maps_limit_errors():
    class RedisStub:
        def eval(self, script, key_count, *values):
            return 2

    admission = RedisActiveRunAdmission(RedisStub(), lease_seconds=30)

    with pytest.raises(ActiveRunLimitExceeded) as error:
        admission.reserve("owner-1", 2, 2)

    assert error.value.scope == "global"
