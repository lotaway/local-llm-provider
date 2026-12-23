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


def test_redis_active_run_admission_shares_owner_and_global_limits_across_instances():
    class SharedRedis:
        def __init__(self):
            self.zsets = {}

        def eval(self, script, key_count, *args):
            global_key, owner_key, *values = args
            global_set = self.zsets.setdefault(global_key, {})
            owner_set = self.zsets.setdefault(owner_key, {})
            if "ZREMRANGEBYSCORE" in script:
                now, expires_at, owner_limit, global_limit, token = values
                global_set = {member: score for member, score in global_set.items() if score > float(now)}
                owner_set = {member: score for member, score in owner_set.items() if score > float(now)}
                self.zsets[global_key] = global_set
                self.zsets[owner_key] = owner_set
                if len(owner_set) >= int(owner_limit):
                    return 1
                if len(global_set) >= int(global_limit):
                    return 2
                global_set[token] = float(expires_at)
                owner_set[token] = float(expires_at)
                return 0
            if "ZSCORE" in script:
                token, expires_at, ttl = values
                if token not in global_set or token not in owner_set:
                    return 0
                global_set[token] = float(expires_at)
                owner_set[token] = float(expires_at)
                return 1
            token = values[0]
            global_set.pop(token, None)
            owner_set.pop(token, None)
            return 1

    redis = SharedRedis()
    first = RedisActiveRunAdmission(redis, lease_seconds=30)
    second = RedisActiveRunAdmission(redis, lease_seconds=30)

    first_reservation = first.reserve("owner-1", 1, 2)
    with pytest.raises(ActiveRunLimitExceeded) as owner_error:
        second.reserve("owner-1", 1, 2)
    assert owner_error.value.scope == "client"
    second_reservation = second.reserve("owner-2", 1, 2)

    with pytest.raises(ActiveRunLimitExceeded) as error:
        first.reserve("owner-3", 1, 2)

    assert error.value.scope == "global"
    assert second.renew(second_reservation)
    first.release(first_reservation)
    third_reservation = second.reserve("owner-3", 1, 2)

    assert third_reservation.owner_id == "owner-3"
