from __future__ import annotations

import hashlib
import os
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Any


class ActiveRunLimitExceeded(RuntimeError):
    def __init__(self, scope: str):
        self.scope = scope
        super().__init__(f"active_run_{scope}_limit_exceeded")


@dataclass(frozen=True)
class ActiveRunReservation:
    owner_id: str
    token: str
    expires_at: float
    lease_seconds: int
    owner_key: str | None = None
    global_key: str | None = None


class InMemoryActiveRunAdmission:
    def __init__(self):
        self._reservations: dict[str, tuple[str, float]] = {}
        self._lock = threading.RLock()

    def reserve(
        self,
        owner_id: str,
        max_per_owner: int,
        max_global: int,
        lease_seconds: int = 300,
    ) -> ActiveRunReservation:
        now = time.time()
        token = uuid.uuid4().hex
        with self._lock:
            self._prune(now)
            owner_count = sum(1 for owner, _ in self._reservations.values() if owner == owner_id)
            if owner_count >= max_per_owner:
                raise ActiveRunLimitExceeded("client")
            if len(self._reservations) >= max_global:
                raise ActiveRunLimitExceeded("global")
            expires_at = now + lease_seconds
            self._reservations[token] = (owner_id, expires_at)
        return ActiveRunReservation(owner_id, token, expires_at, lease_seconds)

    def renew(self, reservation: ActiveRunReservation) -> bool:
        now = time.time()
        with self._lock:
            self._prune(now)
            current = self._reservations.get(reservation.token)
            if current is None or current[0] != reservation.owner_id:
                return False
            expires_at = now + reservation.lease_seconds
            self._reservations[reservation.token] = (reservation.owner_id, expires_at)
        return True

    def release(self, reservation: ActiveRunReservation) -> None:
        with self._lock:
            current = self._reservations.get(reservation.token)
            if current is not None and current[0] == reservation.owner_id:
                self._reservations.pop(reservation.token, None)

    def _prune(self, now: float) -> None:
        expired = [token for token, (_, expires_at) in self._reservations.items() if expires_at <= now]
        for token in expired:
            self._reservations.pop(token, None)


_RESERVE_SCRIPT = """
local global_key = KEYS[1]
local owner_key = KEYS[2]
local now = tonumber(ARGV[1])
local expires_at = tonumber(ARGV[2])
local owner_limit = tonumber(ARGV[3])
local global_limit = tonumber(ARGV[4])
local token = ARGV[5]
redis.call("ZREMRANGEBYSCORE", global_key, "-inf", now)
redis.call("ZREMRANGEBYSCORE", owner_key, "-inf", now)
if redis.call("ZCARD", owner_key) >= owner_limit then
    return 1
end
if redis.call("ZCARD", global_key) >= global_limit then
    return 2
end
redis.call("ZADD", global_key, expires_at, token)
redis.call("ZADD", owner_key, expires_at, token)
local ttl = math.max(1, math.ceil((expires_at - now) * 2 / 1000))
redis.call("PEXPIRE", global_key, ttl * 1000)
redis.call("PEXPIRE", owner_key, ttl * 1000)
return 0
"""
_RENEW_SCRIPT = """
local global_key = KEYS[1]
local owner_key = KEYS[2]
local token = ARGV[1]
local expires_at = tonumber(ARGV[2])
local ttl = tonumber(ARGV[3])
if not redis.call("ZSCORE", global_key, token) or not redis.call("ZSCORE", owner_key, token) then
    return 0
end
redis.call("ZADD", global_key, "XX", expires_at, token)
redis.call("ZADD", owner_key, "XX", expires_at, token)
redis.call("PEXPIRE", global_key, ttl)
redis.call("PEXPIRE", owner_key, ttl)
return 1
"""
_RELEASE_SCRIPT = """
redis.call("ZREM", KEYS[1], ARGV[1])
redis.call("ZREM", KEYS[2], ARGV[1])
return 1
"""


class RedisActiveRunAdmission:
    def __init__(self, client: Any, key_prefix: str = "agent_active_run:", lease_seconds: int = 300):
        if lease_seconds < 10:
            raise ValueError("lease_seconds must be at least 10")
        self.client = client
        self.key_prefix = key_prefix
        self.lease_seconds = lease_seconds

    def reserve(
        self,
        owner_id: str,
        max_per_owner: int,
        max_global: int,
        lease_seconds: int | None = None,
    ) -> ActiveRunReservation:
        lease = lease_seconds or self.lease_seconds
        if lease < 10:
            raise ValueError("lease_seconds must be at least 10")
        now = int(time.time() * 1000)
        expires_at = now + lease * 1000
        token = uuid.uuid4().hex
        global_key, owner_key = self._keys(owner_id)
        result = int(self.client.eval(
            _RESERVE_SCRIPT,
            2,
            global_key,
            owner_key,
            now,
            expires_at,
            max_per_owner,
            max_global,
            token,
        ))
        if result == 1:
            raise ActiveRunLimitExceeded("client")
        if result == 2:
            raise ActiveRunLimitExceeded("global")
        if result != 0:
            raise RuntimeError("active Run admission returned an invalid result")
        return ActiveRunReservation(
            owner_id,
            token,
            expires_at / 1000,
            lease,
            owner_key,
            global_key,
        )

    def renew(self, reservation: ActiveRunReservation) -> bool:
        now = int(time.time() * 1000)
        expires_at = now + reservation.lease_seconds * 1000
        ttl = reservation.lease_seconds * 2000
        result = self.client.eval(
            _RENEW_SCRIPT,
            2,
            reservation.global_key,
            reservation.owner_key,
            reservation.token,
            expires_at,
            ttl,
        )
        return bool(result)

    def release(self, reservation: ActiveRunReservation) -> None:
        self.client.eval(
            _RELEASE_SCRIPT,
            2,
            reservation.global_key,
            reservation.owner_key,
            reservation.token,
        )

    def _keys(self, owner_id: str) -> tuple[str, str]:
        digest = hashlib.sha256(owner_id.encode("utf-8")).hexdigest()
        return (
            f"{self.key_prefix}{{active-runs}}:global",
            f"{self.key_prefix}{{active-runs}}:owner:{digest}",
        )


_MEMORY_ADMISSION = InMemoryActiveRunAdmission()
_REDIS_ADMISSION = None


def get_active_run_admission():
    global _REDIS_ADMISSION
    backend = os.getenv("RUN_ADMISSION_BACKEND", "memory").strip().lower()
    if backend == "memory":
        return _MEMORY_ADMISSION
    if backend != "redis":
        raise ValueError("RUN_ADMISSION_BACKEND must be memory or redis")
    if _REDIS_ADMISSION is not None:
        return _REDIS_ADMISSION
    redis_url = os.getenv("REDIS_URL", "").strip()
    if not redis_url:
        raise RuntimeError("REDIS_URL is required when RUN_ADMISSION_BACKEND=redis")
    import redis

    client = redis.Redis.from_url(
        redis_url,
        decode_responses=True,
        socket_connect_timeout=2,
        socket_timeout=2,
    )
    client.ping()
    prefix = os.getenv("RUN_ADMISSION_REDIS_PREFIX", "agent_active_run:").strip()
    try:
        lease_seconds = int(os.getenv("ACTIVE_RUN_LEASE_SECONDS", "300"))
    except (TypeError, ValueError):
        lease_seconds = 300
    lease_seconds = min(max(lease_seconds, 10), 86400)
    _REDIS_ADMISSION = RedisActiveRunAdmission(
        client,
        key_prefix=prefix or "agent_active_run:",
        lease_seconds=lease_seconds,
    )
    return _REDIS_ADMISSION
