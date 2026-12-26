from __future__ import annotations

import asyncio
import contextvars
import os
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any


_ACQUIRE_SCRIPT = """
local redis_time = redis.call("TIME")
local now = tonumber(redis_time[1]) + tonumber(redis_time[2]) / 1000000
local limit = tonumber(ARGV[1])
local lease_until = now + tonumber(ARGV[2])
redis.call("ZREMRANGEBYSCORE", KEYS[1], "-inf", now)
if redis.call("ZCARD", KEYS[1]) >= limit then
    return 0
end
redis.call("ZADD", KEYS[1], lease_until, ARGV[3])
return 1
"""

_RENEW_SCRIPT = """
local score = redis.call("ZSCORE", KEYS[1], ARGV[1])
if not score then
    return 0
end
local redis_time = redis.call("TIME")
local now = tonumber(redis_time[1]) + tonumber(redis_time[2]) / 1000000
redis.call("ZADD", KEYS[1], now + tonumber(ARGV[2]), ARGV[1])
return 1
"""

_RELEASE_SCRIPT = """
return redis.call("ZREM", KEYS[1], ARGV[1])
"""


class RedisLeaseSemaphore:
    def __init__(self, client: Any, key: str, limit: int, lease_seconds: int = 300):
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("distributed semaphore limit must be positive")
        if isinstance(lease_seconds, bool) or not isinstance(lease_seconds, int) or lease_seconds < 10:
            raise ValueError("distributed semaphore lease must be at least 10 seconds")
        self.client = client
        self.key = key
        self.limit = limit
        self.lease_seconds = lease_seconds

    def acquire(self, token: str) -> bool:
        return bool(self.client.eval(
            _ACQUIRE_SCRIPT,
            1,
            self.key,
            self.limit,
            self.lease_seconds,
            token,
        ))

    def renew(self, token: str) -> bool:
        return bool(self.client.eval(
            _RENEW_SCRIPT,
            1,
            self.key,
            token,
            self.lease_seconds,
        ))

    def release(self, token: str) -> bool:
        return bool(self.client.eval(_RELEASE_SCRIPT, 1, self.key, token))


class RedisAsyncGlobalLimiter:
    def __init__(self, semaphore: RedisLeaseSemaphore, poll_interval: float = 0.02):
        self.semaphore = semaphore
        self.poll_interval = poll_interval
        self._state = contextvars.ContextVar(f"redis_global_limiter_{id(self)}", default=None)

    async def acquire_with_wait(self, on_wait=None):
        token = uuid.uuid4().hex
        waiting_since = None
        while True:
            acquire_task = asyncio.create_task(asyncio.to_thread(self.semaphore.acquire, token))
            try:
                acquired = await asyncio.shield(acquire_task)
            except asyncio.CancelledError:
                try:
                    if await acquire_task:
                        await asyncio.to_thread(self.semaphore.release, token)
                finally:
                    raise
            if acquired:
                break
            if waiting_since is None:
                waiting_since = time.perf_counter()
                if callable(on_wait):
                    result = on_wait()
                    if asyncio.iscoroutine(result):
                        await result
            await asyncio.sleep(self.poll_interval)
        owner = asyncio.current_task()
        heartbeat = asyncio.create_task(self._renew(token, owner))
        self._state.set((self._state.get() or ()) + ((token, heartbeat),))
        return (time.perf_counter() - waiting_since) * 1000 if waiting_since is not None else 0.0

    async def release_acquired(self):
        state = self._state.get() or ()
        if not state:
            return
        token, heartbeat = state[-1]
        self._state.set(state[:-1])
        heartbeat.cancel()
        await asyncio.gather(heartbeat, return_exceptions=True)
        await asyncio.to_thread(self.semaphore.release, token)

    @asynccontextmanager
    async def hold(self, on_wait=None, on_acquired=None):
        wait_ms = await self.acquire_with_wait(on_wait)
        try:
            if wait_ms > 0 and callable(on_acquired):
                result = on_acquired(wait_ms)
                if asyncio.iscoroutine(result):
                    await result
            yield self
        finally:
            await self.release_acquired()

    async def __aenter__(self):
        await self.acquire_with_wait()
        return self

    async def __aexit__(self, exc_type, exc_value, traceback):
        await self.release_acquired()

    async def _renew(self, token: str, owner: asyncio.Task | None):
        interval = max(1.0, self.semaphore.lease_seconds / 3)
        while True:
            await asyncio.sleep(interval)
            try:
                renewed = await asyncio.to_thread(self.semaphore.renew, token)
            except Exception:
                renewed = False
            if not renewed:
                if owner is not None and not owner.done():
                    owner.cancel()
                return


_REDIS_CLIENT = None
_REDIS_LIMITERS = {}


def get_redis_global_limiter(scope: str, limit: int) -> RedisAsyncGlobalLimiter:
    global _REDIS_CLIENT
    if not scope or not scope.replace("_", "").isalnum():
        raise ValueError("distributed concurrency scope is invalid")
    if scope in _REDIS_LIMITERS:
        limiter = _REDIS_LIMITERS[scope]
        if limiter.semaphore.limit != limit:
            raise RuntimeError("Redis global concurrency limit changed after limiter initialization")
        return limiter
    import redis

    if _REDIS_CLIENT is None:
        redis_url = os.getenv("REDIS_URL", "").strip()
        if not redis_url:
            raise RuntimeError("REDIS_URL is required for Redis global concurrency")
        _REDIS_CLIENT = redis.Redis.from_url(
            redis_url,
            decode_responses=True,
            socket_connect_timeout=2,
            socket_timeout=2,
        )
        _REDIS_CLIENT.ping()
    prefix = os.getenv("GLOBAL_CONCURRENCY_REDIS_PREFIX", "agent_global_concurrency:").strip()
    try:
        lease_seconds = int(os.getenv("GLOBAL_CONCURRENCY_LEASE_SECONDS", "300"))
    except (TypeError, ValueError):
        lease_seconds = 300
    lease_seconds = min(max(lease_seconds, 10), 86400)
    semaphore = RedisLeaseSemaphore(
        _REDIS_CLIENT,
        f"{prefix.rstrip(':') or 'agent_global_concurrency'}:{scope}",
        limit,
        lease_seconds,
    )
    limiter = RedisAsyncGlobalLimiter(semaphore)
    _REDIS_LIMITERS[scope] = limiter
    return limiter
