import asyncio
import hashlib
import logging
import os
import uuid
from contextlib import asynccontextmanager
from threading import Lock


logger = logging.getLogger(__name__)
_ACQUIRE_SCRIPT = """
if redis.call("SET", KEYS[1], ARGV[1], "NX", "PX", ARGV[2]) then
    return redis.call("INCR", KEYS[2])
end
return false
"""
_RENEW_SCRIPT = """
if redis.call("GET", KEYS[1]) == ARGV[1] then
    return redis.call("PEXPIRE", KEYS[1], ARGV[2])
end
return 0
"""
_RELEASE_SCRIPT = """
if redis.call("GET", KEYS[1]) == ARGV[1] then
    return redis.call("DEL", KEYS[1])
end
return 0
"""


class ResourceLockTimeout(TimeoutError):
    pass


class ResourceLockBackendUnavailableError(RuntimeError):
    pass


class ResourceLockManager:
    def __init__(self):
        self._locks = {}
        self._guard = Lock()

    def available(self, resource_key: str) -> bool:
        with self._guard:
            entry = self._locks.get(resource_key)
            return entry is None or not entry[0].locked()

    @asynccontextmanager
    async def acquire(self, resource_key: str):
        lock, entry = self._retain(resource_key)
        try:
            async with lock:
                yield None
        finally:
            self._release(resource_key, entry)

    def _retain(self, key):
        with self._guard:
            entry = self._locks.setdefault(key, [asyncio.Lock(), 0])
            entry[1] += 1
            return entry[0], entry

    def _release(self, key, entry):
        with self._guard:
            entry[1] -= 1
            if entry[1] == 0:
                self._locks.pop(key, None)


class RedisResourceLockManager:
    def __init__(
        self,
        client,
        lease_seconds: float = 30,
        blocking_timeout: float = 10,
        retry_interval: float = 0.05,
        key_prefix: str = "agent_resource_lock:",
    ):
        if lease_seconds < 0.3:
            raise ValueError("lease_seconds must be at least 0.3")
        if blocking_timeout < 0:
            raise ValueError("blocking_timeout must be non-negative")
        if retry_interval <= 0:
            raise ValueError("retry_interval must be positive")
        self.client = client
        self.lease_seconds = float(lease_seconds)
        self.blocking_timeout = float(blocking_timeout)
        self.retry_interval = float(retry_interval)
        self.key_prefix = key_prefix

    def available(self, resource_key: str) -> bool:
        lock_key, _ = self._keys(resource_key)
        try:
            return not bool(self.client.exists(lock_key))
        except Exception:
            logger.exception("Failed to inspect Redis resource lock")
            return False

    @asynccontextmanager
    async def acquire(
        self,
        resource_key: str,
        blocking_timeout: float | None = None,
    ):
        lock_key, fence_key = self._keys(resource_key)
        token = uuid.uuid4().hex
        lease_ms = int(self.lease_seconds * 1000)
        timeout = self.blocking_timeout if blocking_timeout is None else max(0, float(blocking_timeout))
        deadline = asyncio.get_running_loop().time() + timeout
        owner_task = asyncio.current_task()
        fencing_token = None
        while fencing_token is None:
            try:
                fencing_token = await asyncio.to_thread(
                    self.client.eval,
                    _ACQUIRE_SCRIPT,
                    2,
                    lock_key,
                    fence_key,
                    token,
                    lease_ms,
                )
            except Exception as error:
                raise ResourceLockBackendUnavailableError("Redis resource lock acquisition failed") from error
            if fencing_token is not None:
                break
            if asyncio.get_running_loop().time() >= deadline:
                raise ResourceLockTimeout(f"Timed out waiting for resource lock: {resource_key}")
            await asyncio.sleep(self.retry_interval)
        renew_task = asyncio.create_task(
            self._renew(lock_key, token, lease_ms, owner_task)
        )
        try:
            yield int(fencing_token)
        finally:
            renew_task.cancel()
            try:
                await renew_task
            except asyncio.CancelledError:
                pass
            except Exception:
                logger.exception("Redis resource lock renewal stopped")
            try:
                await asyncio.to_thread(
                    self.client.eval,
                    _RELEASE_SCRIPT,
                    1,
                    lock_key,
                    token,
                )
            except Exception:
                logger.exception("Failed to release Redis resource lock")

    async def _renew(self, lock_key, token, lease_ms, owner_task):
        interval = self.lease_seconds / 3
        while True:
            await asyncio.sleep(interval)
            try:
                renewed = await asyncio.to_thread(
                    self.client.eval,
                    _RENEW_SCRIPT,
                    1,
                    lock_key,
                    token,
                    lease_ms,
                )
            except Exception as error:
                owner_task.cancel()
                raise ResourceLockBackendUnavailableError("Redis resource lock renewal failed") from error
            if not renewed:
                owner_task.cancel()
                raise ResourceLockBackendUnavailableError("Redis resource lock lease was lost")

    def _keys(self, resource_key: str):
        digest = hashlib.sha256(str(resource_key).encode("utf-8")).hexdigest()
        prefix = self.key_prefix.rstrip(":")
        return (
            f"{prefix}:{{{digest}}}:lock",
            f"{prefix}:{{{digest}}}:fence",
        )


_RESOURCE_LOCK_MANAGERS = {}
_RESOURCE_LOCK_MANAGERS_GUARD = Lock()


def get_global_resource_lock_manager():
    backend = os.getenv("RESOURCE_LOCK_BACKEND", "memory").strip().lower()
    if backend == "memory":
        cache_key = ("memory",)
        with _RESOURCE_LOCK_MANAGERS_GUARD:
            manager = _RESOURCE_LOCK_MANAGERS.get(cache_key)
            if manager is None:
                manager = ResourceLockManager()
                _RESOURCE_LOCK_MANAGERS[cache_key] = manager
            return manager
    if backend != "redis":
        raise ValueError("RESOURCE_LOCK_BACKEND must be memory or redis")
    from application.runtime.quota_ledger import RedisQuotaLedger, get_quota_ledger

    ledger = get_quota_ledger()
    if not isinstance(ledger, RedisQuotaLedger):
        raise RuntimeError("RUN_QUOTA_BACKEND=redis is required for shared Redis resource locks")
    lease_seconds = float(os.getenv("RESOURCE_LOCK_LEASE_SECONDS", "30"))
    wait_seconds = float(os.getenv("RESOURCE_LOCK_WAIT_SECONDS", "10"))
    prefix = os.getenv("RESOURCE_LOCK_REDIS_PREFIX", "agent_resource_lock:")
    cache_key = ("redis", id(ledger.client), lease_seconds, wait_seconds, prefix)
    with _RESOURCE_LOCK_MANAGERS_GUARD:
        return _RESOURCE_LOCK_MANAGERS.setdefault(
            cache_key,
            RedisResourceLockManager(
                ledger.client,
                lease_seconds=lease_seconds,
                blocking_timeout=wait_seconds,
                key_prefix=prefix,
            ),
        )
