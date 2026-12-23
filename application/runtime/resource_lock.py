import asyncio
import hashlib
import os
import uuid
from contextlib import asynccontextmanager
from threading import Lock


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
                yield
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
_VALIDATE_FENCE_SCRIPT = """
if redis.call("EXISTS", KEYS[1]) == 0 then
    return 0
end
local current = redis.call("GET", KEYS[2])
if current and tonumber(current) == tonumber(ARGV[1]) then
    return 1
end
return 0
"""


class RedisLeaseResourceLockManager:
    def __init__(
        self,
        client,
        key_prefix="agent_resource_lock:",
        lease_seconds=120,
        wait_timeout_seconds=300,
        poll_interval_seconds=0.05,
    ):
        if lease_seconds < 3:
            raise ValueError("lease_seconds must be at least 3")
        if wait_timeout_seconds <= 0 or poll_interval_seconds <= 0:
            raise ValueError("lock wait and polling intervals must be positive")
        self.client = client
        self.key_prefix = key_prefix
        self.lease_ms = int(lease_seconds * 1000)
        self.wait_timeout_seconds = wait_timeout_seconds
        self.poll_interval_seconds = poll_interval_seconds

    def available(self, resource_key: str) -> bool:
        lock_key, _ = self._keys(resource_key)
        return not bool(self.client.exists(lock_key))

    @asynccontextmanager
    async def acquire(self, resource_key: str):
        lock_key, fence_key = self._keys(resource_key)
        token = uuid.uuid4().hex
        deadline = asyncio.get_running_loop().time() + self.wait_timeout_seconds
        while True:
            acquired = await asyncio.to_thread(
                self.client.set,
                lock_key,
                token,
                nx=True,
                px=self.lease_ms,
            )
            if acquired:
                break
            if asyncio.get_running_loop().time() >= deadline:
                raise TimeoutError("Timed out waiting for distributed resource lock")
            await asyncio.sleep(self.poll_interval_seconds)

        try:
            fencing_token = await asyncio.to_thread(self.client.incr, fence_key)
        except BaseException:
            await asyncio.to_thread(self.client.eval, _RELEASE_SCRIPT, 1, lock_key, token)
            raise

        lost = asyncio.Event()
        owner_task = asyncio.current_task()

        async def renew():
            interval = max(1, self.lease_ms / 3000)
            while True:
                await asyncio.sleep(interval)
                try:
                    renewed = await asyncio.to_thread(
                        self.client.eval,
                        _RENEW_SCRIPT,
                        1,
                        lock_key,
                        token,
                        self.lease_ms,
                    )
                except Exception:
                    renewed = 0
                if not renewed:
                    lost.set()
                    if owner_task is not None:
                        owner_task.cancel()
                    return

        heartbeat = asyncio.create_task(renew())
        try:
            yield fencing_token
            if lost.is_set():
                raise RuntimeError("Distributed resource lock lease was lost")
        finally:
            heartbeat.cancel()
            try:
                await heartbeat
            except asyncio.CancelledError:
                pass
            await asyncio.to_thread(self.client.eval, _RELEASE_SCRIPT, 1, lock_key, token)

    def validate_fencing_token(self, resource_key: str, fencing_token: int) -> bool:
        if isinstance(fencing_token, bool) or not isinstance(fencing_token, int) or fencing_token < 1:
            return False
        lock_key, fence_key = self._keys(resource_key)
        return bool(self.client.eval(
            _VALIDATE_FENCE_SCRIPT,
            2,
            lock_key,
            fence_key,
            fencing_token,
        ))

    def _keys(self, resource_key):
        digest = hashlib.sha256(str(resource_key).encode("utf-8")).hexdigest()
        tag = "{" + digest + "}"
        return (
            f"{self.key_prefix}{tag}:lock",
            f"{self.key_prefix}{tag}:fence",
        )


_MEMORY_RESOURCE_LOCK_MANAGER = ResourceLockManager()
_REDIS_RESOURCE_LOCK_MANAGER = None


def get_global_resource_lock_manager():
    global _REDIS_RESOURCE_LOCK_MANAGER
    backend = os.getenv("RESOURCE_LOCK_BACKEND", "memory").strip().lower()
    if backend == "memory":
        return _MEMORY_RESOURCE_LOCK_MANAGER
    if backend != "redis":
        raise ValueError("RESOURCE_LOCK_BACKEND must be memory or redis")
    if _REDIS_RESOURCE_LOCK_MANAGER is not None:
        return _REDIS_RESOURCE_LOCK_MANAGER
    redis_url = os.getenv("REDIS_URL", "").strip()
    if not redis_url:
        raise RuntimeError("REDIS_URL is required when RESOURCE_LOCK_BACKEND=redis")
    import redis

    client = redis.Redis.from_url(
        redis_url,
        decode_responses=True,
        socket_connect_timeout=2,
        socket_timeout=2,
    )
    client.ping()
    lease_seconds = _bounded_env_float("RESOURCE_LOCK_LEASE_SECONDS", 120, 3600)
    wait_timeout = _bounded_env_float("RESOURCE_LOCK_WAIT_TIMEOUT_SECONDS", 300, 3600)
    prefix = os.getenv("RESOURCE_LOCK_REDIS_PREFIX", "agent_resource_lock:").strip()
    _REDIS_RESOURCE_LOCK_MANAGER = RedisLeaseResourceLockManager(
        client,
        key_prefix=prefix or "agent_resource_lock:",
        lease_seconds=lease_seconds,
        wait_timeout_seconds=wait_timeout,
    )
    return _REDIS_RESOURCE_LOCK_MANAGER


def _bounded_env_float(name, default, maximum):
    try:
        value = float(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        value = float(default)
    if not 0 < value <= maximum:
        value = float(default)
    return value


class ValidatedResourceLockContext:
    def __init__(self, manager, resource_key: str):
        self.manager = manager
        self.resource_key = resource_key
        self.context = None

    async def __aenter__(self):
        self.context = self.manager.acquire(self.resource_key)
        fencing_token = await self.context.__aenter__()
        if fencing_token is not None:
            validator = getattr(self.manager, "validate_fencing_token", None)
            if not callable(validator) or not await asyncio.to_thread(
                validator, self.resource_key, fencing_token
            ):
                await self.context.__aexit__(RuntimeError, RuntimeError("Resource fencing token is stale"), None)
                raise RuntimeError("Resource fencing token is stale or unsupported")
        return fencing_token

    async def __aexit__(self, exc_type, exc_value, traceback):
        if self.context is None:
            return
        return await self.context.__aexit__(exc_type, exc_value, traceback)
