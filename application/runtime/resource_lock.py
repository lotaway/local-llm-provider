import asyncio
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


_GLOBAL_RESOURCE_LOCK_MANAGER = ResourceLockManager()


def get_global_resource_lock_manager():
    return _GLOBAL_RESOURCE_LOCK_MANAGER
