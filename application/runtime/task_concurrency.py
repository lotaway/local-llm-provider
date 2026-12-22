import asyncio
import threading
import weakref


_guard = threading.Lock()
_semaphores = weakref.WeakKeyDictionary()


def get_global_task_semaphore(limit: int = 16) -> asyncio.Semaphore:
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 256:
        raise ValueError("global task concurrency limit must be between 1 and 256")
    loop = asyncio.get_running_loop()
    with _guard:
        semaphore = _semaphores.get(loop)
        if semaphore is None:
            semaphore = asyncio.Semaphore(limit)
            _semaphores[loop] = semaphore
        return semaphore
