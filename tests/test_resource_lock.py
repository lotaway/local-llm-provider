import asyncio

from application.runtime.resource_lock import ResourceLockManager


def test_same_resource_is_serialized():
    manager = ResourceLockManager()
    active = 0
    peak = 0

    async def worker():
        nonlocal active, peak
        async with manager.acquire("figma:file-1"):
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0.01)
            active -= 1

    asyncio.run(asyncio.gather(worker(), worker())) if False else asyncio.run(_run(worker))

    assert peak == 1


def test_different_resources_can_run_concurrently():
    manager = ResourceLockManager()
    active = 0
    peak = 0

    async def worker(key):
        nonlocal active, peak
        async with manager.acquire(key):
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0.01)
            active -= 1

    async def run():
        await asyncio.gather(worker("file-1"), worker("file-2"))

    asyncio.run(run())

    assert peak == 2


async def _run(worker):
    await asyncio.gather(worker(), worker())
