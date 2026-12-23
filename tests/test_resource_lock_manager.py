import asyncio

import pytest

from application.runtime.resource_lock import ResourceLockManager


def test_resource_lock_is_released_after_agent_failure():
    async def run():
        manager = ResourceLockManager()

        with pytest.raises(RuntimeError, match="provider disconnected"):
            async with manager.acquire("mcp:search"):
                raise RuntimeError("provider disconnected")

        assert manager.available("mcp:search")

        async with manager.acquire("mcp:search"):
            assert not manager.available("mcp:search")

        assert manager.available("mcp:search")

    asyncio.run(run())


def test_resource_lock_is_released_after_task_cancellation():
    async def run():
        manager = ResourceLockManager()
        acquired = asyncio.Event()

        async def owner():
            async with manager.acquire("skill:writer"):
                acquired.set()
                await asyncio.Future()

        task = asyncio.create_task(owner())
        await acquired.wait()
        task.cancel()

        with pytest.raises(asyncio.CancelledError):
            await task

        assert manager.available("skill:writer")

        async with manager.acquire("skill:writer"):
            assert not manager.available("skill:writer")

        assert manager.available("skill:writer")

    asyncio.run(run())
