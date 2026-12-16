import asyncio

import pytest

from infrastructure.scheduling.async_scheduler import AsyncTaskScheduler


def test_background_scheduler_uses_bounded_environment_limits(monkeypatch):
    monkeypatch.setenv("MAX_BACKGROUND_TASK_CONCURRENCY", "999")
    monkeypatch.setenv("MAX_BACKGROUND_TASK_QUEUE_SIZE", "999999")

    scheduler = AsyncTaskScheduler()

    assert scheduler._max_concurrent == 128
    assert scheduler._max_queue_size == 100000


def test_background_scheduler_rejects_queue_overflow_and_counts_it():
    async def run():
        scheduler = AsyncTaskScheduler(max_concurrent=1, max_queue_size=1)
        await scheduler.submit("queued", lambda: asyncio.sleep(0))
        with pytest.raises(RuntimeError, match="background_task_queue_full"):
            await scheduler.submit("overflow", lambda: asyncio.sleep(0))
        return scheduler.stats()

    stats = asyncio.run(run())

    assert stats["queue_size"] == 1
    assert stats["rejected"] == 1


def test_background_scheduler_executes_each_queued_handler_once():
    async def run():
        scheduler = AsyncTaskScheduler(max_concurrent=3, max_queue_size=20)
        await scheduler.start()
        queues = [
            await scheduler.submit(f"task-{index}", lambda index=index: _result(index))
            for index in range(10)
        ]
        results = await asyncio.gather(*(queue.get() for queue in queues))
        await scheduler.shutdown()
        return results, scheduler.stats()

    results, stats = asyncio.run(run())

    assert results == list(range(10))
    assert stats["completed"] == 10
    assert stats["failed"] == 0


def test_graceful_background_scheduler_shutdown_drains_queued_work():
    async def run():
        scheduler = AsyncTaskScheduler(max_concurrent=1, max_queue_size=3)
        await scheduler.start()
        queues = [
            await scheduler.submit(f"task-{index}", lambda index=index: _delayed_result(index))
            for index in range(3)
        ]
        await scheduler.shutdown(graceful=True)
        return [queue.get_nowait() for queue in queues], scheduler.stats()

    results, stats = asyncio.run(run())

    assert results == [0, 1, 2]
    assert stats["completed"] == 3
    assert stats["queue_size"] == 0


async def _result(value):
    return value


async def _delayed_result(value):
    await asyncio.sleep(0.01)
    return value
