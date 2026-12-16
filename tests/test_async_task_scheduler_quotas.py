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
