import asyncio

import pytest

from utils.scheduler import Scheduler


@pytest.mark.asyncio
async def test_handler_failure_is_delivered_to_each_request():
    async def handler(batch):
        raise RuntimeError("generation failed")

    scheduler = Scheduler(handler)
    first_id, first_queue = await scheduler.register({"prompt": "first"})
    second_id, second_queue = await scheduler.register({"prompt": "second"})
    task = asyncio.create_task(scheduler.loop())

    try:
        first_error, second_error = await asyncio.wait_for(
            asyncio.gather(first_queue.get(), second_queue.get()),
            timeout=1,
        )
        assert isinstance(first_error, RuntimeError)
        assert isinstance(second_error, RuntimeError)
        assert str(first_error) == "generation failed"
        assert str(second_error) == "generation failed"
        assert first_id not in scheduler.running
        assert second_id not in scheduler.running
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_non_dict_handler_result_is_delivered_as_failure():
    async def handler(batch):
        return None

    scheduler = Scheduler(handler)
    request_id, queue = await scheduler.register({"prompt": "test"})
    task = asyncio.create_task(scheduler.loop())

    try:
        error = await asyncio.wait_for(queue.get(), timeout=1)
        assert isinstance(error, TypeError)
        assert "must return a dict" in str(error)
        assert request_id not in scheduler.running
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


def test_scheduler_rejects_non_positive_batch_size():
    async def handler(batch):
        return {}

    with pytest.raises(ValueError, match="positive integer"):
        Scheduler(handler, max_batch=0)
