import asyncio
import os
from uuid import uuid4

import pytest
import redis

from application.runtime.distributed_semaphore import RedisAsyncGlobalLimiter, RedisLeaseSemaphore


pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not os.getenv("REDIS_URL", "").strip(),
        reason="REDIS_URL is required for shared global concurrency integration",
    ),
]


def test_independent_redis_clients_share_global_concurrency_capacity():
    redis_url = os.environ["REDIS_URL"]
    client_a = redis.Redis.from_url(redis_url, decode_responses=True)
    client_b = redis.Redis.from_url(redis_url, decode_responses=True)
    key = f"agent-global-concurrency-test:{uuid4().hex}"
    first = RedisAsyncGlobalLimiter(RedisLeaseSemaphore(client_a, key, 1, 30))
    second = RedisAsyncGlobalLimiter(RedisLeaseSemaphore(client_b, key, 1, 30))
    first_entered = asyncio.Event()
    release_first = asyncio.Event()
    second_waiting = asyncio.Event()
    entered = []

    async def run():
        async def first_worker():
            async with first:
                entered.append("first")
                first_entered.set()
                await release_first.wait()

        async def second_worker():
            async with second.hold(lambda: second_waiting.set()):
                entered.append("second")

        first_task = asyncio.create_task(first_worker())
        await first_entered.wait()
        second_task = asyncio.create_task(second_worker())
        await asyncio.wait_for(second_waiting.wait(), timeout=3)
        assert entered == ["first"]
        release_first.set()
        await asyncio.gather(first_task, second_task)

    try:
        asyncio.run(run())
        assert entered == ["first", "second"]
    finally:
        client_a.delete(key)
        client_a.close()
        client_b.close()
