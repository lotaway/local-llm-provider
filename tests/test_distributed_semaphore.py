import asyncio
import time

from application.runtime.distributed_semaphore import RedisAsyncGlobalLimiter, RedisLeaseSemaphore


class FakeRedis:
    def __init__(self):
        self.values = {}

    def eval(self, script, numkeys, key, *args):
        if "ZREMRANGEBYSCORE" in script:
            limit, lease_seconds, token = args
            now = time.time()
            current = self.values.setdefault(key, {})
            current = {member: score for member, score in current.items() if score > now}
            self.values[key] = current
            if len(current) >= int(limit):
                return 0
            current[token] = now + float(lease_seconds)
            return 1
        if "ZSCORE" in script:
            token, lease_seconds = args
            current = self.values.get(key, {})
            if token not in current:
                return 0
            current[token] = time.time() + float(lease_seconds)
            return 1
        token = args[0]
        current = self.values.get(key, {})
        return int(current.pop(token, None) is not None)


def test_distributed_semaphore_enforces_shared_capacity():
    client = FakeRedis()
    first = RedisLeaseSemaphore(client, "global:task", 1, 30)
    second = RedisLeaseSemaphore(client, "global:task", 1, 30)

    assert first.acquire("run-a")
    assert not second.acquire("run-b")
    assert first.release("run-a")
    assert second.acquire("run-b")


def test_distributed_semaphore_reclaims_expired_leases():
    client = FakeRedis()
    semaphore = RedisLeaseSemaphore(client, "global:llm", 1, 30)

    assert semaphore.acquire("old-token")
    client.values["global:llm"]["old-token"] = 1
    assert semaphore.acquire("new-token")


def test_distributed_semaphore_renews_and_releases_owned_lease():
    semaphore = RedisLeaseSemaphore(FakeRedis(), "global:task", 1, 30)

    assert semaphore.acquire("token")
    assert semaphore.renew("token")
    assert semaphore.release("token")
    assert not semaphore.renew("token")


def test_async_global_limiter_enforces_capacity_across_instances():
    async def run():
        client = FakeRedis()
        first = RedisAsyncGlobalLimiter(RedisLeaseSemaphore(client, "global:task", 1, 30))
        second = RedisAsyncGlobalLimiter(RedisLeaseSemaphore(client, "global:task", 1, 30))
        entered = []
        first_entered = asyncio.Event()
        release_first = asyncio.Event()

        async def first_worker():
            async with first:
                entered.append("first")
                first_entered.set()
                await release_first.wait()

        async def second_worker():
            async with second:
                entered.append("second")

        first_task = asyncio.create_task(first_worker())
        await first_entered.wait()
        second_task = asyncio.create_task(second_worker())
        await asyncio.sleep(0.05)

        assert entered == ["first"]

        release_first.set()
        await asyncio.gather(first_task, second_task)

        assert entered == ["first", "second"]

    asyncio.run(run())


def test_async_global_limiter_cancellation_does_not_leak_a_waiting_lease():
    async def run():
        client = FakeRedis()
        first = RedisAsyncGlobalLimiter(RedisLeaseSemaphore(client, "global:task", 1, 30))
        second = RedisAsyncGlobalLimiter(RedisLeaseSemaphore(client, "global:task", 1, 30))
        first_entered = asyncio.Event()
        release_first = asyncio.Event()

        async def first_worker():
            async with first:
                first_entered.set()
                await release_first.wait()

        async def second_worker():
            async with second:
                return

        first_task = asyncio.create_task(first_worker())
        await first_entered.wait()
        second_task = asyncio.create_task(second_worker())
        await asyncio.sleep(0.05)
        second_task.cancel()
        try:
            await second_task
        except asyncio.CancelledError:
            pass

        assert len(client.values["global:task"]) == 1

        release_first.set()
        await first_task

        assert client.values["global:task"] == {}

    asyncio.run(run())


def test_task_and_llm_global_limiters_select_redis_backend(monkeypatch):
    from application.runtime import distributed_semaphore
    from application.runtime.llm_budget import _global_limiter
    from application.runtime.task_dag_scheduler import _global_task_limiter

    selected = []
    monkeypatch.setenv("GLOBAL_CONCURRENCY_BACKEND", "redis")
    monkeypatch.setenv("MAX_AGENT_TASK_CONCURRENCY_GLOBAL", "11")
    monkeypatch.setenv("MAX_LLM_CONCURRENCY_GLOBAL", "7")
    monkeypatch.setattr(
        distributed_semaphore,
        "get_redis_global_limiter",
        lambda scope, limit: selected.append((scope, limit)) or (scope, limit),
    )

    assert _global_limiter("llm", 7) == ("llm", 7)
    assert _global_task_limiter() == ("task", 11)
    assert selected == [("llm", 7), ("task", 11)]
