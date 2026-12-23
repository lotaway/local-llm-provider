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


def test_async_global_limiter_releases_capacity_after_context():
    async def run():
        client = FakeRedis()
        first = RedisAsyncGlobalLimiter(RedisLeaseSemaphore(client, "global:task", 1, 30))
        second = RedisAsyncGlobalLimiter(RedisLeaseSemaphore(client, "global:task", 1, 30))
        entered = []

        async def worker(limiter, marker):
            async with limiter:
                entered.append(marker)

        await asyncio.gather(worker(first, "first"), worker(second, "second"))

        assert entered == ["first", "second"]

    asyncio.run(run())
