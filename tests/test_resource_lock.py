import asyncio
import threading

import pytest

from application.runtime.resource_lock import ResourceLockManager
from clients.agents.task_agents.figma_agent import FigmaRestAgent
from clients.agents.task_agents.mcp_agent import MCPTaskAgent
from permission_manager import Permission, PermissionManager
from schemas.permission import SafetyLevel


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

    asyncio.run(_run(worker))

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


@pytest.mark.parametrize(
    ("agent_factory", "transport", "provider"),
    [
        (MCPTaskAgent, "mcp", "github"),
        (FigmaRestAgent, "rest", "figma"),
    ],
)
def test_agent_subclasses_lock_same_resource_across_tool_names(agent_factory, transport, provider):
    agent = agent_factory(None)
    agent.resource_lock_manager = ResourceLockManager()
    agent.permission_manager = PermissionManager(human_approval_threshold=SafetyLevel.HIGH)
    active = 0
    peak = 0

    async def invoke(query, task, context):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.01)
        active -= 1
        return {"ok": True}

    for name in ("write_a", "write_b"):
        permission = f"test.{name}"
        agent.permission_manager.register_permission(
            Permission(permission, SafetyLevel.LOW, f"permission for {name}")
        )
        agent.register_tool(
            name,
            invoke,
            permission,
            safety_level="LOW",
            effect="idempotent_write",
            transport=transport,
            provider=provider,
            operation_builder=lambda arguments: {"resource_id": arguments["resource_id"]},
        )

    async def run():
        await asyncio.gather(
            agent.execute(
                {"tool_name": "write_a", "arguments": {"resource_id": "file-1"}},
                {},
            ),
            agent.execute(
                {"tool_name": "write_b", "arguments": {"resource_id": "file-1"}},
                {},
            ),
        )

    asyncio.run(run())

    assert peak == 1



def test_redis_resource_lock_is_shared_and_uses_monotonic_fencing_tokens():
    from application.runtime.resource_lock import (
        RedisResourceLockManager,
        ResourceLockTimeout,
        _ACQUIRE_SCRIPT,
        _RELEASE_SCRIPT,
        _RENEW_SCRIPT,
    )

    class RedisStub:
        def __init__(self):
            self.values = {}
            self.counters = {}
            self.guard = threading.Lock()

        def exists(self, key):
            return int(key in self.values)

        def eval(self, script, key_count, *values):
            keys = values[:key_count]
            args = values[key_count:]
            with self.guard:
                if script == _ACQUIRE_SCRIPT:
                    lock_key, fence_key = keys
                    token, lease_ms = args
                    if lock_key in self.values:
                        return None
                    self.values[lock_key] = token
                    self.counters[fence_key] = self.counters.get(fence_key, 0) + 1
                    return self.counters[fence_key]
                if script == _RENEW_SCRIPT:
                    lock_key = keys[0]
                    token, lease_ms = args
                    return int(self.values.get(lock_key) == token)
                if script == _RELEASE_SCRIPT:
                    lock_key = keys[0]
                    token = args[0]
                    if self.values.get(lock_key) != token:
                        return 0
                    self.values.pop(lock_key, None)
                    return 1
            raise AssertionError("unexpected Redis script")

    redis = RedisStub()
    first = RedisResourceLockManager(redis, lease_seconds=0.3, blocking_timeout=0.01)
    second = RedisResourceLockManager(redis, lease_seconds=0.3, blocking_timeout=0.01)

    async def run():
        async with first.acquire("workspace:/repo") as first_fence:
            assert first.available("workspace:/repo") is False
            with pytest.raises(ResourceLockTimeout):
                async with second.acquire("workspace:/repo", blocking_timeout=0.01):
                    raise AssertionError("lock must not be acquired")
        assert first.available("workspace:/repo") is True
        async with second.acquire("workspace:/repo") as second_fence:
            assert second_fence > first_fence
            await asyncio.sleep(0.4)
            assert second.available("workspace:/repo") is False

    asyncio.run(run())
    assert first.available("workspace:/repo") is True


def test_redis_resource_lock_loss_cancels_protected_operation():
    from application.runtime.resource_lock import (
        RedisResourceLockManager,
        _ACQUIRE_SCRIPT,
        _RENEW_SCRIPT,
        _RELEASE_SCRIPT,
    )

    class RedisStub:
        def __init__(self):
            self.value = None
            self.fence = 0
            self.drop_after_acquire = False

        def exists(self, key):
            return int(self.value is not None)

        def eval(self, script, key_count, *values):
            args = values[key_count:]
            if script == _ACQUIRE_SCRIPT:
                token, lease_ms = args
                if self.value is not None:
                    return None
                self.value = token
                self.fence += 1
                return self.fence
            if script == _RENEW_SCRIPT:
                if self.drop_after_acquire:
                    self.value = None
                return int(self.value == args[0])
            if script == _RELEASE_SCRIPT:
                if self.value == args[0]:
                    self.value = None
                    return 1
                return 0
            raise AssertionError("unexpected Redis script")

    redis = RedisStub()
    manager = RedisResourceLockManager(redis, lease_seconds=0.3, blocking_timeout=0.01)

    async def run():
        try:
            async with manager.acquire("workspace:/repo"):
                redis.drop_after_acquire = True
                await asyncio.sleep(1)
        except asyncio.CancelledError:
            return True
        return False

    assert asyncio.run(run()) is True


def test_redis_resource_lock_backend_failure_fails_closed():
    from application.runtime.resource_lock import (
        RedisResourceLockManager,
        ResourceLockBackendUnavailableError,
    )

    class BrokenRedis:
        def eval(self, *args):
            raise ConnectionError("Redis unavailable")

    manager = RedisResourceLockManager(BrokenRedis(), lease_seconds=1, blocking_timeout=0)

    async def run():
        with pytest.raises(ResourceLockBackendUnavailableError):
            async with manager.acquire("workspace:/repo"):
                pass

    asyncio.run(run())
