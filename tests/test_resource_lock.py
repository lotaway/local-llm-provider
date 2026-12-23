import asyncio

import pytest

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



def test_redis_resource_lock_is_shared_and_issues_fencing_tokens():
    import threading
    import time

    from application.runtime.resource_lock import RedisLeaseResourceLockManager

    class RedisStub:
        def __init__(self):
            self.values = {}
            self.counters = {}
            self.lock = threading.Lock()

        def set(self, key, value, nx=False, px=None):
            with self.lock:
                current = self.values.get(key)
                if current and current[1] <= time.monotonic():
                    self.values.pop(key, None)
                    current = None
                if nx and current is not None:
                    return None
                self.values[key] = (value, time.monotonic() + px / 1000)
                return True

        def exists(self, key):
            with self.lock:
                current = self.values.get(key)
                if current and current[1] <= time.monotonic():
                    self.values.pop(key, None)
                    current = None
                return current is not None

        def incr(self, key):
            with self.lock:
                self.counters[key] = self.counters.get(key, 0) + 1
                return self.counters[key]

        def get(self, key):
            with self.lock:
                return self.counters.get(key)

        def eval(self, script, key_count, key, token, *args):
            with self.lock:
                current = self.values.get(key)
                if current is None or current[0] != token:
                    return 0
                if "PEXPIRE" in script:
                    self.values[key] = (token, time.monotonic() + int(args[0]) / 1000)
                    return 1
                self.values.pop(key, None)
                return 1

    redis = RedisStub()
    first = RedisLeaseResourceLockManager(
        redis,
        lease_seconds=3,
        wait_timeout_seconds=0.02,
        poll_interval_seconds=0.001,
    )
    second = RedisLeaseResourceLockManager(
        redis,
        lease_seconds=3,
        wait_timeout_seconds=0.02,
        poll_interval_seconds=0.001,
    )

    async def run():
        async with first.acquire("figma:file-1") as first_fence:
            assert first.available("figma:file-1") is False
            with pytest.raises(TimeoutError):
                async with second.acquire("figma:file-1"):
                    pass
        assert second.available("figma:file-1") is True
        async with second.acquire("figma:file-1") as second_fence:
            assert second_fence > first_fence

    asyncio.run(run())
