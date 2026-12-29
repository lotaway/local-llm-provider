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

        def eval(self, script, key_count, *args):
            if key_count == 2:
                lock_key, fence_key, token = args
                with self.lock:
                    current = self.values.get(lock_key)
                    return int(current is not None and self.counters.get(fence_key) == int(token))
            key, token, *args = args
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


def test_redis_resource_lock_rejects_stale_fencing_token():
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

        def incr(self, key):
            with self.lock:
                self.counters[key] = self.counters.get(key, 0) + 1
                return self.counters[key]

        def get(self, key):
            return self.counters.get(key)

        def eval(self, script, key_count, *args):
            if key_count == 2:
                lock_key, fence_key, token = args
                with self.lock:
                    current = self.values.get(lock_key)
                    return int(current is not None and self.counters.get(fence_key) == int(token))
            key, token, *args = args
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
    manager = RedisLeaseResourceLockManager(redis, lease_seconds=3)
    async def run():
        async with manager.acquire("resource-1") as old_token:
            assert manager.validate_fencing_token("resource-1", old_token)
        assert not manager.validate_fencing_token("resource-1", old_token)
        async with manager.acquire("resource-1") as new_token:
            assert new_token > old_token
            assert not manager.validate_fencing_token("resource-1", old_token)
            assert manager.validate_fencing_token("resource-1", new_token)

    asyncio.run(run())


def test_callable_tool_agent_fails_closed_on_stale_provider_fencing_token():
    from contextlib import asynccontextmanager

    from clients.agents.callable_tool_agent import CallableToolAgent

    class StaleLockManager:
        @asynccontextmanager
        async def acquire(self, key):
            yield 1

        def validate_fencing_token(self, key, token):
            return False

    agent = CallableToolAgent()
    agent.resource_lock_manager = StaleLockManager()
    called = False

    async def invoke(query, task, context):
        nonlocal called
        called = True
        return {"ok": True}

    async def run():
        with pytest.raises(RuntimeError, match="fencing token is stale or unsupported"):
            await agent._call_tool_with_lock(
                {"effect": "idempotent_write", "callable": invoke},
                "write",
                "write resource",
                {},
            )

    asyncio.run(run())

    assert not called


def test_callable_tool_agent_propagates_valid_fencing_token_to_provider():
    from contextlib import asynccontextmanager

    from clients.agents.callable_tool_agent import CallableToolAgent

    class ValidLockManager:
        @asynccontextmanager
        async def acquire(self, key):
            yield 7

        def validate_fencing_token(self, key, token):
            return token == 7

    class Provider:
        async def execute_fenced(self, *, query, task, context, resource_key, fencing_token, operation_id):
            return {
                "token": fencing_token,
                "key": resource_key,
                "context_token": context["_resource_fencing_token"],
            }

    agent = CallableToolAgent()
    agent.resource_lock_manager = ValidLockManager()

    async def run():
        context = {}
        result = await agent._call_tool_with_lock(
            {
                "effect": "idempotent_write",
                "callable": Provider(),
                "provider_fencing": "atomic",
                "transport": "callable",
            },
            "write",
            "write resource",
            context,
        )
        assert result["token"] == 7
        assert result["context_token"] == 7
        assert result["key"].startswith("callable:")
        assert "_resource_fencing_token" not in context
        assert "_resource_fencing_key" not in context

    asyncio.run(run())


def test_callable_tool_agent_fails_closed_without_provider_atomic_fencing():
    from contextlib import asynccontextmanager

    from clients.agents.callable_tool_agent import CallableToolAgent

    class ValidLockManager:
        @asynccontextmanager
        async def acquire(self, key):
            yield 7

        def validate_fencing_token(self, key, token):
            return token == 7

    called = False

    async def invoke(query, task, context):
        nonlocal called
        called = True
        return {"ok": True}

    agent = CallableToolAgent()
    agent.resource_lock_manager = ValidLockManager()

    async def run():
        with pytest.raises(RuntimeError, match="atomic fencing support"):
            await agent._call_tool_with_lock(
                {
                    "effect": "non_idempotent_write",
                    "callable": invoke,
                },
                "write",
                "write resource",
                {},
            )

    asyncio.run(run())

    assert not called



def test_validated_resource_lock_context_rejects_stale_token_and_releases():
    from contextlib import asynccontextmanager

    from application.runtime.resource_lock import ValidatedResourceLockContext

    class Manager:
        def __init__(self):
            self.released = False

        @asynccontextmanager
        async def acquire(self, key):
            try:
                yield 4
            finally:
                self.released = True

        def validate_fencing_token(self, key, token):
            return False

    manager = Manager()

    async def run():
        with pytest.raises(RuntimeError, match="fencing token is stale or unsupported"):
            async with ValidatedResourceLockContext(manager, "run-1"):
                pass

    asyncio.run(run())

    assert manager.released


def test_agent_run_manager_uses_redis_resource_lock_for_mutations(monkeypatch):
    from contextlib import asynccontextmanager

    from application.runtime import resource_lock
    from interfaces.http.routes.agent_routes import AgentRunManager

    class Manager:
        @asynccontextmanager
        async def acquire(self, key):
            yield 8

        def validate_fencing_token(self, key, token):
            return token == 8

    monkeypatch.setenv("RESOURCE_LOCK_BACKEND", "redis")
    monkeypatch.setattr(resource_lock, "get_global_resource_lock_manager", lambda: Manager())
    manager = AgentRunManager.__new__(AgentRunManager)
    manager.run_store_backend = "redis"
    manager.locks = {}

    async def run():
        async with manager._lock_for("run-1") as token:
            assert token == 8

    asyncio.run(run())
