import asyncio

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
