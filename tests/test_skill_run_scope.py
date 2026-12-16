import asyncio

import pytest

from application.runtime.skill_execution import SkillExecutionError, SkillExecutionService
from skills.skill_registry import SkillManifest, SkillRegistry, SkillTool


class Skill:
    def __init__(self):
        self.calls = []

    async def execute_tool(self, tool_name, arguments):
        self.calls.append((tool_name, arguments))
        return {"value": arguments["value"]}


def manifest():
    return SkillManifest(
        name="demo",
        description="demo skill",
        tools=[
            SkillTool(
                "echo",
                "echo a value",
                parameters={"value": {"type": "string"}},
                input_schema={"type": "object", "required": ["value"], "properties": {"value": {"type": "string"}}},
                output_schema={"type": "object", "required": ["value"], "properties": {"value": {"type": "string"}}},
            )
        ],
    )


def test_run_scope_creates_fresh_skill_instance_and_filters_unauthorized_skills():
    source = SkillRegistry()
    source.clear()
    source.register(manifest(), instance_factory=Skill)
    first = source.create_run_scope(["skill.demo"])
    second = source.create_run_scope(["skill.demo"])
    denied = source.create_run_scope([])

    assert first.get_skill_instance("demo") is not second.get_skill_instance("demo")
    assert denied.get_manifest("demo") is None


def test_skill_execution_checks_authorization_and_input_output_schemas():
    source = SkillRegistry()
    source.clear()
    source.register(manifest(), instance_factory=Skill)
    scoped = source.create_run_scope(["skill.demo"])
    service = SkillExecutionService(scoped)

    context = {"authorized_capabilities": ["skill.demo"]}
    result = asyncio.run(service.execute("demo", "echo", {"value": "ok"}, context))

    assert result == {"value": "ok"}
    with pytest.raises(SkillExecutionError, match="not_authorized"):
        asyncio.run(service.execute("demo", "echo", {"value": "ok"}, {"authorized_capabilities": []}))
    with pytest.raises(SkillExecutionError, match="schema"):
        asyncio.run(service.execute("demo", "echo", {"value": 1}, context))


def test_skill_scope_reports_missing_instance_factory_without_reusing_instance():
    source = SkillRegistry()
    source.clear()
    source.register(manifest(), instance=Skill())
    scoped = source.create_run_scope(["skill.demo"])

    assert scoped.get_manifest("demo") is None
    assert scoped.load_errors()[0]["error_type"] == "run_factory_missing"



def test_run_scope_async_cleanup_is_idempotent():
    closed = []

    class AsyncSkill:
        async def close(self):
            closed.append("closed")

    source = SkillRegistry()
    source.clear()
    source.register(manifest(), instance_factory=AsyncSkill)
    scoped = source.create_run_scope(["skill.demo"])

    async def run():
        await scoped.aclose()
        await scoped.aclose()

    asyncio.run(run())

    assert closed == ["closed"]



def test_skill_agent_requires_current_run_owner_and_client_identity():
    source = SkillRegistry()
    source.clear()
    source.register(manifest(), instance_factory=Skill)
    scoped = source.create_run_scope(["skill.demo"])
    service = SkillExecutionService(scoped, require_run_identity=True)

    with pytest.raises(SkillExecutionError, match="identity"):
        asyncio.run(service.execute(
            "demo", "echo", {"value": "ok"},
            {"authorized_capabilities": ["skill.demo"]},
        ))
    with pytest.raises(SkillExecutionError, match="owner"):
        asyncio.run(service.execute(
            "demo", "echo", {"value": "ok"},
            {
                "run_id": "r1",
                "session_id": "s1",
                "owner_id": "owner-a",
                "client_id": "client-b",
                "authorized_capabilities": ["skill.demo"],
            },
        ))



def test_skill_required_permissions_are_not_bypassed_by_skill_identifier():
    source = SkillRegistry()
    source.clear()
    protected = SkillManifest(
        name="protected",
        description="protected skill",
        required_permissions=["filesystem.write"],
        tools=[SkillTool("write", "write", required_permissions=["filesystem.write"])],
    )
    source.register(protected, instance_factory=Skill)
    assert source.create_run_scope(["skill.protected"]).get_manifest("protected") is None
    assert source.create_run_scope(["filesystem.write"]).get_manifest("protected") is not None

from clients.agents.task_agents.skill_agent import SkillTaskAgent
from permission_manager import PermissionManager
from clients.agents.agent_base import AgentStatus

def test_skill_write_tool_uses_permission_manager_and_requires_human_approval():
    source = SkillRegistry()
    source.clear()
    protected = SkillManifest(
        name="protected",
        description="protected skill",
        tools=[SkillTool("write", "write", read_only=False)],
    )
    source.register(protected, instance_factory=Skill)
    scoped = source.create_run_scope(["skill.protected.write"])
    agent = SkillTaskAgent(None)
    permissions = PermissionManager()
    agent.configure_registry(scoped, permissions, None)

    result = asyncio.run(agent.execute(
        {
            "skill_name": "protected",
            "tool_name": "write",
            "description": "write",
            "arguments": {"value": "x"},
        },
        {
            "run_id": "r1",
            "session_id": "s1",
            "owner_id": "c1",
            "client_id": "c1",
            "client_role": "client",
            "authorized_capabilities": ["skill.protected.write"],
            "operation_approvals": {},
        },
    ))

    assert result.status == AgentStatus.NEEDS_HUMAN
