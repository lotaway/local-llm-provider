from functools import partial
from typing import Any, Dict

from clients.agents.callable_tool_agent import CallableToolAgent
from application.runtime.skill_execution import SkillExecutionService
from permission_manager import Permission
from schemas.permission import SafetyLevel


class SkillTaskAgent(CallableToolAgent):
    def __init__(self, llm_model, name: str = "task_skill"):
        super().__init__(llm_model, name)
        self.skill_registry = None
        self.execution_service = None
        self.require_run_identity = True

    def configure_registry(self, registry, permission_manager, resource_lock_manager):
        self.skill_registry = registry
        self.execution_service = SkillExecutionService(registry, require_run_identity=True)
        self.permission_manager = permission_manager
        self.resource_lock_manager = resource_lock_manager
        for manifest in registry.list_skills():
            self._register_skill_tools(manifest)

    def _register_skill_tools(self, manifest):
        for tool in manifest.tools:
            self._register_skill_tool(manifest, tool)

    def _register_skill_tool(self, manifest, tool):
        permission = (tool.required_permissions or manifest.required_permissions or [manifest.stable_id])[0]
        effect = "read" if tool.read_only else "non_idempotent_write"
        safety = SafetyLevel.LOW if tool.read_only else SafetyLevel.HIGH
        self._register_permission(permission, safety, effect, manifest.name, tool.name)
        self.register_tool(
            f"{manifest.stable_id}.{tool.name}",
            partial(self._invoke_skill, manifest.name, tool.name),
            permission_name=permission,
            safety_level=safety.name,
            effect=effect,
            transport="skill",
            provider=manifest.name,
        )

    def _register_permission(self, name, safety, effect, skill_name, tool_name):
        if name in self.permission_manager.permissions:
            return
        self.permission_manager.register_permission(Permission(
            name=name,
            safety_level=safety,
            description=f"Execute Skill {skill_name}.{tool_name}",
            requires_human=effect != "read",
        ))

    async def _invoke_skill(self, skill_name, tool_name, query, task, context):
        return await self.execution_service.execute(
            skill_name, tool_name, context.get("tool_arguments") or {}, context
        )

    async def execute(self, input_data: Any, context: Dict[str, Any], private_context=None, stream_callback=None):
        task = input_data if isinstance(input_data, dict) else {}
        skill_name = task.get("skill_name", "")
        tool_name = task.get("tool_name", "")
        if not skill_name and tool_name.startswith("skill."):
            _, skill_name, tool_name = tool_name.split(".", 2)
        if not self.skill_registry or not self.skill_registry.get_manifest(skill_name):
            return self._failure("skill_not_registered")
        registered_name = f"skill.{skill_name}.{tool_name}"
        return await super().execute(
            {
                "tool_name": registered_name,
                "description": task.get("description", ""),
                "arguments": task.get("arguments") or {},
            },
            context,
            private_context,
            stream_callback,
        )

    def _failure(self, message):
        from clients.agents.agent_base import AgentResult, AgentStatus
        return AgentResult(AgentStatus.FAILURE, None, message)
