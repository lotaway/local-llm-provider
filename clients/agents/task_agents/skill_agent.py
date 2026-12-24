import time
import uuid
from dataclasses import replace
from typing import Any, Dict

from clients.agents.callable_tool_agent import CallableToolAgent
from clients.agents.agent_base import AgentResult, AgentStatus
from application.runtime.skill_execution import SkillExecutionService
from permission_manager import Permission
from schemas.permission import SafetyLevel, normalize_safety_level


class SkillTaskAgent(CallableToolAgent):
    def __init__(self, llm_model, name: str = "task_skill", skill_registry=None):
        super().__init__(llm_model, name)
        self.skill_registry = skill_registry
        self.execution_service = SkillExecutionService(skill_registry) if skill_registry else None
        self._skill_tool_keys = {}

    def configure_registry(self, registry, permission_manager=None, resource_lock_manager=None):
        if permission_manager is not None:
            self.permission_manager = permission_manager
        if resource_lock_manager is not None:
            self.resource_lock_manager = resource_lock_manager
        self.skill_registry = registry
        self.execution_service = SkillExecutionService(registry, require_run_identity=True)
        self.require_run_identity = True
        self.tools.clear()
        self._skill_tool_keys = {}

        for manifest in registry.list_skills():
            for skill_tool in manifest.tools:
                tool_key = f"{manifest.stable_id}.{skill_tool.name}"
                effect = skill_tool.effect
                permission_name = (skill_tool.required_permissions or manifest.required_permissions or [tool_key])[0]
                permission_name_value = normalize_safety_level(
                    skill_tool.safety_level if effect == "read" else SafetyLevel.HIGH.name
                )
                permission_level = (
                    SafetyLevel[permission_name_value]
                    if permission_name_value in SafetyLevel.__members__
                    else SafetyLevel.HIGH
                )
                safety_level = permission_level.name

                if self.permission_manager:
                    existing = self.permission_manager.permissions.get(permission_name)
                    if existing:
                        if existing.safety_level.value > permission_level.value:
                            permission_level = existing.safety_level
                        requires_human = existing.requires_human or not skill_tool.read_only
                    else:
                        requires_human = not skill_tool.read_only
                    self.permission_manager.register_permission(
                        Permission(
                            permission_name,
                            permission_level,
                            f"Skill permission for {manifest.name}.{skill_tool.name}",
                            requires_human=requires_human or effect != "read",
                        )
                    )

                async def invoke(query, task, context, skill_name=manifest.name, tool_name=skill_tool.name):
                    return await self.execution_service.execute(
                        skill_name,
                        tool_name,
                        context.get("tool_arguments") or {},
                        context,
                    )

                def operation_builder(arguments, skill_id=manifest.stable_id, skill_name=manifest.name, tool_name=skill_tool.name):
                    resource_id = arguments.get("resource_id") or arguments.get("file_key") or arguments.get("id") or "global"
                    return {
                        "skill_id": skill_id,
                        "skill_name": skill_name,
                        "skill_tool": tool_name,
                        "resource_id": resource_id,
                    }

                self.register_tool(
                    tool_key,
                    invoke,
                    permission_name,
                    safety_level=safety_level,
                    effect=effect,
                    transport="skill",
                    provider=manifest.stable_id,
                    operation_builder=operation_builder,
                    schema_version=str(manifest.schema_version),
                    approval_kind="tool_approval" if effect == "read" else "operation_approval",
                    provider_fencing=str(getattr(skill_tool, "provider_fencing", "") or ""),
                    skill_version=manifest.version,
                    skill_source=manifest.source,
                )
                self.tools[tool_key]["input_schema"] = (
                    skill_tool.input_schema
                    or {"type": "object", "properties": skill_tool.parameters}
                )
                self._skill_tool_keys[(manifest.name, skill_tool.name)] = tool_key

    async def execute(
        self,
        input_data: Any,
        context: Dict[str, Any],
        private_context: Dict[str, Any] = None,
        stream_callback=None,
    ) -> AgentResult:
        if self.execution_service is None:
            return AgentResult(AgentStatus.FAILURE, None, "SkillRegistryUnavailable")

        task = input_data if isinstance(input_data, dict) else {}
        tool_name = str(task.get("tool_name") or "")
        if tool_name not in self.tools:
            skill_name = str(task.get("skill_name") or "")
            skill_tool_name = tool_name
            tool_name = self._skill_tool_keys.get((skill_name, skill_tool_name), "")
        if not tool_name or tool_name not in self.tools:
            return AgentResult(AgentStatus.FAILURE, None, "Unknown or unauthorized skill tool")
        tool = self.tools[tool_name]
        if (
            self.permission_manager is None
            and normalize_safety_level(tool.get("safety_level", "LOW")) in {"HIGH", "CRITICAL", "UNKNOWN"}
        ):
            return AgentResult(AgentStatus.FAILURE, None, "PermissionManagerRequired")

        normalized = {
            "tool_name": tool_name,
            "description": task.get("description") or task.get("task") or "",
            "arguments": task.get("arguments") or {},
        }
        return await super().execute(normalized, context, private_context, stream_callback)

    async def _invoke_tool(self, name, desc, context):
        result = await super()._invoke_tool(name, desc, context)
        tool = self.tools[name]
        if result.status == AgentStatus.SUCCESS:
            untrusted = self._format_untrusted_data(f"skill:{name}", result.data)
            result.data = untrusted
            result.tool_calls = [
                replace(trace, raw_observation=untrusted)
                for trace in result.tool_calls
            ]
        if (
            result.status == AgentStatus.FAILURE
            and tool.get("effect") == "non_idempotent_write"
            and context.get("_approved_tool_execution")
        ):
            arguments = context.get("tool_arguments") or {}
            operation = self._build_operation(name, arguments)
            payload = {
                "kind": "write_outcome_confirmation",
                "action": "write_outcome_confirmation",
                "tool": name,
                "task": desc,
                "arguments": arguments,
                "effect": "non_idempotent_write",
                "operation": operation,
                "arguments_fingerprint": self._arguments_fingerprint(arguments),
                "tool_schema_version": tool.get("schema_version", "1"),
                "tool_identity_fingerprint": self._tool_identity_fingerprint(tool),
                "request_correlation_id": context.get("request_correlation_id") or str(uuid.uuid4()),
                "expires_at": time.time() + 600,
            }
            return AgentResult(
                AgentStatus.NEEDS_HUMAN,
                payload,
                message="Skill write outcome requires confirmation",
                next_agent="planning",
            )
        return result
