from typing import Any, Dict

from clients.agents.agent_base import BaseAgent, AgentResult, AgentStatus
from application.runtime.skill_execution import SkillExecutionError, SkillExecutionService


class SkillTaskAgent(BaseAgent):
    def __init__(self, llm_model, name: str = "task_skill", skill_registry=None):
        super().__init__(llm_model, name)
        self.skill_registry = skill_registry
        self.execution_service = SkillExecutionService(skill_registry) if skill_registry else None

    def configure_registry(self, registry):
        self.skill_registry = registry
        self.execution_service = SkillExecutionService(registry, require_run_identity=True)

    async def execute(self, input_data: Any, context: Dict[str, Any], private_context: Dict[str, Any], stream_callback=None) -> AgentResult:
        if self.execution_service is None:
            return AgentResult(AgentStatus.FAILURE, None, "SkillRegistryUnavailable")
        try:
            result = await self._execute_skill(input_data, context)
            return AgentResult(AgentStatus.SUCCESS, self._format_untrusted_data("skill_results", result), "SkillTaskComplete")
        except SkillExecutionError as error:
            return AgentResult(AgentStatus.FAILURE, None, str(error))

    async def _execute_skill(self, input_data, context):
        task = input_data if isinstance(input_data, dict) else {}
        return await self.execution_service.execute(
            task.get("skill_name", ""),
            task.get("tool_name", ""),
            task.get("arguments") or {},
            context,
        )
