from typing import Any, Dict
from .agent_base import BaseAgent, AgentResult, AgentStatus
from .execution_policy import (
    build_client_execution_payload,
    client_capability_allowed,
    is_client_only_task,
    required_client_capability,
)


class RouterAgent(BaseAgent):
    async def execute(
        self,
        input_data: Any,
        context: Dict[str, Any],
        private_context: Dict[str, Any],
        stream_callback=None,
    ) -> AgentResult:
        if not isinstance(input_data, dict):
            return AgentResult(AgentStatus.FAILURE, None, "路由失败：输入数据格式错误")
        task = input_data
        context["current_task"] = task
        if is_client_only_task(task, context):
            return self._client_execution(task, context)
        next_agent = self._resolve_agent(str(task.get("agent_type", "")).lower())
        if not next_agent:
            return AgentResult(AgentStatus.FAILURE, None, f"路由失败：未知的agent类型 '{task.get('agent_type', '')}'")
        self.logger.info(f"Routing to {next_agent} for task: {task.get('description', 'unknown')}")
        return AgentResult(AgentStatus.SUCCESS, task, f"路由到 {next_agent}", next_agent=next_agent)

    @staticmethod
    def _resolve_agent(agent_type: str) -> str:
        mapping = {"llm": "task_llm", "rag": "task_rag", "mcp": "task_mcp", "rest": "task_figma"}
        return mapping.get(agent_type, "")

    def _client_execution(self, task: Dict[str, Any], context: Dict[str, Any]) -> AgentResult:
        if not client_capability_allowed(task, context):
            required = required_client_capability(task)
            return AgentResult(AgentStatus.FAILURE, None, f"Client capability not declared: {required}")
        payload = build_client_execution_payload(task, context)
        return AgentResult(
            status=AgentStatus.NEEDS_CLIENT_EXECUTION,
            data=payload,
            message="Client execution required for local action",
            next_agent="planning",
        )
