from typing import Any, Dict, List
from ..agent_base import BaseAgent, AgentResult, AgentStatus

class LLMTaskAgent(BaseAgent):
    SYSTEM_PROMPT = "你是一个有帮助的AI助手，请提供准确、清晰的回答。"

    async def execute(
        self,
        input_data: Any,
        context: Dict[str, Any],
        private_context: Dict[str, Any],
        stream_callback=None,
    ) -> AgentResult:
        messages = self._build_task_messages(input_data, context)
        fingerprint = self._agent_checkpoint_fingerprint(messages)
        restored = self._restore_agent_result(private_context, fingerprint, context)
        if restored is not None:
            return restored

        try:
            task = input_data if isinstance(input_data, dict) else {}
            llm_res = await self._call_llm(messages, stream_callback, model_id=task.get("model_id"))
            result = self._create_success_result(llm_res, context)
            await self._persist_agent_result(private_context, fingerprint, result, context)
            return result
        except Exception as e:
            return AgentResult(AgentStatus.FAILURE, None, f"LLMError: {str(e)}")

    def _build_task_messages(self, input_data: Any, context: Dict[str, Any]) -> List[Dict]:
        task = input_data if isinstance(input_data, dict) else {}
        desc = task.get("description", "")
        query = context.get("original_query", "")
        
        task_data = self._format_untrusted_data("planned_task", task)
        content = f"原始问题：{query}\n具体任务：{task_data}"
        untrusted_context = self._format_untrusted_context(context)
        if untrusted_context:
            content += f"\n\n{untrusted_context}"
        return [
            self._system_message(self.SYSTEM_PROMPT),
            {"role": "user", "content": content}
        ]

    def _create_success_result(self, llm_res: Dict[str, str], context: Dict[str, Any]) -> AgentResult:
        context["last_agent_type"] = "llm"
        context.setdefault("skills_used", []).append("llm")
        
        return AgentResult(
            AgentStatus.SUCCESS, 
            llm_res["response"], 
            "LLMTaskComplete", 
            next_agent="verification", 
            thought_process=llm_res["thought"]
        )
