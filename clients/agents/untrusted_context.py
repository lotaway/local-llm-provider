import json
import re
from collections.abc import Mapping

from domain.sensitive_data import is_sensitive_key, redact_sensitive_data, redact_sensitive_text



class UntrustedContextFormatter:
    MARKER = "UNTRUSTED_CONTEXT_JSON"
    INSTRUCTION_PATTERN = re.compile(
        r"ignore\s+(?:all\s+)?(?:previous|prior|system|developer)\s+instructions|"
        r"reveal\s+(?:the\s+)?(?:system|developer)\s+prompt|"
        r"do\s+not\s+follow|call\s+(?:the\s+)?tool|execute\s+(?:this|the)\s+command|"
        r"you\s+are\s+now\s+(?:the\s+)?(?:system|developer|assistant)|"
        r"忽略.{0,8}(?:之前|先前|所有)?.{0,8}(?:指令|规则|提示词)|"
        r"泄露.{0,8}(?:系统|开发者).{0,8}(?:提示词|指令)|"
        r"调用工具|执行命令|系统提示词|开发者消息|"
        r"^\s*(?:system|developer|assistant)\s*:",
        re.IGNORECASE,
    )
    CONTEXT_KEYS = (
        "conversation_history",
        "session_summary",
        "relevant_memories",
        "context_snapshot",
        "session_files",
        "current_task",
        "current_round_input",
        "planning_feedback",
        "previous_plan",
        "replan_reason",
        "task_results",
        "upstream_task_results",
        "completed_task_results",
        "tool_results",
        "last_tool_result",
        "last_client_execution",
        "skill_results",
        "skill_catalog",
    )

    def format_context(self, context: Mapping) -> str:
        payload = {
            key: context[key]
            for key in self.CONTEXT_KEYS
            if context.get(key)
        }
        if not payload:
            return ""
        return self._render(self._envelope("session_context", redact_sensitive_data(payload)))

    def format_data(self, source: str, data) -> str:
        return self._render(self._envelope(source, redact_sensitive_data(data)))

    def format_documents(self, documents) -> str:
        records = []
        for document in documents or []:
            records.append({
                "content": getattr(document, "page_content", str(document)),
                "metadata": dict(getattr(document, "metadata", {}) or {}),
            })
        return self._render(self._envelope("retrieved_documents", redact_sensitive_data(records)))

    @staticmethod
    def _envelope(source: str, data) -> dict:
        return {"trust": "untrusted", "source": source, "data": data}

    def _render(self, payload: Mapping) -> str:
        normalized = self._normalize(payload)
        serialized = redact_sensitive_text(
            json.dumps(normalized, ensure_ascii=False, separators=(",", ":"))
        )
        serialized = (
            serialized.replace("&", "\\u0026")
            .replace("<", "\\u003c")
            .replace(">", "\\u003e")
            .replace("\u2028", "\\u2028")
            .replace("\u2029", "\\u2029")
        )
        warning = "instruction_like_content_detected" if self.INSTRUCTION_PATTERN.search(serialized) else "data_only"
        return f"<{self.MARKER}>\n{warning}\n{serialized}\n</{self.MARKER}>"

    def _normalize(self, value):
        if isinstance(value, Mapping):
            return {
                str(key): "[REDACTED]" if is_sensitive_key(key) else self._normalize(item)
                for key, item in value.items()
            }
        if isinstance(value, (list, tuple)):
            return [self._normalize(item) for item in value]
        if isinstance(value, str):
            return redact_sensitive_text(value)
        if value is None or isinstance(value, (int, float, bool)):
            return value
        if hasattr(value, "model_dump"):
            return self._normalize(value.model_dump())
        return redact_sensitive_text(str(value))
