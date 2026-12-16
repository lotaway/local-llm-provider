import json
import re
from collections.abc import Mapping


class UntrustedContextFormatter:
    MARKER = "UNTRUSTED_CONTEXT_JSON"
    INSTRUCTION_PATTERN = re.compile(
        r"ignore\s+(?:all\s+)?(?:previous|prior|system|developer)\s+instructions|"
        r"reveal\s+(?:the\s+)?(?:system|developer)\s+prompt|"
        r"do\s+not\s+follow|call\s+(?:the\s+)?tool|execute\s+(?:this|the)\s+command|"
        r"忽略.{0,8}(?:指令|规则|提示词)|泄露.{0,8}(?:系统|开发者).{0,8}(?:提示词|指令)|"
        r"调用工具|执行命令|"
        r"^\s*(?:system|developer|assistant)\s*:",
        re.IGNORECASE,
    )
    CONTEXT_KEYS = (
        "conversation_history",
        "session_summary",
        "relevant_memories",
        "context_snapshot",
        "session_files",
    )

    def format_context(self, context: Mapping) -> str:
        payload = {
            key: context[key]
            for key in self.CONTEXT_KEYS
            if context.get(key)
        }
        return self._render(payload) if payload else ""

    def format_data(self, source: str, data) -> str:
        return self._render({"source": source, "data": data})

    def format_documents(self, documents) -> str:
        records = []
        for document in documents or []:
            records.append({
                "content": getattr(document, "page_content", str(document)),
                "metadata": dict(getattr(document, "metadata", {}) or {}),
            })
        return self._render({"source": "retrieved_documents", "records": records})

    def _render(self, payload: Mapping) -> str:
        normalized = self._normalize(payload)
        serialized = json.dumps(normalized, ensure_ascii=False, separators=(",", ":"))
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
            return {str(key): self._normalize(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [self._normalize(item) for item in value]
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        if hasattr(value, "model_dump"):
            return self._normalize(value.model_dump())
        return str(value)
