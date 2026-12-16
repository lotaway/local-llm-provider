import json
from dataclasses import dataclass
from datetime import datetime
from types import MappingProxyType
from typing import Any, Mapping


@dataclass(frozen=True, slots=True)
class ContextSnapshot:
    session_id: str
    run_id: str
    conversation_version: int
    generated_at: datetime
    policy_version: str
    context_window_tokens: int
    input_tokens: int
    history_tokens: int
    conversation_history: tuple[Mapping[str, Any], ...]
    source_message_ids: tuple[str, ...]
    summary_id: str | None = None
    summary_coverage_start_sequence: int | None = None
    summary_coverage_end_sequence: int | None = None
    session_summary: str | None = None
    summary_omitted_reason: str | None = None
    memory_ids: tuple[str, ...] = ()
    memory_sources: tuple[Mapping[str, Any], ...] = ()
    relevant_memories: tuple[Mapping[str, Any], ...] = ()
    truncation_reason: str | None = None
    assembly_duration_ms: float = 0.0
    token_breakdown: Mapping[str, int] = None
    consistency_strategy: str = "fixed_read"
    context_policy: Mapping[str, Any] = None

    def __post_init__(self) -> None:
        if len(self.conversation_history) > 100:
            raise ValueError("Context Snapshot history count exceeds the limit")
        if len(self.source_message_ids) > 300 or len(self.memory_ids) > 100:
            raise ValueError("Context Snapshot reference count exceeds the limit")
        if len(self.memory_sources) > 100 or len(self.relevant_memories) > 100:
            raise ValueError("Context Snapshot memory count exceeds the limit")
        payload = {
            "conversation_history": [dict(item) for item in self.conversation_history],
            "session_summary": self.session_summary,
            "memory_sources": [dict(item) for item in self.memory_sources],
            "relevant_memories": [dict(item) for item in self.relevant_memories],
            "context_policy": dict(self.context_policy or {}),
        }
        size = len(json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8"))
        if size > 524288:
            raise ValueError("Context Snapshot size exceeds the limit")
        object.__setattr__(
            self, "conversation_history",
            tuple(MappingProxyType(dict(message)) for message in self.conversation_history),
        )
        object.__setattr__(self, "memory_sources", tuple(MappingProxyType(dict(item)) for item in self.memory_sources))
        object.__setattr__(self, "relevant_memories", tuple(MappingProxyType(dict(item)) for item in self.relevant_memories))
        object.__setattr__(self, "token_breakdown", MappingProxyType(dict(self.token_breakdown or {})))
        object.__setattr__(self, "context_policy", MappingProxyType(dict(self.context_policy or {})))

    def to_runtime_context(self) -> dict[str, Any]:
        return {
            "conversation_history": [dict(message) for message in self.conversation_history],
            "session_summary": self.session_summary,
            "relevant_memories": [dict(item) for item in self.relevant_memories],
            "context_snapshot": self.metadata(),
        }

    def metadata(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "run_id": self.run_id,
            "conversation_version": self.conversation_version,
            "generated_at": self.generated_at.isoformat(),
            "policy_version": self.policy_version,
            "context_window_tokens": self.context_window_tokens,
            "input_tokens": self.input_tokens,
            "history_tokens": self.history_tokens,
            "source_message_ids": list(self.source_message_ids),
            "summary_id": self.summary_id,
            "summary_coverage_start_sequence": self.summary_coverage_start_sequence,
            "summary_coverage_end_sequence": self.summary_coverage_end_sequence,
            "summary_omitted_reason": self.summary_omitted_reason,
            "memory_ids": list(self.memory_ids),
            "memory_sources": [dict(item) for item in self.memory_sources],
            "truncation_reason": self.truncation_reason,
            "assembly_duration_ms": self.assembly_duration_ms,
            "token_breakdown": dict(self.token_breakdown),
            "consistency_strategy": self.consistency_strategy,
            "context_policy": dict(self.context_policy),
        }
