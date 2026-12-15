from dataclasses import dataclass, field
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
    memory_ids: tuple[str, ...] = ()
    truncation_reason: str | None = None
    assembly_duration_ms: float = 0.0
    token_breakdown: Mapping[str, int] = None
    consistency_strategy: str = "fixed_read"

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "conversation_history",
            tuple(MappingProxyType(dict(message)) for message in self.conversation_history),
        )
        object.__setattr__(self, "source_token_counts", MappingProxyType(dict(self.source_token_counts)))
        object.__setattr__(self, "token_breakdown", MappingProxyType(dict(self.token_breakdown or {})))

    def to_runtime_context(self) -> dict[str, Any]:
        return {
            "conversation_history": [dict(message) for message in self.conversation_history],
            "session_summary": None,
            "relevant_memories": [],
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
            "memory_ids": list(self.memory_ids),
            "truncation_reason": self.truncation_reason,
            "assembly_duration_ms": self.assembly_duration_ms,
            "source_token_counts": dict(self.source_token_counts),
            "assembly_duration_ms": self.assembly_duration_ms,
            "token_breakdown": dict(self.token_breakdown),
            "consistency_strategy": self.consistency_strategy,
        }
