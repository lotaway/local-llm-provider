from datetime import datetime, timezone
import json
import logging
import time
from typing import Any, Protocol

from application.conversation.context_snapshot import ContextSnapshot

logger = logging.getLogger(__name__)


class TokenCounter(Protocol):
    def count_messages(self, messages: list[dict[str, str]]) -> int:
        ...

    def context_window(self) -> int:
        ...


class SessionContextService(Protocol):
    def assemble(
        self, session_id: str, run_id: str, owner_id: str,
        current_input: Any, runtime_policy: dict[str, Any],
    ) -> dict[str, Any]:
        ...


class ConversationSessionContextService:
    def __init__(self, message_service: Any, token_counter: TokenCounter, summary_service: Any = None, memory_context_service: Any = None):
        self._messages = message_service
        self._tokens = token_counter
        self._summaries = summary_service
        self._memory_context = memory_context_service

    def assemble(
        self, session_id: str, run_id: str, owner_id: str,
        current_input: Any, runtime_policy: dict[str, Any],
    ) -> dict[str, Any]:
        self._validate_request(session_id, run_id, owner_id, runtime_policy)
        snapshot = self._build_snapshot(session_id, run_id, owner_id, current_input, runtime_policy)
        return snapshot.to_runtime_context()

    def _build_snapshot(
        self, session_id: str, run_id: str, owner_id: str,
        current_input: Any, policy: dict[str, Any],
    ) -> ContextSnapshot:
        started_at = time.perf_counter()
        context_window, input_tokens, budget = self._input_budget(current_input, policy)
        latest_version = self._messages.latest_sequence(session_id, owner_id)
        current_message = self._current_message_for_run(
            session_id, owner_id, latest_version, run_id
        )
        version = current_message.sequence if current_message else latest_version
        summary, summary_tokens, omitted_reason, budget = self._resolve_summary(
            session_id, owner_id, version, budget
        )
        history_limit = self._history_limit(policy)
        summary_end = summary.coverage_end_sequence if summary else 0
        messages, has_more = self._read_history(
            session_id, owner_id, version, summary_end, history_limit
        )
        current_source = current_message.message_id if current_message else None
        history, sources, used, truncated, message_truncated = self._select_history(
            messages, run_id, budget, history_limit
        )
        reason = self._truncation_reason(
            messages, run_id, history_limit, truncated, has_more, message_truncated
        )
        memories, memory_tokens = self._resolve_memories(current_input, owner_id, session_id, budget - used, history_limit, history)
        return self._create_snapshot(
            session_id, run_id, version, policy, context_window, input_tokens,
            history, sources, used, reason, started_at, current_source,
            history_limit, summary, summary_tokens, omitted_reason, memories, memory_tokens,
        )

    def _resolve_summary(self, session_id, owner_id, version, budget):
        summary, failure = self._load_summary(session_id, owner_id, version)
        if summary is None:
            return None, 0, failure, budget
        if not self._summary_matches_scope(summary, session_id, owner_id, version):
            logger.error("Session Summary scope mismatch", extra={"session_id": session_id})
            return None, 0, "summary_scope_mismatch", budget
        tokens = self._tokens.count_messages([{"role": "assistant", "content": summary.summary_text}])
        if tokens > budget:
            return None, 0, "summary_exceeds_budget", budget
        return summary, tokens, None, budget - tokens

    @staticmethod
    def _summary_matches_scope(summary, session_id, owner_id, version):
        return (
            summary.session_id == session_id
            and summary.owner_id == owner_id
            and summary.coverage_end_sequence <= version
        )

    def _load_summary(self, session_id, owner_id, version):
        if self._summaries is None:
            return None, None
        try:
            return self._summaries.get_active(session_id, owner_id, version), None
        except Exception as error:
            logger.warning(
                "Session Summary lookup failed",
                extra={"session_id": session_id, "error_type": type(error).__name__},
            )
            return None, "summary_unavailable"

    def _read_history(self, session_id, owner_id, version, summary_end, limit):
        if limit == 0:
            return (), False
        page = self._messages.list_messages(
            session_id, owner_id, summary_end, version + 1, 100, "user", "desc", None
        )
        return tuple(reversed(page.messages)), page.has_more

    def _current_message_for_run(self, session_id, owner_id, version, run_id):
        page = self._messages.list_messages(
            session_id, owner_id, None, version + 1, 1, "user", "desc", run_id
        )
        return page.messages[0] if page.messages else None

    def _input_budget(self, current_input: Any, policy: dict[str, Any]):
        context_window = self._context_window(policy)
        input_tokens = self._tokens.count_messages([self._current_message(current_input)])
        return context_window, input_tokens, self._history_budget(
            context_window, input_tokens, policy
        )

    def _create_snapshot(
        self, session_id, run_id, version, policy, context_window,
        input_tokens, history, sources, used, reason, started_at, current_source,
        history_limit, summary, summary_tokens, omitted_reason, memories, memory_tokens,
    ) -> ContextSnapshot:
        source_ids = self._source_ids(summary, sources, current_source)
        return ContextSnapshot(
            session_id=session_id, run_id=run_id,
            conversation_version=version,
            generated_at=datetime.now(timezone.utc),
            policy_version=str(policy.get("policy_version") or "session-context-v1"),
            context_window_tokens=context_window,
            input_tokens=input_tokens, history_tokens=used,
            conversation_history=tuple(history),
            source_message_ids=source_ids,
            summary_id=summary.summary_id if summary else None,
            summary_coverage_start_sequence=summary.coverage_start_sequence if summary else None,
            summary_coverage_end_sequence=summary.coverage_end_sequence if summary else None,
            session_summary=summary.summary_text if summary else None,
            summary_omitted_reason=omitted_reason,
            relevant_memories=tuple(memories),
            memory_ids=tuple(item["memory_id"] for item in memories),
            memory_sources=tuple({
                key: item[key] for key in (
                    "memory_id", "source_id", "source_type", "source_chunk_ids",
                    "source_message_ids", "score",
                )
            } for item in memories),
            truncation_reason=reason,
            **self._snapshot_metrics(started_at, input_tokens, used, summary_tokens, memory_tokens),
            context_policy={"mode": policy.get("mode", "continue"), "history_limit": history_limit},
        )


    def _resolve_memories(self, current_input, owner_id, session_id, budget, history_limit, recent_context):
        if self._memory_context is None or history_limit == 0 or budget < 1:
            return (), 0
        query = self._current_message(current_input)["content"]
        try:
            task_plan = current_input.get("task_plan") if isinstance(current_input, dict) else None
            records = self._memory_context.retrieve(
                query, owner_id, session_id, task_plan=task_plan,
                recent_context=recent_context, token_budget=budget,
            )
        except Exception as error:
            logger.warning("Session memory retrieval failed", extra={"session_id": session_id, "error_type": type(error).__name__})
            return (), 0
        return self._select_memories(records, budget)

    def _select_memories(self, records, budget):
        selected, used = [], 0
        for record in records:
            item = {key: record[key] for key in ("memory_id", "source_id", "source_type", "source_chunk_ids", "source_message_ids", "content", "score")}
            cost = self._tokens.count_messages([{"role": "assistant", "content": item["content"]}])
            if used + cost > budget:
                continue
            selected.append(item)
            used += cost
        return tuple(selected), used

    @staticmethod
    def _source_ids(summary, history_sources, current_source):
        summary_sources = summary.source_message_ids if summary else ()
        return tuple(dict.fromkeys((*summary_sources, *history_sources, *([current_source] if current_source else []))))

    @staticmethod
    def _snapshot_metrics(started_at, input_tokens, history_tokens, summary_tokens, memory_tokens):
        return {
            "assembly_duration_ms": max(0.0, (time.perf_counter() - started_at) * 1000),
            "token_breakdown": {
                "input": input_tokens,
                "history": history_tokens,
                "summary": summary_tokens,
                "memory": memory_tokens,
            },
            "consistency_strategy": "fixed_read",
        }

    def _select_history(self, messages, run_id: str, budget: int, max_messages: int):
        selected, sources, used = [], [], 0
        token_truncated = message_truncated = False
        for message in reversed(messages):
            if len(selected) >= max_messages:
                break
            if not self._is_history_message(message, run_id):
                continue
            used, token_truncated, message_truncated = self._append_history(
                message, budget, selected, sources, used
            )
            if token_truncated or message_truncated:
                break
        return list(reversed(selected)), list(reversed(sources)), used, token_truncated, message_truncated

    @staticmethod
    def _is_history_message(message, run_id):
        return message.run_id != run_id and message.role.value in {"user", "assistant"}

    def _append_history(self, message, budget, selected, sources, used):
        item = self._history_item(message)
        cost = self._tokens.count_messages([item])
        if used + cost <= budget:
            selected.append(item)
            sources.append(message.message_id)
            return used + cost, False, False
        partial = self._truncate_history_item(item, budget - used)
        if partial is None:
            return used, True, False
        partial_cost = self._tokens.count_messages([partial])
        if used + partial_cost > budget:
            return used, True, False
        selected.append(partial)
        sources.append(message.message_id)
        return used + partial_cost, False, True

    def _truncate_history_item(self, message, budget):
        truncator = getattr(self._tokens, "truncate_message", None)
        if budget < 1 or not callable(truncator):
            return None
        try:
            return truncator(message, budget)
        except Exception as error:
            logger.warning("History message truncation failed", extra={"error_type": type(error).__name__})
            return None

    @staticmethod
    def _history_limit(policy: dict[str, Any]) -> int:
        mode = policy.get("mode", "continue")
        if mode not in {"continue", "current_only", "window"}:
            raise ValueError("context policy mode is invalid")
        if mode == "current_only":
            return 0
        if mode == "continue":
            return 100
        limit = policy.get("history_limit", 100)
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 100:
            raise ValueError("history_limit must be between 1 and 100")
        return limit

    @staticmethod
    def _truncation_reason(
        messages, run_id, history_limit, token_truncated, has_more, message_truncated
    ):
        if history_limit == 0:
            return "policy_current_only"
        if message_truncated:
            return "message_truncated"
        if token_truncated:
            return "token_budget"
        available = sum(
            item.role.value in {"user", "assistant"} and item.run_id != run_id
            for item in messages
        )
        return "history_window" if has_more or available > history_limit else None

    @staticmethod
    def _history_item(message) -> dict[str, str]:
        return {
            "message_id": message.message_id,
            "sequence": message.sequence,
            "role": message.role.value,
            "content": message.content,
        }

    def _context_window(self, policy: dict[str, Any]) -> int:
        value = policy.get("context_window_tokens") or self._tokens.context_window()
        if isinstance(value, bool) or not isinstance(value, int) or value < 2:
            raise ValueError("context_window_tokens must be an integer greater than one")
        return value

    @staticmethod
    def _history_budget(context_window: int, input_tokens: int, policy: dict[str, Any]) -> int:
        reserve = policy.get("reserved_tokens", 1024)
        if isinstance(reserve, bool) or not isinstance(reserve, int) or reserve < 0:
            raise ValueError("reserved_tokens must be a non-negative integer")
        budget = context_window - reserve - input_tokens
        if budget < 0:
            raise ValueError("Current user input exceeds the available context token budget")
        return budget

    @staticmethod
    def _current_message(current_input: Any) -> dict[str, str]:
        if isinstance(current_input, list):
            current_input = next(
                (item.get("content") for item in reversed(current_input)
                 if isinstance(item, dict) and item.get("role") == "user"),
                None,
            )
        if current_input is None:
            raise ValueError("Current Run input must contain a user message")
        content = current_input if isinstance(current_input, str) else json.dumps(
            current_input, ensure_ascii=False, separators=(",", ":"), default=str
        )
        return {"role": "user", "content": content}

    @staticmethod
    def _validate_request(
        session_id: str, run_id: str, owner_id: str, policy: dict[str, Any]
    ) -> None:
        values = (session_id, run_id, owner_id)
        if any(not isinstance(value, str) or not value.strip() for value in values):
            raise ValueError("session_id, run_id and owner_id are required")
        if not isinstance(policy, dict):
            raise ValueError("runtime_policy must be a dictionary")
