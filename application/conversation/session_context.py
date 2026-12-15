from datetime import datetime, timezone
import json
import time
from typing import Any, Protocol

from application.conversation.context_snapshot import ContextSnapshot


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
    def __init__(self, message_service: Any, token_counter: TokenCounter):
        self._messages = message_service
        self._tokens = token_counter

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
        version = self._messages.latest_sequence(session_id, owner_id)
        page = self._messages.list_messages(
            session_id, owner_id, None, version + 1, 100, "user", "desc", None
        )
        current = self._messages.list_messages(
            session_id, owner_id, None, version + 1, 1, "user", "desc", run_id
        )
        messages = tuple(reversed(page.messages))
        history, sources, used, truncated = self._select_history(messages, run_id, budget)
        current_source = current.messages[0].message_id if current.messages else None
        return self._create_snapshot(
            session_id, run_id, version, policy, context_window, input_tokens,
            history, sources, used, truncated, started_at, current_source,
        )

    def _input_budget(self, current_input: Any, policy: dict[str, Any]):
        context_window = self._context_window(policy)
        input_tokens = self._tokens.count_messages([self._current_message(current_input)])
        return context_window, input_tokens, self._history_budget(
            context_window, input_tokens, policy
        )

    def _create_snapshot(
        self, session_id, run_id, version, policy, context_window,
        input_tokens, history, sources, used, truncated, started_at, current_source,
    ) -> ContextSnapshot:
        if current_source:
            sources.append(current_source)
        return ContextSnapshot(
            session_id=session_id, run_id=run_id,
            conversation_version=version,
            generated_at=datetime.now(timezone.utc),
            policy_version=str(policy.get("policy_version") or "session-context-v1"),
            context_window_tokens=context_window,
            input_tokens=input_tokens, history_tokens=used,
            conversation_history=tuple(history),
            source_message_ids=tuple(sources),
            truncation_reason="token_budget" if truncated else None,
            **self._snapshot_metrics(started_at, input_tokens, used),
        )

    @staticmethod
    def _snapshot_metrics(started_at: float, input_tokens: int, history_tokens: int) -> dict[str, Any]:
        return {
            "assembly_duration_ms": max(0.0, (time.perf_counter() - started_at) * 1000),
            "token_breakdown": {
                "input": input_tokens,
                "history": history_tokens,
                "summary": 0,
                "memory": 0,
            },
            "consistency_strategy": "fixed_read",
        }

    def _select_history(self, messages, run_id: str, budget: int):
        selected = []
        sources = []
        used = 0
        truncated = False
        for message in reversed(messages):
            if message.run_id == run_id or message.role.value not in {"user", "assistant"}:
                continue
            item = self._history_item(message)
            cost = self._tokens.count_messages([item])
            if used + cost > budget:
                truncated = True
                break
            selected.append(item)
            sources.append(message.message_id)
            used += cost
        selected.reverse()
        sources.reverse()
        return selected, sources, used, truncated

    @staticmethod
    def _current_source(messages, run_id: str) -> str | None:
        current = next(
            (message for message in reversed(messages)
             if message.run_id == run_id and message.role.value == "user"),
            None,
        )
        return current.message_id if current is not None else None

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
