from dataclasses import replace

from domain.conversation.summary import SessionSummary
from domain.sensitive_data import redact_persisted_text
from domain.conversation.summary_errors import SessionSummaryConflict, SessionSummaryNotFound
from domain.conversation.summary_ports import SessionSummaryRepository


class SessionSummaryService:
    def __init__(self, repository: SessionSummaryRepository):
        self._repository = repository

    def next_version(self, session_id: str, owner_id: str) -> int:
        return self._repository.next_version(session_id, owner_id)

    def create_version(self, summary: SessionSummary) -> SessionSummary:
        summary = self._redacted(summary)
        existing = self._repository.get_by_idempotency(
            summary.session_id, summary.owner_id, summary.idempotency_key
        )
        if existing is not None:
            return self._resolve_replay(existing, summary)
        return self._repository.create_version(summary)

    def get_active(self, session_id: str, owner_id: str, sequence: int):
        return self._repository.get_active(session_id, owner_id, sequence)

    def get_version(self, summary_id: str, owner_id: str):
        return self._repository.get_version(summary_id, owner_id)

    def activate(
        self, summary: SessionSummary, expected_active_id: str | None
    ) -> SessionSummary:
        created = self.create_version(summary)
        current = self._repository.get_active(
            summary.session_id, summary.owner_id, 2**63 - 1
        )
        if current is not None and current.summary_id == created.summary_id:
            return created
        activated = self._repository.compare_and_set_active(
            summary.session_id, summary.owner_id, expected_active_id, created.summary_id
        )
        if not activated:
            raise SessionSummaryConflict("Active Session Summary changed during activation")
        return created

    def rollback(
        self, session_id: str, owner_id: str, target_id: str, expected_active_id: str
    ) -> SessionSummary:
        target = self._repository.get_version(target_id, owner_id)
        self._validate_rollback_target(target, session_id)
        current = self._repository.get_active(session_id, owner_id, 2**63 - 1)
        if current is not None and current.summary_id == target.summary_id:
            return target
        activated = self._repository.compare_and_set_active(
            session_id, owner_id, expected_active_id, target.summary_id
        )
        if not activated:
            raise SessionSummaryConflict("Active Session Summary changed during rollback")
        return target

    def list_versions(self, session_id: str, owner_id: str, limit: int = 20):
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 100:
            raise ValueError("summary version limit must be between 1 and 100")
        return self._repository.list_versions(session_id, owner_id, limit)

    @staticmethod
    def _redacted(summary: SessionSummary) -> SessionSummary:
        redact_assertions = lambda values: tuple(
            replace(item, content=redact_persisted_text(item.content))
            for item in values
        )
        return replace(
            summary,
            summary_text=redact_persisted_text(summary.summary_text),
            facts=redact_assertions(summary.facts),
            preferences=redact_assertions(summary.preferences),
            open_tasks=redact_assertions(summary.open_tasks),
            uncertainties=redact_assertions(summary.uncertainties),
        )

    @staticmethod
    def _resolve_replay(existing: SessionSummary, requested: SessionSummary) -> SessionSummary:
        if existing.idempotency_key != requested.idempotency_key:
            raise SessionSummaryConflict("Summary idempotency key mismatch")
        fields = (
            "coverage_start_sequence", "coverage_end_sequence",
            "source_message_ids", "model_id", "prompt_version", "supersedes_id",
        )
        if any(getattr(existing, field) != getattr(requested, field) for field in fields):
            raise SessionSummaryConflict("Summary idempotency payload mismatch")
        return existing

    @staticmethod
    def _validate_rollback_target(target, session_id: str) -> None:
        if target is None or target.session_id != session_id:
            raise SessionSummaryNotFound("Session Summary version not found")
