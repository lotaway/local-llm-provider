from dataclasses import dataclass
from datetime import datetime
from typing import Sequence


@dataclass(frozen=True, slots=True)
class SummaryAssertion:
    content: str
    source_message_ids: tuple[str, ...]
    confidence: float

    def __post_init__(self) -> None:
        if not self.content.strip():
            raise ValueError("summary assertion content is required")
        if not self.source_message_ids or len(set(self.source_message_ids)) != len(self.source_message_ids):
            raise ValueError("summary assertion requires unique source message IDs")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("summary assertion confidence must be between zero and one")


@dataclass(frozen=True, slots=True)
class SessionSummary:
    summary_id: str
    session_id: str
    owner_id: str
    owner_type: str
    version: int
    schema_version: int
    coverage_start_sequence: int
    coverage_end_sequence: int
    source_message_ids: tuple[str, ...]
    summary_text: str
    facts: tuple[SummaryAssertion, ...]
    preferences: tuple[SummaryAssertion, ...]
    open_tasks: tuple[SummaryAssertion, ...]
    uncertainties: tuple[SummaryAssertion, ...]
    model_id: str
    prompt_version: str
    idempotency_key: str
    generated_at: datetime
    supersedes_id: str | None = None

    def __post_init__(self) -> None:
        self._validate_identity()
        self._validate_coverage()
        self._validate_sources()
        self._validate_provenance()

    def _validate_identity(self) -> None:
        values = (
            self.summary_id, self.session_id, self.owner_id, self.owner_type,
            self.summary_text, self.model_id, self.prompt_version, self.idempotency_key,
        )
        if any(not isinstance(value, str) or not value.strip() for value in values):
            raise ValueError("summary identity and provenance fields are required")
        if self.version < 1 or self.schema_version < 1:
            raise ValueError("summary versions must be positive integers")

    def _validate_coverage(self) -> None:
        if self.coverage_start_sequence < 1 or self.coverage_end_sequence < self.coverage_start_sequence:
            raise ValueError("summary coverage sequence range is invalid")
        if self.generated_at.tzinfo is None:
            raise ValueError("summary generated_at must be timezone-aware")
        if self.supersedes_id == self.summary_id:
            raise ValueError("summary cannot supersede itself")

    def _validate_sources(self) -> None:
        if not self.source_message_ids or len(set(self.source_message_ids)) != len(self.source_message_ids):
            raise ValueError("summary requires unique source message IDs")
        source_ids = set(self.source_message_ids)
        assertions: Sequence[SummaryAssertion] = (
            self.facts + self.preferences + self.open_tasks + self.uncertainties
        )
        if any(not set(item.source_message_ids).issubset(source_ids) for item in assertions):
            raise ValueError("summary assertion references a message outside its coverage")

    def _validate_provenance(self) -> None:
        sections = (self.facts, self.preferences, self.open_tasks, self.uncertainties)
        if any(not isinstance(item, SummaryAssertion) for section in sections for item in section):
            raise ValueError("summary sections must contain SummaryAssertion values")
