from dataclasses import replace
from datetime import datetime, timezone

import pytest

from application.conversation.summary_service import SessionSummaryService
from domain.conversation.summary import SessionSummary, SummaryAssertion
from domain.conversation.summary_errors import SessionSummaryConflict, SessionSummaryNotFound


class MemorySummaryRepository:
    def __init__(self):
        self.versions = {}
        self.active = {}
        self.counters = {}

    def next_version(self, session_id, owner_id):
        key = (session_id, owner_id)
        self.counters[key] = self.counters.get(key, 0) + 1
        return self.counters[key]

    def get_by_idempotency(self, session_id, owner_id, key):
        return next(
            (item for item in self.versions.values()
             if item.session_id == session_id and item.owner_id == owner_id
             and item.idempotency_key == key),
            None,
        )

    def create_version(self, summary):
        self.versions[summary.summary_id] = summary
        return summary

    def get_version(self, summary_id, owner_id):
        item = self.versions.get(summary_id)
        return item if item and item.owner_id == owner_id else None

    def get_active(self, session_id, owner_id, sequence):
        item = self.versions.get(self.active.get((session_id, owner_id)))
        while item and item.coverage_end_sequence > sequence:
            item = self.versions.get(item.supersedes_id)
        return item

    def list_versions(self, session_id, owner_id, limit):
        return tuple(sorted(
            (item for item in self.versions.values()
             if item.session_id == session_id and item.owner_id == owner_id),
            key=lambda item: item.version,
            reverse=True,
        )[:limit])

    def compare_and_set_active(self, session_id, owner_id, expected, next_id):
        key = (session_id, owner_id)
        if self.active.get(key) != expected:
            return False
        item = self.versions.get(next_id)
        if item is None or item.session_id != session_id or item.owner_id != owner_id:
            return False
        self.active[key] = next_id
        return True


def summary(summary_id, version, supersedes_id=None, end=3, key=None):
    return SessionSummary(
        summary_id=summary_id,
        session_id="session-1",
        owner_id="owner-1",
        owner_type="user",
        version=version,
        schema_version=1,
        coverage_start_sequence=1,
        coverage_end_sequence=end,
        source_message_ids=("message-1", "message-2"),
        summary_text=f"summary version {version}",
        facts=(),
        preferences=(),
        open_tasks=(),
        uncertainties=(),
        model_id="model-1",
        prompt_version="summary-v1",
        idempotency_key=key or f"summary:{version}",
        generated_at=datetime.now(timezone.utc),
        supersedes_id=supersedes_id,
    )


def build_service():
    repository = MemorySummaryRepository()
    return SessionSummaryService(repository), repository


def test_summary_activation_uses_compare_and_set_pointer():
    service, repository = build_service()
    first = summary("summary-1", 1)
    second = summary("summary-2", 2, "summary-1", end=8)

    service.activate(first, None)
    service.activate(second, "summary-1")

    assert repository.active[("session-1", "owner-1")] == "summary-2"
    assert service.get_active("session-1", "owner-1", 4).summary_id == "summary-1"
    assert service.get_active("session-1", "owner-1", 8).summary_id == "summary-2"


def test_summary_rollback_moves_active_pointer_without_mutating_versions():
    service, repository = build_service()
    first = summary("summary-1", 1)
    second = summary("summary-2", 2, "summary-1", end=8)
    service.activate(first, None)
    service.activate(second, "summary-1")

    restored = service.rollback("session-1", "owner-1", "summary-1", "summary-2")

    assert restored == first
    assert repository.active[("session-1", "owner-1")] == "summary-1"
    assert repository.versions["summary-2"] == second


def test_summary_activation_rejects_concurrent_pointer_change():
    service, _ = build_service()
    first = summary("summary-1", 1)

    with pytest.raises(SessionSummaryConflict):
        service.activate(first, "unexpected-active-id")


def test_summary_replay_returns_existing_version_for_same_sources():
    service, _ = build_service()
    first = summary("summary-1", 1, key="same-key")
    retry = summary("summary-retry", 1, key="same-key")

    assert service.create_version(first) == service.create_version(retry)


def test_summary_rollback_rejects_missing_or_foreign_version():
    service, _ = build_service()

    with pytest.raises(SessionSummaryNotFound):
        service.rollback("session-1", "owner-1", "missing", "active")

def test_summary_replay_rejects_different_source_coverage():
    service, _ = build_service()
    first = summary("summary-1", 1, key="same-key")
    retry = summary("summary-retry", 1, key="same-key")
    retry = replace(retry, source_message_ids=("message-9",))
    service.create_version(first)

    with pytest.raises(SessionSummaryConflict):
        service.create_version(retry)


def test_summary_persistence_redacts_secret_values_from_text_and_assertions():
    service, repository = build_service()
    value = replace(
        summary("summary-secret", 1),
        summary_text="apiKey=summary-secret-value",
        facts=(SummaryAssertion(
            content="accessToken=assertion-secret-value",
            source_message_ids=("message-1",),
            confidence=0.9,
        ),),
    )

    stored = service.create_version(value)

    assert "summary-secret-value" not in stored.summary_text
    assert stored.summary_text == "apiKey=[REDACTED]"
    assert "assertion-secret-value" not in stored.facts[0].content
    assert repository.versions["summary-secret"] == stored


def test_summary_version_query_limit_is_bounded():
    service, _ = build_service()

    with pytest.raises(ValueError, match="between 1 and 100"):
        service.list_versions("session-1", "owner-1", 101)
