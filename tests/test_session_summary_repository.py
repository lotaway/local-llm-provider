from datetime import datetime, timezone

import pytest

from domain.conversation.summary import SessionSummary, SummaryAssertion
from infrastructure.conversation.mongo_summary_repository import MongoSessionSummaryRepository


def build_summary():
    return SessionSummary(
        summary_id="summary-1",
        session_id="session-1",
        owner_id="owner-1",
        owner_type="user",
        version=1,
        schema_version=1,
        coverage_start_sequence=1,
        coverage_end_sequence=2,
        source_message_ids=("message-1", "message-2"),
        summary_text="User prefers concise answers",
        facts=(SummaryAssertion("A verified fact", ("message-1",), 0.9),),
        preferences=(),
        open_tasks=(),
        uncertainties=(),
        model_id="model-1",
        prompt_version="summary-v1",
        idempotency_key="session-1:2:summary-v1",
        generated_at=datetime.now(timezone.utc),
    )


def test_summary_document_roundtrip_restores_timezone_and_typed_sections():
    summary = build_summary()
    document = MongoSessionSummaryRepository._to_document(summary)
    document["generated_at"] = document["generated_at"].replace(tzinfo=None)

    restored = MongoSessionSummaryRepository._from_document(document)

    assert restored == summary
    assert restored.generated_at.tzinfo is not None
    assert restored.facts[0].source_message_ids == ("message-1",)


def test_active_pointer_compare_and_set_requires_expected_value():
    query = MongoSessionSummaryRepository._active_pointer_query(
        "session-1", "owner-1", "summary-1"
    )

    assert query == {
        "session_id": "session-1",
        "owner_id": "owner-1",
        "active_summary_id": "summary-1",
    }


def test_first_active_pointer_creation_requires_no_existing_pointer():
    query = MongoSessionSummaryRepository._active_pointer_query(
        "session-1", "owner-1", None
    )

    assert query["active_summary_id"] == {"$exists": False}


def test_summary_version_limit_is_bounded():
    with pytest.raises(ValueError):
        MongoSessionSummaryRepository._validate_limit(0)

    with pytest.raises(ValueError):
        MongoSessionSummaryRepository._validate_limit(101)
