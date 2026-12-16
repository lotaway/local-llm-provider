from datetime import datetime, timezone

import pytest

from domain.conversation.summary import SessionSummary, SummaryAssertion


def assertion(source="message-1"):
    return SummaryAssertion(
        content="The user prefers concise responses",
        source_message_ids=(source,),
        confidence=0.95,
    )


def summary(**overrides):
    values = {
        "summary_id": "summary-1",
        "session_id": "session-1",
        "owner_id": "owner-1",
        "owner_type": "user",
        "version": 1,
        "schema_version": 1,
        "coverage_start_sequence": 1,
        "coverage_end_sequence": 3,
        "source_message_ids": ("message-1", "message-2", "message-3"),
        "summary_text": "Stable user preferences and current task state",
        "facts": (assertion(),),
        "preferences": (),
        "open_tasks": (),
        "uncertainties": (),
        "model_id": "model-1",
        "prompt_version": "session-summary-v1",
        "idempotency_key": "session-1:3:v1",
        "generated_at": datetime.now(timezone.utc),
    }
    values.update(overrides)
    return SessionSummary(**values)


def test_session_summary_preserves_typed_sections_and_provenance():
    result = summary()

    assert result.facts[0].source_message_ids == ("message-1",)
    assert result.preferences == ()
    assert result.open_tasks == ()
    assert result.uncertainties == ()
    assert result.coverage_start_sequence == 1
    assert result.coverage_end_sequence == 3


def test_session_summary_rejects_assertions_outside_source_coverage():
    with pytest.raises(ValueError, match="outside its coverage"):
        summary(facts=(assertion("message-9"),))


def test_session_summary_rejects_invalid_sequence_range():
    with pytest.raises(ValueError, match="coverage sequence range"):
        summary(coverage_start_sequence=4, coverage_end_sequence=3)


def test_summary_assertion_rejects_invalid_confidence_and_missing_sources():
    with pytest.raises(ValueError, match="confidence"):
        SummaryAssertion("Uncertain statement", ("message-1",), 1.1)

    with pytest.raises(ValueError, match="source message IDs"):
        SummaryAssertion("Unsupported statement", (), 0.5)


def test_session_summary_rejects_naive_generation_time():
    with pytest.raises(ValueError, match="timezone-aware"):
        summary(generated_at=datetime(2026, 12, 15))

def test_session_summary_freezes_section_inputs():
    facts = [assertion()]
    result = summary(facts=facts)
    facts.clear()

    assert len(result.facts) == 1
    assert isinstance(result.facts, tuple)


def test_later_summary_version_must_link_the_previous_version():
    with pytest.raises(ValueError, match="superseded version"):
        summary(version=2)


def test_session_summary_rejects_oversized_summary_text():
    with pytest.raises(ValueError, match="summary text exceeds"):
        summary(summary_text="x" * 65537)


def test_session_summary_rejects_excessive_assertion_count():
    with pytest.raises(ValueError, match="assertion count exceeds"):
        summary(facts=tuple(assertion() for _ in range(101)))


def test_session_summary_rejects_oversized_assertion_content():
    with pytest.raises(ValueError, match="assertion content exceeds"):
        assertion_value = SummaryAssertion("x" * 4097, ("message-1",), 0.9)
