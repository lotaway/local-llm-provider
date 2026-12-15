from dataclasses import FrozenInstanceError
from datetime import datetime, timezone

import pytest

from domain.conversation.message import (
    ConversationMessage,
    ConversationMessageContentType,
    ConversationMessageRole,
    ConversationMessageStatus,
    ConversationMessageVisibility,
)
from repositories.conversation_message_record import (
    MESSAGE_RECORD_SCHEMA_VERSION,
    build_conversation_message_record,
)


def build_message(**overrides):
    values = {
        "message_id": "message-1",
        "session_id": "session-1",
        "owner_id": "owner-1",
        "sequence": 1,
        "role": ConversationMessageRole.USER,
        "content": "hello",
        "content_type": ConversationMessageContentType.TEXT,
        "visibility": ConversationMessageVisibility.USER,
        "status": ConversationMessageStatus.COMMITTED,
        "idempotency_key": "request-1",
        "created_at": datetime(2026, 1, 1, tzinfo=timezone.utc),
    }
    values.update(overrides)
    return ConversationMessage(**values)


@pytest.mark.parametrize(
    "field,value",
    [
        ("message_id", ""),
        ("session_id", " "),
        ("owner_id", ""),
        ("idempotency_key", ""),
        ("content", ""),
        ("sequence", 0),
        ("sequence", True),
        ("run_id", 1),
        ("run_id", " run-1 "),
    ],
)
def test_message_rejects_invalid_required_values(field, value):
    with pytest.raises(ValueError):
        build_message(**{field: value})


def test_message_preserves_domain_fields():
    message = build_message(run_id="run-1", metadata={"source": "api"})

    assert message.message_id == "message-1"
    assert message.session_id == "session-1"
    assert message.owner_id == "owner-1"
    assert message.sequence == 1
    assert message.run_id == "run-1"
    assert message.metadata["source"] == "api"


def test_message_requires_timezone_aware_timestamp():
    with pytest.raises(ValueError):
        build_message(created_at=datetime(2026, 1, 1))


def test_message_normalizes_timestamp_to_utc():
    timestamp = datetime.fromisoformat("2026-01-01T08:00:00+08:00")

    assert build_message(created_at=timestamp).created_at == datetime(2026, 1, 1, tzinfo=timezone.utc)


def test_message_requires_declared_enum_values():
    with pytest.raises(ValueError):
        build_message(role="user")
    with pytest.raises(ValueError):
        build_message(role=ConversationMessageVisibility.USER)


@pytest.mark.parametrize("content", ["{invalid", '"text"', "null"])
def test_structured_content_must_be_a_json_object_or_array(content):
    with pytest.raises(ValueError):
        build_message(content=content, content_type=ConversationMessageContentType.JSON)


def test_metadata_is_copied_and_read_only():
    source = {"source": "api"}
    message = build_message(metadata=source)
    source["source"] = "changed"

    assert message.metadata["source"] == "api"
    with pytest.raises(TypeError):
        message.metadata["source"] = "changed"


@pytest.mark.parametrize("metadata", [None, {"nested": {"key": "value"}}, {"score": float("nan")}])
def test_metadata_rejects_invalid_values(metadata):
    with pytest.raises(ValueError):
        build_message(metadata=metadata)


def test_message_status_transition_returns_a_new_message():
    message = build_message(status=ConversationMessageStatus.PENDING)
    updated = message.with_status(ConversationMessageStatus.COMMITTED)

    assert message.status is ConversationMessageStatus.PENDING
    assert updated.status is ConversationMessageStatus.COMMITTED
    assert updated.message_id == message.message_id
    with pytest.raises(ValueError):
        updated.with_status(ConversationMessageStatus.REJECTED)
    with pytest.raises(ValueError):
        message.with_status([])
    with pytest.raises(FrozenInstanceError):
        message.status = ConversationMessageStatus.COMMITTED


def test_message_record_has_stable_storage_fields():
    message = build_message(metadata={"source": "api"})
    record = build_conversation_message_record(message)

    assert record["_id"] == message.message_id
    assert record["schema_version"] == MESSAGE_RECORD_SCHEMA_VERSION
    assert record["session_id"] == message.session_id
    assert record["owner_id"] == message.owner_id
    assert record["sequence"] == message.sequence
    assert record["role"] == "user"
    assert record["content"] == "hello"
    assert record["metadata"] == {"source": "api"}
