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


def test_message_preserves_domain_fields():
    message = build_message(run_id="run-1", metadata={"source": "api"})

    assert message.message_id == "message-1"
    assert message.session_id == "session-1"
    assert message.sequence == 1
    assert message.run_id == "run-1"
    assert message.metadata["source"] == "api"


@pytest.mark.parametrize(
    "field,value",
    [
        ("message_id", ""),
        ("session_id", " "),
        ("idempotency_key", ""),
        ("content", ""),
        ("sequence", 0),
        ("sequence", True),
    ],
)
def test_message_rejects_invalid_required_values(field, value):
    with pytest.raises(ValueError):
        build_message(**{field: value})


def test_message_requires_timezone_aware_timestamp():
    with pytest.raises(ValueError):
        build_message(created_at=datetime(2026, 1, 1))


def test_message_requires_declared_enum_values():
    with pytest.raises(ValueError):
        build_message(role="user")


def test_metadata_is_copied_and_read_only():
    source = {"source": "api"}
    message = build_message(metadata=source)
    source["source"] = "changed"

    assert message.metadata["source"] == "api"
    with pytest.raises(TypeError):
        message.metadata["source"] = "changed"


def test_metadata_rejects_nested_values_and_non_finite_numbers():
    with pytest.raises(ValueError):
        build_message(metadata={"nested": {"key": "value"}})
    with pytest.raises(ValueError):
        build_message(metadata={"score": float("nan")})


def test_message_status_transition_returns_a_new_message():
    message = build_message()
    updated = message.with_status(ConversationMessageStatus.REJECTED)

    assert message.status is ConversationMessageStatus.COMMITTED
    assert updated.status is ConversationMessageStatus.REJECTED
    assert updated.message_id == message.message_id
    with pytest.raises(FrozenInstanceError):
        message.status = ConversationMessageStatus.REJECTED


def test_message_record_has_stable_storage_fields():
    message = build_message(metadata={"source": "api"})
    record = build_conversation_message_record(message)

    assert record["_id"] == message.message_id
    assert record["schema_version"] == MESSAGE_RECORD_SCHEMA_VERSION
    assert record["session_id"] == message.session_id
    assert record["sequence"] == message.sequence
    assert record["role"] == "user"
    assert record["content"] == "hello"
    assert record["metadata"] == {"source": "api"}
