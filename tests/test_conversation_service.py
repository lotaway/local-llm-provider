from datetime import datetime, timezone
from unittest.mock import Mock

import pytest

from application.conversation.service import ConversationMessageService
from domain.conversation.message import (
    ConversationMessageContentType,
    ConversationMessageDraft,
    ConversationMessageRole,
    ConversationMessageVisibility,
)
from domain.conversation.ports import ConversationMessagePage


def build_draft(**overrides):
    values = {
        "session_id": "session-1",
        "owner_id": "owner-1",
        "role": ConversationMessageRole.USER,
        "content": "hello",
        "content_type": ConversationMessageContentType.TEXT,
        "visibility": ConversationMessageVisibility.USER,
        "idempotency_key": "request-1",
    }
    values.update(overrides)
    return ConversationMessageDraft(**values)


def test_append_delegates_to_repository():
    repository = Mock()
    service = ConversationMessageService(repository)
    draft = build_draft()

    service.append(draft)

    repository.append.assert_called_once_with(draft)


def test_list_messages_validates_and_delegates_owner_scope():
    repository = Mock()
    repository.list_messages.return_value = ConversationMessagePage((), False, None)
    service = ConversationMessageService(repository)

    result = service.list_messages("session-1", "owner-1", after_sequence=2, limit=10)

    assert result.has_more is False
    repository.list_messages.assert_called_once_with(
        "session-1", "owner-1", 2, None, 10, None
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"session_id": "", "owner_id": "owner-1"},
        {"session_id": "session-1", "owner_id": ""},
        {"session_id": "session-1", "owner_id": "owner-1", "after_sequence": -1},
        {"session_id": "session-1", "owner_id": "owner-1", "before_sequence": 0},
        {"session_id": "session-1", "owner_id": "owner-1", "limit": 101},
        {"session_id": "session-1", "owner_id": "owner-1", "limit": True},
    ],
)
def test_list_messages_rejects_invalid_query(kwargs):
    repository = Mock()
    service = ConversationMessageService(repository)

    with pytest.raises(ValueError):
        service.list_messages(**kwargs)


def test_range_query_uses_inclusive_sequence_boundaries():
    repository = Mock()
    repository.list_messages.return_value = ConversationMessagePage((), False, None)
    service = ConversationMessageService(repository)

    service.messages_in_range("session-1", "owner-1", 3, 8)

    repository.list_messages.assert_called_once_with(
        "session-1", "owner-1", 2, 9, 100, None
    )
