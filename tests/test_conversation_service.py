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



def test_get_by_idempotency_key_delegates_owner_scope():
    repository = Mock()
    service = ConversationMessageService(repository)

    service.get_by_idempotency_key("session-1", "owner-1", "request-1")

    repository.get_by_idempotency_key.assert_called_once_with(
        "session-1", "owner-1", "request-1"
    )


def test_list_messages_validates_and_delegates_owner_scope():
    repository = Mock()
    repository.list_messages.return_value = ConversationMessagePage((), False, None)
    service = ConversationMessageService(repository)

    result = service.list_messages("session-1", "owner-1", after_sequence=2, limit=10)

    assert result.has_more is False
    repository.list_messages.assert_called_once_with(
        "session-1", "owner-1", 2, None, 10, "user", "asc", None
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
        {"session_id": "session-1", "owner_id": "owner-1", "visibility": "secret"},
        {"session_id": "session-1 ", "owner_id": "owner-1"},
        {"session_id": "session-1", "owner_id": "owner-1", "direction": "sideways"},
        {"session_id": "session-1", "owner_id": "owner-1", "direction": []},
        {"session_id": "session-1", "owner_id": "owner-1", "run_id": ""},
    ],
)
def test_list_messages_rejects_invalid_query(kwargs):
    repository = Mock()
    service = ConversationMessageService(repository)

    with pytest.raises(ValueError):
        service.list_messages(**kwargs)



def test_list_messages_delegates_direction_and_run_filter():
    repository = Mock()
    repository.list_messages.return_value = ConversationMessagePage((), False, None)
    service = ConversationMessageService(repository)

    service.list_messages(
        "session-1", "owner-1", before_sequence=20,
        direction="desc", run_id="run-1",
    )

    repository.list_messages.assert_called_once_with(
        "session-1", "owner-1", None, 20, 50, "user", "desc", "run-1"
    )


def test_range_query_uses_inclusive_sequence_boundaries():
    repository = Mock()
    repository.list_messages.return_value = ConversationMessagePage((), False, None)
    service = ConversationMessageService(repository)

    service.messages_in_range("session-1", "owner-1", 3, 8)

    repository.list_messages.assert_called_once_with(
        "session-1", "owner-1", 2, 9, 100, "user", "asc", None
    )



def test_latest_sequence_delegates_owner_scope():
    repository = Mock()
    repository.latest_sequence.return_value = 12
    service = ConversationMessageService(repository)

    assert service.latest_sequence("session-1", "owner-1") == 12
    repository.latest_sequence.assert_called_once_with("session-1", "owner-1")


def test_recent_messages_requests_user_visible_latest_window():
    repository = Mock()
    repository.recent_messages.return_value = ()
    service = ConversationMessageService(repository)

    assert service.recent_messages("session-1", "owner-1", 12) == ()
    repository.recent_messages.assert_called_once_with("session-1", "owner-1", 12, "user")


def test_container_resolves_service_from_repository_override():
    from bootstrap.container import Container
    from domain.conversation.ports import ConversationMessageRepository

    repository = Mock()
    container = Container()
    container.register_override(ConversationMessageRepository, repository)

    assert container.conversation_message_service()._repository is repository
