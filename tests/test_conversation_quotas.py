import pytest

from application.conversation.service import ConversationMessageService
from domain.conversation.message import (
    ConversationMessageContentType,
    ConversationMessageDraft,
    ConversationMessageRole,
    ConversationMessageVisibility,
)


class Repository:
    def append(self, draft):
        return draft


def draft(content, metadata=None):
    return ConversationMessageDraft(
        session_id="session-1",
        owner_id="owner-1",
        role=ConversationMessageRole.USER,
        content=content,
        content_type=ConversationMessageContentType.TEXT,
        visibility=ConversationMessageVisibility.USER,
        idempotency_key="message-1",
        metadata=metadata or {},
    )


def test_conversation_service_rejects_oversized_message_content():
    service = ConversationMessageService(Repository(), max_content_bytes=1024)

    with pytest.raises(ValueError, match="conversation_message_size_exceeded"):
        service.append(draft("x" * 1025))


def test_conversation_service_rejects_oversized_metadata():
    service = ConversationMessageService(Repository(), max_metadata_bytes=1024)

    with pytest.raises(ValueError, match="conversation_metadata_size_exceeded"):
        service.append(draft("safe", {"description": "x" * 1100}))


def test_conversation_service_accepts_content_at_configured_limit():
    service = ConversationMessageService(Repository(), max_content_bytes=1024)

    stored = service.append(draft("x" * 1024))

    assert len(stored.content.encode("utf-8")) == 1024
