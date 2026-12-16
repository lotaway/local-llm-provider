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


def test_conversation_mongo_operations_use_bounded_timeouts(monkeypatch):
    from types import SimpleNamespace
    from bootstrap.container import Container

    options = {}

    class MongoClient:
        def __init__(self, uri, **kwargs):
            options.update(kwargs)

    monkeypatch.setattr("pymongo.MongoClient", MongoClient)
    monkeypatch.setenv("CONVERSATION_STORE_TIMEOUT_SECONDS", "3")
    container = Container(SimpleNamespace(
        rag=SimpleNamespace(mongo_uri="mongodb://localhost:27017")
    ))

    container.mongo_client()

    assert options == {
        "serverSelectionTimeoutMS": 3000,
        "connectTimeoutMS": 3000,
        "socketTimeoutMS": 3000,
        "waitQueueTimeoutMS": 3000,
    }
