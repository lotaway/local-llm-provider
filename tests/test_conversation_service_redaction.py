from domain.conversation.message import (
    ConversationMessageContentType,
    ConversationMessageDraft,
    ConversationMessageRole,
    ConversationMessageVisibility,
)
from application.conversation.service import ConversationMessageService


class Repository:
    def __init__(self):
        self.drafts = []

    def append(self, draft):
        self.drafts.append(draft)
        return draft


def build_draft(content, content_type=ConversationMessageContentType.TEXT, metadata=None):
    return ConversationMessageDraft(
        session_id="session-1",
        owner_id="owner-1",
        role=ConversationMessageRole.USER,
        content=content,
        content_type=content_type,
        visibility=ConversationMessageVisibility.USER,
        idempotency_key="request-1",
        metadata=metadata or {},
    )


def test_message_service_redacts_secrets_before_repository_persistence():
    repository = Repository()
    service = ConversationMessageService(repository)

    stored = service.append(build_draft(
        "use apiKey=raw-secret-value",
        metadata={"refreshToken": "refresh-secret"},
    ))

    assert stored.content == "use apiKey=[REDACTED]"
    assert stored.metadata["refreshToken"] == "[REDACTED]"
    assert repository.drafts[0] == stored


def test_message_service_redacts_structured_secret_values_without_invalidating_json():
    repository = Repository()
    service = ConversationMessageService(repository)

    stored = service.append(build_draft(
        '{"apiKey":"raw-secret-value","safe":"value"}',
        ConversationMessageContentType.JSON,
    ))

    import json
    payload = json.loads(stored.content)

    assert payload == {"apiKey": "[REDACTED]", "safe": "value"}
