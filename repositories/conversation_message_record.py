from domain.conversation.message import ConversationMessage


MESSAGE_RECORD_SCHEMA_VERSION = 1


def build_conversation_message_record(message: ConversationMessage) -> dict:
    return {
        "_id": message.message_id,
        "schema_version": MESSAGE_RECORD_SCHEMA_VERSION,
        "session_id": message.session_id,
        "owner_id": message.owner_id,
        "sequence": message.sequence,
        "run_id": message.run_id,
        "role": message.role.value,
        "content": message.content,
        "content_type": message.content_type.value,
        "visibility": message.visibility.value,
        "status": message.status.value,
        "idempotency_key": message.idempotency_key,
        "created_at": message.created_at,
        "metadata": dict(message.metadata),
    }
