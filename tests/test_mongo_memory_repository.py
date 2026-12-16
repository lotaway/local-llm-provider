from dataclasses import replace
from datetime import datetime, timezone
from unittest.mock import Mock

from pymongo.errors import DuplicateKeyError

from domain.conversation.memory_candidate import ConversationMemoryCandidate
from infrastructure.conversation.mongo_memory_repository import (
    MongoConversationMemoryRepository,
    MongoMemoryExtractionJobRepository,
)


def build_candidate(owner_id="owner-a", idempotency_key="key-1"):
    return ConversationMemoryCandidate(
        owner_id=owner_id,
        session_id="session-1",
        run_id="run-1",
        topic="preference",
        category="preference",
        content="concise answers",
        source_message_ids=("message-1",),
        confidence=0.9,
        importance=0.8,
        idempotency_key=idempotency_key,
        created_at=datetime.now(timezone.utc),
    )


def test_memory_idempotency_lookup_is_owner_scoped():
    memories = Mock()
    memories.find_one.return_value = None
    sessions = Mock()
    sessions.find_one.return_value = {"_id": "session-1", "owner_id": "owner-a", "status": "active"}
    database = {"conversation_memories": memories, "conversation_sessions": sessions}
    repository = MongoConversationMemoryRepository(database)

    repository.save_or_supersede(build_candidate())

    first_query = memories.find_one.call_args_list[0].args[0]

    assert first_query == {"owner_id": "owner-a", "idempotency_key": "key-1"}
    assert memories.create_index.call_args_list[1].args[0] == [
        ("owner_id", 1),
        ("idempotency_key", 1),
    ]


def test_memory_active_id_lookup_requires_owner_and_private_visibility():
    memories = Mock()
    memories.find.return_value = [{"memory_id": "memory-1"}]
    repository = MongoConversationMemoryRepository({
        "conversation_memories": memories,
        "conversation_sessions": Mock(),
    })

    result = repository.active_memory_ids("owner-a", ["memory-1", "memory-2"])

    query = memories.find.call_args.args[0]

    assert result == {"memory-1"}
    assert query["owner_id"] == "owner-a"
    assert query["visibility"] == "private"
    assert query["memory_id"] == {"$in": ["memory-1", "memory-2"]}


def test_memory_extraction_job_idempotency_is_owner_scoped():
    jobs = Mock()
    jobs.find_one_and_update.return_value = {"job_id": "job-1", "owner_id": "owner-a"}
    repository = MongoMemoryExtractionJobRepository({"conversation_memory_extraction_jobs": jobs})

    result = repository.enqueue("run-1", "session-1", "owner-a", "completed")

    query = jobs.find_one_and_update.call_args.args[0]

    assert result["owner_id"] == "owner-a"
    assert query["owner_id"] == "owner-a"
    assert query["idempotency_key"].startswith("owner-a:")


def test_memory_creation_rejects_deleted_or_foreign_session():
    memories = Mock()
    sessions = Mock()
    sessions.find_one.return_value = None
    repository = MongoConversationMemoryRepository({
        "conversation_memories": memories,
        "conversation_sessions": sessions,
    })

    import pytest
    with pytest.raises(ValueError, match="missing or deleted Session"):
        repository.save_or_supersede(build_candidate())

    memories.insert_one.assert_not_called()


def test_memory_repository_redacts_secret_values_and_local_paths():
    memories = Mock()
    memories.find_one.return_value = None
    sessions = Mock()
    sessions.find_one.return_value = {"_id": "session-1", "owner_id": "owner-a", "status": "active"}
    repository = MongoConversationMemoryRepository({
        "conversation_memories": memories,
        "conversation_sessions": sessions,
    })
    candidate = build_candidate()
    candidate = replace(
        candidate,
        content="apiKey=memory-secret at /Users/developer/private/config.json",
        feedback_signal={"refreshToken": "feedback-secret"},
    )

    repository.save_or_supersede(candidate)

    stored = memories.insert_one.call_args.args[0]
    assert "memory-secret" not in stored["content"]
    assert "[LOCAL_PATH]" in stored["content"]
    assert stored["feedback_signal"]["refreshToken"] == "[REDACTED]"
