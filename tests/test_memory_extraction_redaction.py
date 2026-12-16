from datetime import datetime, timezone

from application.conversation.memory_extraction import ConversationMemoryExtractionService
from domain.conversation.memory_candidate import ConversationMemoryCandidate


class Messages:
    def list_messages(self, *args, **kwargs):
        from types import SimpleNamespace
        return SimpleNamespace(messages=[{"message_id": "user-1", "role": "user", "content": "safe"}])


class Memories:
    def __init__(self):
        self.saved = []

    def save_or_supersede(self, candidate):
        self.saved.append(candidate)
        return {"content": candidate.content, "topic": candidate.topic}

    def get_by_id(self, memory_id, owner_id):
        return {
            "memory_id": memory_id,
            "owner_id": owner_id,
            "session_id": "session-1",
            "topic": "preference:response_style",
            "category": "preference",
            "source_message_ids": ["message-1"],
            "confidence": 0.9,
            "importance": 0.8,
            "expires_at": None,
            "permanent": True,
        }


class Jobs:
    def __init__(self):
        self.completed = []

    def claim_next(self):
        return {
            "job_id": "job-1",
            "run_id": "run-1",
            "session_id": "session-1",
            "owner_id": "owner-1",
            "run_status": "completed",
        }

    def complete(self, job_id):
        self.completed.append(job_id)

    def retry(self, job, error_type):
        raise AssertionError(error_type)


class Indexer:
    def __init__(self):
        self.items = []

    def index(self, item):
        self.items.append(item)


def build_service():
    memories = Memories()
    jobs = Jobs()
    indexer = Indexer()
    service = ConversationMemoryExtractionService(Messages(), memories, jobs, indexer)

    class Policy:
        def extract(self, *args):
            return [ConversationMemoryCandidate(
                owner_id="owner-1",
                session_id="session-1",
                run_id="run-1",
                topic="apiKey=topic-secret",
                category="fact",
                content="opened /Users/developer/private/config.json with apiKey=memory-secret",
                source_message_ids=("user-1",),
                confidence=0.9,
                importance=0.8,
                idempotency_key="memory-key",
                created_at=datetime.now(timezone.utc),
            )]

    service._policy = Policy()
    return service, memories, indexer


def test_extracted_memory_redacts_secrets_and_local_paths_before_persistence():
    service, memories, indexer = build_service()

    assert service.process_next() is True
    candidate = memories.saved[0]

    assert "topic-secret" not in candidate.topic
    assert "memory-secret" not in candidate.content
    assert "[LOCAL_PATH]" in candidate.content
    assert indexer.items[0]["content"] == candidate.content


def test_memory_correction_redacts_sensitive_content_before_saving():
    service, memories, indexer = build_service()

    service.correct(
        "memory-1",
        "owner-1",
        "use apiKey=correction-secret from /Users/developer/private/key.json",
        "message-2",
        "run-2",
    )

    assert "correction-secret" not in memories.saved[-1].content
    assert "[LOCAL_PATH]" in memories.saved[-1].content
