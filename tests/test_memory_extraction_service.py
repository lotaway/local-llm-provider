from types import SimpleNamespace

from application.conversation.memory_extraction import ConversationMemoryExtractionService


class FakeMessages:
    def __init__(self):
        self.messages = [
            {"message_id": "user-1", "role": "user", "content": "以后回答请简洁一些"},
            {"message_id": "assistant-1", "role": "assistant", "content": "好的"},
        ]

    def list_messages(self, *args, **kwargs):
        return SimpleNamespace(messages=self.messages)


class FakeJobs:
    def __init__(self, job=None):
        self.job = job
        self.completed = []
        self.retried = []

    def enqueue(self, run_id, session_id, owner_id, run_status):
        return {"job_id": "job-1"}

    def claim_next(self):
        job, self.job = self.job, None
        return job

    def complete(self, job_id):
        self.completed.append(job_id)

    def retry(self, job, error_type):
        self.retried.append((job["job_id"], error_type))


class FakeMemories:
    def __init__(self):
        self.saved = []
        self.invalidated = []

    def save_or_supersede(self, candidate):
        self.saved.append(candidate)
        return {
            "memory_id": "memory-1",
            "topic_version": "scope::preference:response_style_v1",
            "owner_id": candidate.owner_id,
            "session_id": candidate.session_id,
            "run_id": candidate.run_id,
            "topic": candidate.topic,
            "category": candidate.category,
            "content": candidate.content,
            "source_message_ids": list(candidate.source_message_ids),
            "confidence": candidate.confidence,
            "importance": candidate.importance,
            "visibility": candidate.visibility,
            "source_type": "long_term_memory",
            "status": "active",
            "version": 1,
            "supersedes_id": None,
            "expires_at": candidate.expires_at,
            "permanent": candidate.permanent,
            "feedback_signal": dict(candidate.feedback_signal),
        }

    def invalidate(self, memory_id, owner_id, reason):
        self.invalidated.append((memory_id, owner_id, reason))
        return True

    def active_memory_ids(self, owner_id, memory_ids):
        return set(memory_ids)


class FakeIndexer:
    def __init__(self):
        self.vectors = []
        self.keywords = []

    def index(self, memory):
        self.memories.append(memory)


def build_service(job):
    messages = FakeMessages()
    memories = FakeMemories()
    jobs = FakeJobs(job)
    indexer = FakeIndexer()
    indexer.memories = []
    service = ConversationMemoryExtractionService(messages, memories, jobs, indexer)
    return service, memories, jobs, indexer


def test_process_next_persists_and_indexes_extracted_memory():
    job = {
        "job_id": "job-1",
        "run_id": "run-1",
        "session_id": "session-1",
        "owner_id": "owner-1",
        "run_status": "completed",
    }
    service, memories, jobs, indexer = build_service(job)

    assert service.process_next() is True
    assert len(memories.saved) == 1
    assert len(indexer.memories) == 1
    assert indexer.memories[0]["source_message_ids"] == ["user-1"]
    assert indexer.memories[0]["visibility"] == "private"
    assert jobs.completed == ["job-1"]


def test_process_next_retries_indexing_failures():
    job = {
        "job_id": "job-1",
        "run_id": "run-1",
        "session_id": "session-1",
        "owner_id": "owner-1",
        "run_status": "completed",
    }
    service, memories, jobs, indexer = build_service(job)

    def fail_index(memory):
        raise RuntimeError("index unavailable")

    indexer.index = fail_index

    assert service.process_next() is True
    assert len(memories.saved) == 1
    assert jobs.retried == [("job-1", "RuntimeError")]
    assert jobs.completed == []


def test_forget_invalidates_only_the_requested_owner_memory():
    job = {
        "job_id": "job-1",
        "run_id": "run-1",
        "session_id": "session-1",
        "owner_id": "owner-1",
        "run_status": "completed",
    }
    service, memories, jobs, indexer = build_service(job)

    assert service.forget("memory-1", "owner-1", "user_requested") is True
    assert memories.invalidated == [("memory-1", "owner-1", "user_requested")]


def test_mongo_memory_record_versions_preserve_supersession_lineage():
    from application.conversation.memory_extraction_policy import ConversationMemoryExtractionPolicy
    from infrastructure.conversation.mongo_memory_repository import MongoConversationMemoryRepository
    from schemas.graph import LTMNode

    candidate = ConversationMemoryExtractionPolicy().extract(
        [{"message_id": "user-2", "role": "user", "content": "以后回答请简洁一些"}],
        [{"message_id": "user-2", "role": "user", "content": "以后回答请简洁一些"}],
        "owner-1",
        "session-1",
        "run-2",
        "completed",
    )[0]
    previous = {
        "memory_id": "memory-1",
        "topic_version": "previous-topic-version",
        "version": 3,
    }

    record = MongoConversationMemoryRepository._record(candidate, "memory-2", previous)
    node = LTMNode(
        topic=record["topic"],
        version=record["version"],
        conclusion=record["content"],
        owner_id=record["owner_id"],
        session_id=record["session_id"],
        visibility=record["visibility"],
    )

    assert record["version"] == 4
    assert record["supersedes_id"] == "previous-topic-version"
    assert record["supersedes_memory_id"] == "memory-1"
    assert record["topic_version"] == node.topic_version


def test_correct_creates_a_new_version_of_the_selected_memory():
    job = {
        "job_id": "job-1",
        "run_id": "run-1",
        "session_id": "session-1",
        "owner_id": "owner-1",
        "run_status": "completed",
    }
    service, memories, jobs, indexer = build_service(job)
    memories.get_by_id = lambda memory_id, owner_id: {
        "memory_id": "memory-1",
        "owner_id": owner_id,
        "session_id": "",
        "topic": "preference:response_style",
        "category": "preference",
        "source_message_ids": ["message-1"],
        "confidence": 0.9,
        "importance": 0.85,
        "expires_at": None,
        "permanent": True,
    }

    corrected = service.correct(
        "memory-1", "owner-1", "以后回答使用简洁格式", "message-2", "run-2"
    )

    candidate = memories.saved[-1]
    assert candidate.topic == "preference:response_style"
    assert candidate.source_message_ids == ("message-1", "message-2")
    assert candidate.importance == 0.95
    assert candidate.feedback_signal["action_hint"] == "correct"
    assert indexer.memories[-1]["content"] == candidate.content
