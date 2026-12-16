import logging
from typing import Any

from application.conversation.memory_extraction_policy import ConversationMemoryExtractionPolicy
from domain.conversation.memory_extraction import ConversationMemoryIndexer, ConversationMemoryRepository, MemoryExtractionJobRepository

logger = logging.getLogger(__name__)


class ConversationMemoryExtractionService:
    def __init__(
        self, message_service: Any, memory_repository: ConversationMemoryRepository,
        job_repository: MemoryExtractionJobRepository, memory_indexer: ConversationMemoryIndexer | None = None,
        policy: ConversationMemoryExtractionPolicy | None = None,
    ):
        self._messages = message_service
        self._memories = memory_repository
        self._jobs = job_repository
        self._indexer = memory_indexer
        self._policy = policy or ConversationMemoryExtractionPolicy()

    def enqueue(self, run_id: str, session_id: str, owner_id: str, run_status: str = "completed") -> dict:
        if not run_id or not session_id or not owner_id:
            raise ValueError("run_id, session_id and owner_id are required")
        return self._jobs.enqueue(run_id, session_id, owner_id, run_status)

    def process_next(self) -> bool:
        job = self._jobs.claim_next()
        if job is None:
            return False
        try:
            self._process(job)
            self._jobs.complete(job["job_id"])
        except Exception as error:
            logger.warning(
                "Conversation memory extraction failed",
                extra={"job_id": job.get("job_id"), "error_type": type(error).__name__},
            )
            self._jobs.retry(job, type(error).__name__)
        return True

    def forget(self, memory_id: str, owner_id: str, reason: str = "user_requested") -> bool:
        if not memory_id or not owner_id:
            raise ValueError("memory_id and owner_id are required")
        return self._memories.invalidate(memory_id, owner_id, reason)

    def _process(self, job: dict) -> None:
        run_messages = self._messages.list_messages(
            job["session_id"], job["owner_id"], limit=100,
            visibility="user", direction="asc", run_id=job["run_id"],
        ).messages
        recent_messages = tuple(reversed(self._messages.list_messages(
            job["session_id"], job["owner_id"], limit=100,
            visibility="user", direction="desc",
        ).messages))
        candidates = self._policy.extract(
            list(run_messages), list(recent_messages), job["owner_id"],
            job["session_id"], job["run_id"], job["run_status"],
        )
        for candidate in candidates:
            memory = self._memories.save_or_supersede(candidate)
            if self._indexer is not None:
                self._indexer.index(memory)

