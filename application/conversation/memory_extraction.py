import hashlib
import logging
from dataclasses import replace
from datetime import datetime, timezone
from typing import Any

from application.conversation.memory_extraction_policy import ConversationMemoryExtractionPolicy
from domain.conversation.memory_extraction import ConversationMemoryIndexer, ConversationMemoryRepository, MemoryExtractionJobRepository
from domain.sensitive_data import redact_persisted_text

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

    def list_active(self, owner_id: str, limit: int = 100) -> list[dict]:
        if not owner_id:
            raise ValueError("owner_id is required")
        fields = (
            "memory_id", "topic_version", "topic", "category", "content",
            "source_message_ids", "confidence", "importance", "expires_at",
            "permanent", "version", "created_at", "updated_at",
        )
        return [
            {
                key: redact_persisted_text(record.get(key) or "")
                if key in {"topic", "content"} else record.get(key)
                for key in fields
            }
            for record in self._memories.list_active(owner_id, limit)
        ]

    def forget(self, memory_id: str, owner_id: str, reason: str = "user_requested") -> bool:
        if not memory_id or not owner_id:
            raise ValueError("memory_id and owner_id are required")
        return self._memories.invalidate(memory_id, owner_id, reason)

    def correct(
        self, memory_id: str, owner_id: str, content: str,
        source_message_id: str, run_id: str,
    ) -> dict | None:
        current = self._memories.get_by_id(memory_id, owner_id)
        normalized = redact_persisted_text(content.strip()) if isinstance(content, str) else ""
        if current is None:
            return None
        if not normalized or not source_message_id or not run_id:
            raise ValueError("correction content and source references are required")
        now = datetime.now(timezone.utc)
        sources = tuple(dict.fromkeys([
            *current.get("source_message_ids", []),
            source_message_id,
        ]))
        key = hashlib.sha256(
            f"{owner_id}|{memory_id}|{source_message_id}|{normalized}".encode()
        ).hexdigest()
        from domain.conversation.memory_candidate import ConversationMemoryCandidate

        candidate = ConversationMemoryCandidate(
            owner_id=owner_id,
            session_id=current.get("session_id") or "",
            run_id=run_id,
            topic=current["topic"],
            category=current["category"],
            content=normalized[:1000],
            source_message_ids=sources,
            confidence=max(float(current.get("confidence") or 0.0), 0.95),
            importance=max(float(current.get("importance") or 0.0), 0.95),
            idempotency_key=key,
            visibility="private",
            expires_at=current.get("expires_at"),
            feedback_signal={"type": "negative", "confidence": 1.0, "targets": "memory", "action_hint": "correct"},
            permanent=bool(current.get("permanent", False)),
            created_at=now,
        )
        corrected = self._memories.save_or_supersede(candidate)
        if self._indexer is not None:
            self._indexer.index(corrected)
        return corrected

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
            candidate = replace(
                candidate,
                topic=redact_persisted_text(candidate.topic),
                content=redact_persisted_text(candidate.content),
            )
            memory = self._memories.save_or_supersede(candidate)
            if self._indexer is not None:
                self._indexer.index(memory)

