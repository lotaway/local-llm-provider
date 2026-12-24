import asyncio
import logging
from typing import Any

logger = logging.getLogger(__name__)


class SessionDeletionService:
    def __init__(
        self,
        session_service: Any,
        deletion_jobs: Any,
        message_repository: Any,
        summary_repository: Any,
        memory_repository: Any,
        memory_job_repository: Any,
        run_manager: Any,
        memory_indexer: Any = None,
        worker_id: str | None = None,
    ):
        self._sessions = session_service
        self._jobs = deletion_jobs
        self._messages = message_repository
        self._summaries = summary_repository
        self._memories = memory_repository
        self._memory_jobs = memory_job_repository
        self._run_manager = run_manager
        self._indexer = memory_indexer
        self._worker_id = str(worker_id or "").strip() or None

    async def delete(self, session_id: str, owner_id: str) -> dict[str, Any]:
        self._sessions.delete(session_id, owner_id)
        if self._worker_id:
            job = self._jobs.enqueue(session_id, owner_id, self._worker_id)
        else:
            job = self._jobs.enqueue(session_id, owner_id)
        await asyncio.to_thread(self.process_next)
        current = self._jobs.get_for_session(session_id, owner_id) or job
        return self._public_status(current)

    def process_next(self) -> bool:
        job = self._jobs.claim_next(self._worker_id) if self._worker_id else self._jobs.claim_next()
        if job is None:
            return False
        try:
            if not job.get("runs_cleared"):
                asyncio.run(
                    self._run_manager.delete_session_runs(job["session_id"], job["owner_id"])
                )
                self._jobs.mark_runs_cleared(job["job_id"])
            message_ids = self._messages.list_message_ids_for_session(
                job["session_id"], job["owner_id"]
            )
            memories = self._memories.list_for_session(
                job["session_id"], job["owner_id"], message_ids
            )
            memory_ids = [str(item["memory_id"]) for item in memories if item.get("memory_id")]
            if self._indexer is not None:
                self._indexer.delete_memory_ids(job["owner_id"], memory_ids)
                self._indexer.delete_scope(job["owner_id"], job["session_id"])
            self._memories.delete_by_ids(job["owner_id"], memory_ids)
            self._memories.delete_for_session(job["session_id"], job["owner_id"])
            self._memory_jobs.delete_for_session(job["session_id"], job["owner_id"])
            self._summaries.delete_for_session(job["session_id"], job["owner_id"])
            self._messages.delete_for_session(job["session_id"], job["owner_id"])
            self._jobs.complete(job["job_id"])
        except Exception as error:
            logger.error(
                "Session deletion worker failed",
                extra={
                    "job_id": job.get("job_id"),
                    "session_id": job.get("session_id"),
                    "error_type": type(error).__name__,
                },
            )
            self._jobs.retry(job, type(error).__name__)
        return True

    def get_status(self, session_id: str, owner_id: str) -> dict[str, Any]:
        self._sessions.get(session_id, owner_id)
        job = self._jobs.get_for_session(session_id, owner_id)
        if job is None:
            return {"session_id": session_id, "status": "not_requested"}
        return self._public_status(job)

    @staticmethod
    def _public_status(job: dict[str, Any]) -> dict[str, Any]:
        return {
            "job_id": job.get("job_id"),
            "session_id": job.get("session_id"),
            "status": job.get("status"),
            "attempts": int(job.get("attempts") or 0),
            "last_error_type": job.get("last_error_type"),
            "created_at": job.get("created_at").isoformat() if job.get("created_at") else None,
            "completed_at": job.get("completed_at").isoformat() if job.get("completed_at") else None,
        }
