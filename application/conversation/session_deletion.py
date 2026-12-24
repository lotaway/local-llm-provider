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
        worker_registry: Any = None,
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
        self._worker_registry = worker_registry

    async def delete(self, session_id: str, owner_id: str) -> dict[str, Any]:
        await asyncio.to_thread(self._sessions.delete, session_id, owner_id)
        if self._worker_id:
            job = await asyncio.to_thread(
                self._jobs.enqueue, session_id, owner_id, self._worker_id
            )
        else:
            job = await asyncio.to_thread(self._jobs.enqueue, session_id, owner_id)
        await self.process_next_async()
        current = await asyncio.to_thread(
            self._jobs.get_for_session, session_id, owner_id
        ) or job
        return self._public_status(current)

    def process_next(self) -> bool:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self.process_next_async())
        raise RuntimeError("Use process_next_async while an event loop is running")

    async def process_next_async(self) -> bool:
        if self._worker_id and self._worker_registry is not None:
            online_workers = await asyncio.to_thread(self._worker_registry.list_online)
            online_worker_ids = [
                str(item.get("worker_id") or "")
                for item in online_workers
                if isinstance(item, dict) and item.get("worker_id")
            ]
            if self._worker_id not in online_worker_ids:
                raise RuntimeError("Session deletion worker is not registered online")
            job = await asyncio.to_thread(
                self._jobs.claim_next,
                self._worker_id,
                online_worker_ids,
            )
        elif self._worker_id:
            job = await asyncio.to_thread(self._jobs.claim_next, self._worker_id)
        else:
            job = await asyncio.to_thread(self._jobs.claim_next)
        if job is None:
            return False
        try:
            session_id = job["session_id"]
            owner_id = job["owner_id"]
            if not job.get("runs_cleared"):
                await self._run_manager.delete_session_runs(session_id, owner_id)
                marked = await asyncio.to_thread(
                    self._jobs.mark_runs_cleared,
                    job["job_id"],
                    self._worker_id,
                )
                if marked is False:
                    return True
            message_ids = await asyncio.to_thread(
                self._messages.list_message_ids_for_session, session_id, owner_id
            )
            memories = await asyncio.to_thread(
                self._memories.list_for_session, session_id, owner_id, message_ids
            )
            memory_ids = [
                str(item["memory_id"])
                for item in memories
                if item.get("memory_id")
            ]
            if self._indexer is not None:
                await asyncio.to_thread(
                    self._indexer.delete_memory_ids, owner_id, memory_ids
                )
                await asyncio.to_thread(
                    self._indexer.delete_scope, owner_id, session_id
                )
            await asyncio.to_thread(self._memories.delete_by_ids, owner_id, memory_ids)
            await asyncio.to_thread(self._memories.delete_for_session, session_id, owner_id)
            await asyncio.to_thread(self._memory_jobs.delete_for_session, session_id, owner_id)
            await asyncio.to_thread(self._summaries.delete_for_session, session_id, owner_id)
            await asyncio.to_thread(self._messages.delete_for_session, session_id, owner_id)
            await asyncio.to_thread(self._jobs.complete, job["job_id"], self._worker_id)
        except asyncio.CancelledError:
            raise
        except Exception as error:
            logger.error(
                "Session deletion worker failed",
                extra={
                    "job_id": job.get("job_id"),
                    "session_id": job.get("session_id"),
                    "error_type": type(error).__name__,
                },
            )
            await asyncio.to_thread(self._jobs.retry, job, type(error).__name__)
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
