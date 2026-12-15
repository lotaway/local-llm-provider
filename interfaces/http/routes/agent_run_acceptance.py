import asyncio
import uuid
from typing import Any, Callable, Dict, Optional

from clients.agents.runtime_state import RuntimeStatus


class AgentRunAcceptanceMixin:
    async def start_run(
        self, req: Any, client_id: str = "",
        client_identity: Optional[Dict[str, Any]] = None,
        before_start: Optional[Callable[[str, str], None]] = None,
    ) -> Dict[str, Any]:
        session_id = self._resolve_session_id(req.session_id, client_id)
        async with self._session_start_lock_for(session_id):
            self._resolve_session_id(session_id, client_id)
            record, query, context = self._prepare_run_locked(
                req, client_id, client_identity, session_id, before_start
            )
        if req.background:
            return self._start_background(record, query, req.start_agent, context)
        return await self._execute_foreground(record, query, req.start_agent, context)

    def _session_start_lock_for(self, session_id: str) -> asyncio.Lock:
        lock = self.session_start_locks.get(session_id)
        if lock is None:
            lock = asyncio.Lock()
            self.session_start_locks[session_id] = lock
        return lock

    def _prepare_run_locked(
        self, req: Any, client_id: str,
        client_identity: Optional[Dict[str, Any]], session_id: str,
        before_start: Optional[Callable[[str, str], None]],
    ) -> tuple[Dict[str, Any], Any, Dict[str, Any]]:
        run_id = str(uuid.uuid4())
        query = req.query if req.query is not None else (req.messages or "")
        context = self._prepared_context(req, client_id, client_identity)
        context.update({"run_id": run_id, "session_id": session_id})
        runtime = self.create_runtime(session_id)
        record = self._record(run_id, session_id, runtime, runtime.get_state(), client_id=client_id)
        self._run_acceptance_hook(before_start, run_id, session_id, record)
        runtime.get_state().status = RuntimeStatus.RUNNING
        self.runs[run_id] = record
        self.session_latest[session_id] = run_id
        self._bind_runtime_persistence(runtime)
        return record, query, context

    def _run_acceptance_hook(
        self, hook: Optional[Callable[[str, str], None]], run_id: str,
        session_id: str, record: Dict[str, Any],
    ) -> None:
        if hook is None:
            return
        try:
            hook(run_id, session_id)
        except Exception:
            self._cleanup_runtime_mcp(record)
            raise

    async def _execute_foreground(
        self, record: Dict[str, Any], query: Any, start_agent: str, context: Dict[str, Any]
    ) -> Dict[str, Any]:
        self._save_store()
        state = await record["runtime"].execute(
            query, start_agent=start_agent, initial_context=context
        )
        record["state"] = state
        self._cleanup_runtime_mcp_if_terminal(record)
        self._save_store()
        return self._response(record)

