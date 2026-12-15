import asyncio
import json
import logging
import os
import time
import uuid
from typing import Any, Dict, Literal, Optional

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from clients.agents.agent_runtime import AgentRuntime
from clients.agents.context_storage import ContextStorage, MemoryContextStorage
from clients.agents.runtime_factory import RuntimeFactory
from clients.agents.runtime_state import RuntimeStatus
from interfaces.http.routes.agent_client_registry import ClientRegistrationRequest, ClientRegistryMixin

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/v1/agents", tags=["agents"])


class RunRequest(BaseModel):
    query: Any = None
    messages: Optional[list] = None
    session_id: Optional[str] = None  # None => create new session; non-empty => existing session
    start_agent: str = "qa"
    context: Dict[str, Any] = Field(default_factory=dict)
    client_capabilities: list[str] = Field(default_factory=list)
    background: bool = True


class DecisionRequest(BaseModel):
    session_id: str = Field(min_length=1)
    pending_id: str = Field(min_length=1)
    decision: Literal[
        "approve",
        "reject",
        "authorization_completed",
        "cancel",
        "mark_completed",
        "confirm_retry",
    ] = Field(description="Decision allowed by the current pending kind")
    feedback: str = ""
    data: Any = None


class ClientExecutionResultRequest(BaseModel):
    session_id: str = Field(min_length=1)
    execution_id: str = Field(min_length=1)
    success: bool = True
    data: Any = None
    error: str = ""


class AgentRunManager(ClientRegistryMixin):
    def __init__(self) -> None:
        self.runs: Dict[str, Dict[str, Any]] = {}
        self.session_latest: Dict[str, str] = {}
        self.tasks: Dict[str, asyncio.Task] = {}
        self.locks: Dict[str, asyncio.Lock] = {}
        self.client_registry: Dict[str, Dict[str, Any]] = {}
        self._shared_context_storage = None
        self.store_path = os.getenv("AGENT_RUN_STORE_PATH", "").strip()
        self.store_enabled = os.getenv("AGENT_RUN_STORE_ENABLED", "").lower() in {"1","true","yes"} or bool(self.store_path)
        if self.store_enabled:
            self._load_store()

    def create_runtime(self, session_id: str) -> AgentRuntime:
        model = self._load_model()
        rag = self._load_rag(model)
        storage = self._context_storage()
        runtime = RuntimeFactory.create_with_all_agents(model, rag_instance=rag, session_id=session_id, context_storage=storage)
        return runtime

    def _bind_runtime_persistence(self, runtime: AgentRuntime) -> None:
        if self.store_enabled:
            runtime._persist_callback = self._save_store

    def _context_storage(self):
        backend = (os.getenv("CONTEXT_STORAGE_BACKEND") or os.getenv("AGENT_CONTEXT_STORAGE") or "memory").strip().lower()
        if backend == "memory":
            if self._shared_context_storage is None:
                self._shared_context_storage = MemoryContextStorage()
            return self._shared_context_storage
        if backend == "redis":
            if self._shared_context_storage is None:
                from clients.agents.context_storage import RedisContextStorage
                redis_url = os.getenv("REDIS_URL", "redis://localhost:6379/0")
                self._shared_context_storage = RedisContextStorage(redis_url)
            return self._shared_context_storage
        if backend in {"postgres", "postgresql"}:
            if self._shared_context_storage is None:
                from clients.agents.context_storage import PostgreSQLContextStorage
                postgres_url = os.getenv("POSTGRES_URL") or os.getenv("DATABASE_URL") or ""
                self._shared_context_storage = PostgreSQLContextStorage(postgres_url)
            return self._shared_context_storage
        logger.warning("Unknown context storage backend '%s', falling back to memory", backend)
        if self._shared_context_storage is None:
            self._shared_context_storage = MemoryContextStorage()
        return self._shared_context_storage

    @staticmethod
    def _load_model():
        from model_providers import LocalLLModel

        return LocalLLModel.init_local_model()

    @staticmethod
    def _load_rag(model):
        from globals import local_rag
        from rag import LocalRAG
        from constants import DATA_PATH

        return local_rag or LocalRAG(model, data_path=DATA_PATH)

    async def start_run(self, req: RunRequest, client_id: str = "", client_identity: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        session_id = self._resolve_session_id(req.session_id, client_id)
        run_id = str(uuid.uuid4())
        query = req.query if req.query is not None else (req.messages or "")
        context = self._prepared_context(req, client_id, client_identity)
        context["run_id"] = run_id
        context["session_id"] = session_id
        runtime = self.create_runtime(session_id)
        record = self._record(run_id, session_id, runtime, runtime.get_state(), client_id=client_id)
        self.runs[run_id] = record
        self.session_latest[session_id] = run_id
        self._bind_runtime_persistence(runtime)
        if req.background:
            return self._start_background(record, query, req.start_agent, context)
        state = await runtime.execute(query, start_agent=req.start_agent, initial_context=context)
        record["state"] = state
        self._cleanup_runtime_mcp_if_terminal(record)
        self._save_store()
        return self._response(record)

    def _resolve_session_id(self, session_id: Optional[str], client_id: str) -> str:
        if session_id is not None and not str(session_id).strip():
            raise HTTPException(status_code=400, detail="session_id must be omitted or non-empty")
        sid = str(session_id).strip() if session_id else str(uuid.uuid4())
        latest = self.session_latest.get(sid)
        if latest and latest in self.runs:
            prev = self.runs[latest]
            self._assert_session_owner_for_start(prev, client_id)
            if self._record_status(prev) in {"running", "waiting_human", "waiting_client"}:
                raise HTTPException(status_code=409, detail="Session already has an active run")
        return sid

    def _assert_session_owner_for_start(self, prev: Dict[str, Any], client_id: str) -> None:
        if client_id and prev.get("client_id") not in ("", client_id):
            raise HTTPException(status_code=403, detail="Session belongs to another client")

    def _prepared_context(self, req: RunRequest, client_id: str, client_identity: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        context = dict(req.context or {})
        context.pop("client_capabilities", None)
        requested_caps = [str(c) for c in (req.client_capabilities or [])]
        context["client_capabilities"] = self._effective_client_capabilities(client_id, client_identity, requested_caps)
        return context

    def _start_background(self, record: Dict[str, Any], query: Any, start_agent: str, context: Dict[str, Any]) -> Dict[str, Any]:
        run_id = record["run_id"]
        task = asyncio.create_task(self._run_background(record, query, start_agent, context))
        self.tasks[run_id] = task
        task.add_done_callback(lambda _: self.tasks.pop(run_id, None))
        self._save_store()
        return self._response(record)

    async def _run_background(self, record: Dict[str, Any], query: Any, start_agent: str, context: Dict[str, Any]) -> None:
        runtime: AgentRuntime = record["runtime"]
        try:
            record["state"] = await runtime.execute(query, start_agent=start_agent, initial_context=context)
        except asyncio.CancelledError:
            state = runtime.get_state()
            state.status = RuntimeStatus.FAILED
            state.error_message = "Run cancelled"
            record["state"] = state
            raise
        except Exception as exc:
            logger.exception("Background agent run failed")
            state = runtime.get_state()
            state.status = RuntimeStatus.FAILED
            state.error_message = str(exc)
            record["state"] = state
        finally:
            self._cleanup_runtime_mcp_if_terminal(record)
            self._save_store()

    def _record(self, run_id: str, session_id: str, runtime: AgentRuntime, state, client_id: str = "") -> Dict[str, Any]:
        return {"run_id": run_id, "session_id": session_id, "runtime": runtime, "state": state, "client_id": client_id, "decisions": [], "client_results": []}

    def _record_status(self, record: Dict[str, Any]) -> str:
        runtime = record.get("runtime")
        if runtime is not None:
            try:
                return str(runtime.get_state().status.value)
            except Exception:
                pass
        stored = record.get("stored_response") or {}
        return str(stored.get("status") or "")

    def _lock_for(self, run_id: str) -> asyncio.Lock:
        lock = self.locks.get(run_id)
        if lock is None:
            lock = asyncio.Lock()
            self.locks[run_id] = lock
        return lock

    def _store_file(self) -> str:
        if self.store_path:
            return self.store_path
        base = os.getenv("DATA_PATH", ".")
        return os.path.join(base, "agent_runs.json")

    def _save_store(self) -> bool:
        if not self.store_enabled:
            return False
        path = self._store_file()
        try:
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            payload = {"session_latest": self.session_latest, "runs": []}
            for r in self.runs.values():
                snap = self._snapshot_record(r)
                if snap:
                    payload["runs"].append(snap)
                elif r.get("runtime") is not None or isinstance(r.get("runtime_state"), dict):
                    return False
            tmp = path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False)
            os.replace(tmp, path)
            return True
        except Exception:
            logger.exception("Failed to persist agent runs")
            return False

    def _json_safe(self, value: Any, depth: int = 0) -> Any:
        if depth > 32:
            return str(value)
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        if isinstance(value, dict):
            out = {}
            for k, v in value.items():
                key = str(k)
                if key in {"mcp_registry", "registry", "transport", "process", "client"} and not isinstance(v, (str, int, float, bool, list, dict)):
                    continue
                out[key] = self._json_safe(v, depth + 1)
            return out
        if isinstance(value, (list, tuple, set)):
            return [self._json_safe(v, depth + 1) for v in list(value)[:200]]
        try:
            json.dumps(value)
            return value
        except Exception:
            return str(value)

    def _sanitize_runtime_state(self, state_dict: Dict[str, Any]) -> Dict[str, Any]:
        safe = self._json_safe(state_dict)
        if isinstance(safe, dict):
            ctx = safe.get("context")
            if isinstance(ctx, dict):
                # drop runtime-only objects that should be recreated
                ctx.pop("mcp_registry", None)
            # keep history bounded to avoid huge snapshots
            hist = safe.get("history")
            if isinstance(hist, list) and len(hist) > 200:
                safe["history"] = hist[-200:]
        return safe if isinstance(safe, dict) else {}

    def _snapshot_record(self, record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        try:
            resp = self._json_safe(self._response(record))
            runtime = record.get("runtime")
            runtime_state = None
            if runtime is not None:
                try:
                    runtime_state = self._sanitize_runtime_state(runtime.get_state().to_dict())
                except Exception:
                    runtime_state = None
            elif isinstance(record.get("runtime_state"), dict):
                runtime_state = self._sanitize_runtime_state(record["runtime_state"])
            return {
                "run_id": record.get("run_id"),
                "session_id": record.get("session_id"),
                "client_id": record.get("client_id", ""),
                "response": resp,
                "runtime_state": runtime_state,
                "decisions": self._json_safe(list(record.get("decisions") or [])),
                "client_results": self._json_safe(list(record.get("client_results") or [])),
            }
        except Exception:
            return None

    def _load_store(self) -> None:
        path = self._store_file()
        if not path or not os.path.exists(path):
            return
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.session_latest = data.get("session_latest") or {}
            for item in data.get("runs") or []:
                run_id = str(item.get("run_id") or "")
                session_id = str(item.get("session_id") or "")
                if not run_id or not session_id:
                    continue
                resp = item.get("response") or {}
                status = str(resp.get("status") or "failed")
                if status == "running":
                    status = "failed"
                    resp["status"] = "failed"
                    resp.setdefault("state", {})
                    if isinstance(resp["state"], dict):
                        resp["state"]["status"] = "failed"
                        resp["state"]["error_message"] = "Interrupted by server restart"
                    resp["error"] = "Interrupted by server restart"
                elif status in {"waiting_human", "waiting_client"}:
                    # keep waiting state; runtime will be rehydrated on demand
                    resp.setdefault("state", {})
                    if isinstance(resp["state"], dict):
                        resp["state"]["error_message"] = resp["state"].get("error_message") or ""
                self.runs[run_id] = {
                    "run_id": run_id,
                    "session_id": session_id,
                    "client_id": str(item.get("client_id") or ""),
                    "runtime": None,
                    "state": None,
                    "stored_response": resp,
                    "runtime_state": item.get("runtime_state"),
                    "decisions": list(item.get("decisions") or []),
                    "client_results": list(item.get("client_results") or []),
                }
        except Exception:
            logger.exception("Failed to load agent run store")

    def _response(self, record: Dict[str, Any]) -> Dict[str, Any]:
        runtime = record.get("runtime")
        if runtime is None:
            stored = record.get("stored_response") or {}
            # ensure required ids exist
            stored.setdefault("run_id", record.get("run_id"))
            stored.setdefault("session_id", record.get("session_id"))
            return stored
        state = runtime.get_state()
        pending_human = self._with_ids(state.context.get("pending_human_tool"), record)
        pending_client = self._with_ids(state.context.get("pending_client_execution"), record)
        pending = pending_human or pending_client
        return {
            "run_id": record["run_id"],
            "session_id": record["session_id"],
            "status": state.status.value,
            "current_agent": state.current_agent,
            "pending": pending,
            "pending_human": pending_human,
            "pending_client_execution": pending_client,
            "state": self._public_state(state),
        }

    @staticmethod
    def _public_state(state) -> Dict[str, Any]:
        # Never expose internal context/private_contexts/history (may contain MCP config/secrets).
        return {
            "status": state.status.value,
            "current_agent": state.current_agent,
            "iteration_count": state.iteration_count,
            "iteration_count_round": state.iteration_count_round,
            "max_iterations": state.max_iterations,
            "error_message": state.error_message,
            "has_final_result": state.final_result is not None,
        }

    @staticmethod
    def _with_ids(pending: Optional[Dict[str, Any]], record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if not isinstance(pending, dict):
            return pending
        enriched = dict(pending)
        enriched.setdefault("session_id", record["session_id"])
        enriched.setdefault("run_id", record["run_id"])
        return enriched

    def _assert_owner(self, record: Dict[str, Any], client_id: str) -> None:
        owner = str(record.get("client_id") or "")
        if not client_id or client_id == "admin":
            return
        if owner and owner != client_id:
            raise HTTPException(status_code=403, detail="Run does not belong to client")

    def get_run(self, run_id: str, client_id: str = "") -> Dict[str, Any]:
        record = self.runs.get(run_id)
        if not record:
            raise HTTPException(status_code=404, detail="Run not found")
        self._assert_owner(record, client_id)
        return self._response(record)

    def get_session_status(self, session_id: str, client_id: str = "") -> Dict[str, Any]:
        run_id = self.session_latest.get(session_id)
        if not run_id:
            raise HTTPException(status_code=404, detail="Session not found")
        record = self.runs.get(run_id)
        if record:
            self._assert_owner(record, client_id)
        return self.get_run(run_id, client_id=client_id)

    def _rehydrate_runtime(self, record: Dict[str, Any]) -> Optional[AgentRuntime]:
        runtime = record.get("runtime")
        if runtime is not None:
            return runtime
        state_dict = record.get("runtime_state")
        if not isinstance(state_dict, dict):
            return None
        status = str((state_dict or {}).get("status") or (record.get("stored_response") or {}).get("status") or "")
        if status not in {"waiting_human", "waiting_client"}:
            return None
        runtime = self.create_runtime(str(record.get("session_id") or ""))
        try:
            restored = runtime.state.__class__.from_dict(state_dict)
        except Exception:
            return None
        # Preserve freshly initialized runtime resources (e.g. MCP registry/tools) when restoring state.
        preserved = {}
        try:
            preserved = runtime._preserved_context()
        except Exception:
            preserved = {}
        for k, v in preserved.items():
            if k not in restored.context or restored.context.get(k) is None:
                restored.context[k] = v
        runtime.state = restored
        record["runtime"] = runtime
        self._bind_runtime_persistence(runtime)
        return runtime

    async def decide(self, run_id: str, req: DecisionRequest, client_id: str = "") -> Dict[str, Any]:
        record = self.runs.get(run_id)
        if not record:
            raise HTTPException(status_code=404, detail="Run not found")
        self._assert_owner(record, client_id)
        self._assert_session(record, req.session_id)
        async with self._lock_for(run_id):
            runtime: AgentRuntime = record.get("runtime")
            if runtime is None:
                runtime = self._rehydrate_runtime(record)
            if runtime is None:
                raise HTTPException(status_code=409, detail="Run is not resumable after server restart")
            try:
                await runtime.handle_decision(
                    approved=req.decision in {"approve", "authorization_completed"},
                    feedback=req.feedback, data=req.data,
                    decision=req.decision, pending_id=req.pending_id,
                )
            except ValueError as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc
            except Exception as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            self._cleanup_runtime_mcp_if_terminal(record)
            self._save_store()
            return self._response(record)

    async def submit_client_result(self, run_id: str, req: ClientExecutionResultRequest, client_id: str = "") -> Dict[str, Any]:
        record = self.runs.get(run_id)
        if not record:
            raise HTTPException(status_code=404, detail="Run not found")
        self._assert_owner(record, client_id)
        self._assert_session(record, req.session_id)
        async with self._lock_for(run_id):
            runtime: AgentRuntime = record.get("runtime")
            if runtime is None:
                runtime = self._rehydrate_runtime(record)
            if runtime is None:
                raise HTTPException(status_code=409, detail="Run is not resumable after server restart")
            try:
                await runtime.handle_client_result(
                    result_data=req.data,
                    success=req.success,
                    error=req.error,
                    execution_id=req.execution_id,
                    session_id=req.session_id,
                )
            except ValueError as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc
            except Exception as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            self._cleanup_runtime_mcp_if_terminal(record)
            self._save_store()
            return self._response(record)

    @staticmethod
    def _assert_session(record: Dict[str, Any], session_id: str) -> None:
        if not session_id:
            raise HTTPException(status_code=400, detail="session_id is required")
        if session_id != record["session_id"]:
            raise HTTPException(status_code=409, detail="session_id does not match run")

    def _cleanup_runtime_mcp(self, record: Dict[str, Any]) -> None:
        runtime = record.get("runtime")
        if runtime is None:
            return
        try:
            from utils.mcp_loader import stop_all
            context = getattr(getattr(runtime, "state", None), "context", {})
            registry = context.get("mcp_registry")
            if registry is not None:
                stop_all(registry)
        except Exception:
            logger.exception("Failed to cleanup MCP registry for run")

    def _cleanup_runtime_mcp_if_terminal(self, record: Dict[str, Any]) -> None:
        status = self._record_status(record)
        if status in {"completed", "failed", "max_iterations"}:
            self._cleanup_runtime_mcp(record)

    async def cancel_run(self, run_id: str, client_id: str = "") -> Dict[str, Any]:
        record = self.runs.get(run_id)
        if not record:
            raise HTTPException(status_code=404, detail="Run not found")
        self._assert_owner(record, client_id)
        async with self._lock_for(run_id):
            task = self.tasks.get(run_id)
            if task and not task.done():
                task.cancel()
                try:
                    await asyncio.wait_for(asyncio.shield(task), timeout=0.1)
                except (asyncio.CancelledError, Exception):
                    pass
            runtime = record.get("runtime")
            if runtime is not None:
                state = runtime.get_state()
                if state.status.value in {"running", "waiting_human", "waiting_client"}:
                    state.status = RuntimeStatus.FAILED
                    state.error_message = "Run cancelled"
                self._cleanup_runtime_mcp(record)
            else:
                stored = record.get("stored_response") or {}
                stored["status"] = "failed"
                stored.setdefault("state", {})
                if isinstance(stored.get("state"), dict):
                    stored["state"]["status"] = "failed"
                    stored["state"]["error_message"] = "Run cancelled"
                record["stored_response"] = stored
            self._save_store()
            return self._response(record)

    async def shutdown(self) -> None:
        for task in list(self.tasks.values()):
            if not task.done():
                task.cancel()
        for task in list(self.tasks.values()):
            try:
                await asyncio.wait_for(task, timeout=5)
            except (asyncio.CancelledError, Exception):
                pass
        for record in list(self.runs.values()):
            self._cleanup_runtime_mcp(record)
        self.tasks.clear()
        self._save_store()


manager = AgentRunManager()


def get_manager() -> AgentRunManager:
    return manager


def _client_identity(request: Request) -> Dict[str, Any]:
    identity = getattr(getattr(request, "state", None), "client_identity", None)
    return identity if isinstance(identity, dict) else {}


def _client_id(request: Request) -> str:
    return str(_client_identity(request).get("client_id") or "")


@router.post("/runs")
async def create_run(req: RunRequest, request: Request):
    identity = _client_identity(request)
    if identity:
        _bind_run_session(req, identity)
    return await get_manager().start_run(req, client_id=str(identity.get("client_id") or ""), client_identity=identity)


def _bind_run_session(req: RunRequest, identity: Dict[str, Any]) -> None:
    from domain.conversation.session import SessionStatus
    from domain.conversation.session_errors import SessionNotFound

    owner_id, owner_type = _session_owner_from_identity(identity)
    service = _session_service()
    if req.session_id is None:
        req.session_id = service.create(owner_id, owner_type).session_id
        return
    try:
        session = service.get(req.session_id, owner_id)
    except SessionNotFound as error:
        raise HTTPException(status_code=404, detail="Session not found") from error
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    if session.status is SessionStatus.ARCHIVED:
        raise HTTPException(status_code=409, detail="Archived Session cannot accept a new Run")
    if session.status is SessionStatus.DELETED:
        raise HTTPException(status_code=410, detail="Session is deleted")


def _session_owner_from_identity(identity: Dict[str, Any]) -> tuple[str, str]:
    owner_id = str(identity.get("client_id") or identity.get("token_id") or "")
    owner_type = str(identity.get("role") or "")
    if not owner_id or not owner_type:
        raise HTTPException(status_code=401, detail="Authenticated owner identity required")
    return owner_id, owner_type


@router.get("/runs/{run_id}")
async def get_run(run_id: str, request: Request):
    return get_manager().get_run(run_id, client_id=_client_id(request))


@router.post("/runs/{run_id}/decisions")
async def decide_run(run_id: str, req: DecisionRequest, request: Request):
    return await get_manager().decide(run_id, req, client_id=_client_id(request))


@router.post("/runs/{run_id}/client-results")
async def submit_client_result(run_id: str, req: ClientExecutionResultRequest, request: Request):
    return await get_manager().submit_client_result(run_id, req, client_id=_client_id(request))


def _session_service():
    from bootstrap.container import get_container

    return get_container().conversation_session_service()


def _session_owner(request: Request) -> tuple[str, str]:
    return _session_owner_from_identity(_client_identity(request))


def _session_payload(session) -> Dict[str, Any]:
    return {
        "session_id": session.session_id,
        "owner_id": session.owner_id,
        "owner_type": session.owner_type,
        "status": session.status.value,
        "created_at": session.created_at.isoformat(),
        "updated_at": session.updated_at.isoformat(),
    }


@router.post("/sessions", status_code=201)
async def create_session(request: Request):
    from domain.conversation.session_errors import SessionStateConflict

    owner_id, owner_type = _session_owner(request)
    try:
        session = _session_service().create(owner_id, owner_type)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return _session_payload(session)


@router.get("/sessions")
async def list_sessions(
    request: Request, limit: int = 50, offset: int = 0, status: Optional[str] = None
):
    from domain.conversation.session import SessionStatus

    owner_id, _ = _session_owner(request)
    try:
        selected_status = SessionStatus(status) if status else None
        sessions = _session_service().list_for_owner(owner_id, limit, offset, selected_status)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return {
        "items": [_session_payload(session) for session in sessions],
        "limit": limit,
        "offset": offset,
    }


@router.get("/sessions/{session_id}")
async def get_session(session_id: str, request: Request):
    from domain.conversation.session import SessionStatus
    from domain.conversation.session_errors import SessionNotFound

    owner_id, _ = _session_owner(request)
    try:
        session = _session_service().get(session_id, owner_id)
    except SessionNotFound as error:
        raise HTTPException(status_code=404, detail="Session not found") from error
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    if session.status is SessionStatus.DELETED:
        raise HTTPException(status_code=410, detail="Session is deleted")
    return _session_payload(session)


@router.post("/sessions/{session_id}/archive")
async def archive_session(session_id: str, request: Request):
    from domain.conversation.session_errors import SessionNotFound, SessionStateConflict

    owner_id, _ = _session_owner(request)
    try:
        session = _session_service().archive(session_id, owner_id)
    except SessionNotFound as error:
        raise HTTPException(status_code=404, detail="Session not found") from error
    except SessionStateConflict as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return _session_payload(session)


@router.get("/sessions/{session_id}/status")
async def session_status(session_id: str, request: Request):
    return get_manager().get_session_status(session_id, client_id=_client_id(request))


@router.post("/runs/{run_id}/cancel")
async def cancel_run(run_id: str, request: Request):
    return await get_manager().cancel_run(run_id, client_id=_client_id(request))


@router.post("/clients/register")
async def register_client(req: ClientRegistrationRequest, request: Request):
    identity = _client_identity(request)
    return get_manager().register_client(_client_id(request), identity, req)


@router.post("/clients/heartbeat")
async def heartbeat_client(request: Request):
    return get_manager().heartbeat_client(_client_id(request))


@router.post("/clients/disconnect")
async def disconnect_client(request: Request):
    return get_manager().disconnect_client(_client_id(request))


@router.get("/clients/me")
async def get_client_me(request: Request):
    identity = _client_identity(request)
    return get_manager().get_client_registration(_client_id(request), identity)
