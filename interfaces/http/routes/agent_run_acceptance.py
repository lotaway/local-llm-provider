import asyncio
import logging
import os
import uuid
from typing import Any, Callable, Dict, Optional

from clients.agents.runtime_state import RuntimeStatus
from fastapi import HTTPException

logger = logging.getLogger(__name__)


class RunStoreAcceptanceError(RuntimeError):
    pass


class AgentRunAcceptanceMixin:
    async def start_run(
        self, req: Any, client_id: str = "",
        client_identity: Optional[Dict[str, Any]] = None,
        before_start: Optional[Callable[[str, str], None]] = None,
    ) -> Dict[str, Any]:
        session_id = self._resolve_session_id(req.session_id, client_id)
        ensure_memory_worker = getattr(self, "_ensure_memory_extraction_worker", None)
        if callable(ensure_memory_worker):
            ensure_memory_worker()
        idempotency_reservation = None
        reservation = None
        retained_reservation = False
        try:
            idempotency_manager = getattr(self, "idempotency_reservations", None)
            if idempotency_manager is not None and req.idempotency_key:
                fingerprint = str(req._idempotency_fingerprint or "")
                if not fingerprint:
                    raise HTTPException(status_code=400, detail="Idempotency fingerprint is required")
                try:
                    result = await asyncio.to_thread(
                        idempotency_manager.reserve,
                        client_id or "anonymous",
                        session_id,
                        req.idempotency_key,
                        fingerprint,
                    )
                except Exception as error:
                    raise HTTPException(status_code=503, detail="Idempotency reservation is unavailable") from error
                if result.status == "conflict":
                    raise HTTPException(status_code=409, detail="Idempotency payload mismatch")
                if result.status == "existing":
                    existing = self.get_run_by_idempotency_key(
                        session_id, client_id, req.idempotency_key, fingerprint
                    )
                    if existing is None:
                        raise HTTPException(status_code=503, detail="Accepted Run is unavailable")
                    return existing
                if result.status == "in_progress":
                    raise HTTPException(status_code=409, detail="Idempotent request is being accepted")
                idempotency_reservation = result.reservation
            reservation = await self._reserve_run_slot(client_id or "anonymous")
            async with self._session_start_lock_for(session_id):
                self._resolve_session_id(session_id, client_id)
                from application.runtime.active_run_admission import ActiveRunReservation
                record, query, context = self._prepare_run_locked(
                    req,
                    client_id,
                    client_identity,
                    session_id,
                    before_start,
                    reservation if isinstance(reservation, ActiveRunReservation) else None,
                )
                if idempotency_reservation is not None:
                    committed = await asyncio.to_thread(
                        idempotency_manager.commit,
                        idempotency_reservation,
                        str(record["run_id"]),
                    )
                    if not committed:
                        logger.warning(
                            "Run accepted but idempotency reservation commit was not confirmed",
                            extra={"run_id": str(record["run_id"])},
                        )
                    else:
                        idempotency_reservation = None
                if isinstance(reservation, ActiveRunReservation):
                    self._start_active_run_lease(record, reservation)
                    retained_reservation = True
        except RunStoreAcceptanceError as error:
            raise HTTPException(status_code=503, detail="Run state persistence is unavailable") from error
        finally:
            if reservation is not None and not retained_reservation:
                await self._release_run_slot(reservation)
            if idempotency_reservation is not None:
                try:
                    await asyncio.to_thread(idempotency_manager.release, idempotency_reservation)
                except Exception as error:
                    logger.warning(
                        "Failed to release idempotency reservation",
                        extra={"error_type": type(error).__name__},
                    )
        logger.info(
            "agent_run_accepted",
            extra={
                "run_id": str(record.get("run_id") or ""),
                "session_id": session_id,
                "background": bool(req.background),
            },
        )
        if req.background:
            return self._start_background(record, query, req.start_agent, context)
        return await self._execute_foreground(record, query, req.start_agent, context)

    async def _reserve_run_slot(self, owner_id: str):
        from application.runtime.active_run_admission import (
            ActiveRunLimitExceeded,
            RedisActiveRunAdmission,
        )

        if isinstance(self.active_run_admission, RedisActiveRunAdmission):
            try:
                return await asyncio.to_thread(
                    self.active_run_admission.reserve,
                    owner_id,
                    self._active_run_limit("MAX_ACTIVE_RUNS_PER_CLIENT", 4, 256),
                    self._active_run_limit("MAX_ACTIVE_RUNS_GLOBAL", 64, 4096),
                )
            except ActiveRunLimitExceeded as error:
                detail = (
                    "active_run_client_limit_exceeded"
                    if error.scope == "client"
                    else "active_run_global_limit_exceeded"
                )
                raise HTTPException(status_code=429, detail=detail) from error
            except Exception as error:
                raise HTTPException(
                    status_code=503,
                    detail="active_run_admission_unavailable",
                ) from error

        lock = getattr(self, "run_admission_lock", None)
        if lock is None:
            self.run_admission_lock = asyncio.Lock()
            lock = self.run_admission_lock
        async with lock:
            def configured(name: str, default: int, maximum: int) -> int:
                try:
                    value = int(os.getenv(name, str(default)))
                except (TypeError, ValueError):
                    value = default
                return min(max(value, 1), maximum)

            per_owner_limit = configured("MAX_ACTIVE_RUNS_PER_CLIENT", 4, 256)
            global_limit = configured("MAX_ACTIVE_RUNS_GLOBAL", 64, 4096)
            active_records = [
                record for record in self.runs.values()
                if self._record_status(record) in {"running", "waiting_human", "waiting_client"}
            ]
            active_owner = sum(
                1 for record in active_records
                if str(record.get("client_id") or "anonymous") == owner_id
            )
            reservations = getattr(self, "run_reservations", {})
            reserved_owner = reservations.get(owner_id, 0)
            reserved_total = sum(reservations.values())
            if active_owner + reserved_owner >= per_owner_limit:
                raise HTTPException(status_code=429, detail="active_run_client_limit_exceeded")
            if len(active_records) + reserved_total >= global_limit:
                raise HTTPException(status_code=429, detail="active_run_global_limit_exceeded")
            reservations[owner_id] = reserved_owner + 1
            self.run_reservations = reservations
            return owner_id

    async def _release_run_slot(self, owner_id) -> None:
        from application.runtime.active_run_admission import ActiveRunReservation, RedisActiveRunAdmission

        if isinstance(owner_id, ActiveRunReservation):
            if isinstance(self.active_run_admission, RedisActiveRunAdmission):
                await asyncio.to_thread(self.active_run_admission.release, owner_id)
            return

        lock = getattr(self, "run_admission_lock", None)
        if lock is None:
            return
        async with lock:
            reservations = getattr(self, "run_reservations", {})
            remaining = reservations.get(owner_id, 0) - 1
            if remaining > 0:
                reservations[owner_id] = remaining
            else:
                reservations.pop(owner_id, None)

    def get_run_by_idempotency_key(
        self, session_id: str, client_id: str, key: str, fingerprint: str
    ) -> Optional[Dict[str, Any]]:
        if getattr(self, "run_store_backend", "file") == "redis":
            reservations = getattr(self, "idempotency_reservations", None)
            if reservations is not None:
                try:
                    reservation = reservations.lookup(client_id, session_id, key, fingerprint)
                    if reservation.status == "conflict":
                        raise HTTPException(status_code=409, detail="Idempotency payload mismatch")
                    if reservation.status == "existing" and reservation.run_id:
                        stored = self.shared_run_store.get(reservation.run_id)
                        if stored is not None:
                            snapshot = stored[1]
                            owner_id = str(snapshot.get("runtime_owner_worker_id") or "")
                            if owner_id and owner_id != str(self.runtime_worker_id):
                                record = self._restore_run_record(snapshot)
                                if record is None:
                                    raise HTTPException(status_code=503, detail="Shared Run snapshot is invalid")
                                self._assert_owner(record, client_id)
                                if record.get("idempotency_fingerprint") != fingerprint:
                                    raise HTTPException(status_code=409, detail="Idempotency payload mismatch")
                                return self._response(record)
                except HTTPException:
                    raise
                except Exception as error:
                    raise HTTPException(status_code=503, detail="Shared Run idempotency lookup is unavailable") from error
        records = list(self.runs.values())
        if getattr(self, "run_store_backend", "file") == "redis":
            try:
                from interfaces.http.routes.agent_run_store import SHARED_RUN_STORE_METADATA_ID
                for local in records:
                    if local.get("session_id") == session_id and local.get("idempotency_key") == key:
                        self._refresh_shared_run_record(str(local.get("run_id") or ""))
                for run_id, _, _ in self.shared_run_store.list():
                    if run_id == SHARED_RUN_STORE_METADATA_ID or run_id in self.runs:
                        continue
                    record = self._refresh_shared_run_record(run_id)
                    if record is not None:
                        records.append(record)
                records = list(self.runs.values())
            except HTTPException:
                raise
            except Exception as error:
                raise HTTPException(status_code=503, detail="Shared Run Store lookup is unavailable") from error
        for record in records:
            if record.get("session_id") != session_id or record.get("idempotency_key") != key:
                continue
            self._assert_owner(record, client_id)
            if record.get("idempotency_fingerprint") != fingerprint:
                raise HTTPException(status_code=409, detail="Idempotency payload mismatch")
            message_saved = self._persist_final_message(record)
            store_saved = not self.store_enabled or self._save_store()
            if not message_saved:
                raise HTTPException(status_code=503, detail="Final Conversation message persistence failed")
            if not store_saved:
                raise HTTPException(status_code=503, detail="Run state persistence failed")
            return self._response(record)
        return None

    def _session_start_lock_for(self, session_id: str):
        from application.runtime.resource_lock import (
            ValidatedResourceLockContext,
            get_global_resource_lock_manager,
        )

        return ValidatedResourceLockContext(
            get_global_resource_lock_manager(),
            f"session-start:{session_id}",
        )

    def _prepare_run_locked(
        self, req: Any, client_id: str,
        client_identity: Optional[Dict[str, Any]], session_id: str,
        before_start: Optional[Callable[[str, str], None]],
        active_run_reservation=None,
    ) -> tuple[Dict[str, Any], Any, Dict[str, Any]]:
        run_id = str(uuid.uuid4())
        query = req.query if req.query is not None else (req.messages or "")
        context = self._prepared_context(req, client_id, client_identity)
        context.update({"run_id": run_id, "session_id": session_id})
        runtime = self._create_initialized_runtime(
            session_id, run_id, query, req.start_agent, context
        )
        try:
            self._refresh_runtime_client_context(runtime, client_id, client_identity)
        except Exception:
            self._cleanup_runtime_mcp({"runtime": runtime})
            raise
        record = self._record(
            run_id,
            session_id,
            runtime,
            runtime.get_state(),
            client_id=client_id,
            owner_id=str(context.get("owner_id") or client_id),
            active_run_reservation=(
                self._serialize_active_run_reservation(active_run_reservation)
                if active_run_reservation is not None
                else None
            ),
        )
        previous_run_id = self.session_latest.get(session_id)
        self._register_run_record(record, req, session_id)
        try:
            self._persist_run_acceptance(runtime, before_start, run_id, session_id)
        except RunStoreAcceptanceError:
            self._rollback_run_acceptance(run_id, session_id, previous_run_id, record)
            raise
        except Exception as error:
            self._mark_conversation_acceptance_failed(record, error)
            raise HTTPException(
                status_code=503,
                detail="User Conversation message persistence failed",
            ) from error
        return record, query, context

    def _create_initialized_runtime(
        self, session_id: str, run_id: str, query: Any, start_agent: str,
        context: Dict[str, Any],
    ) -> Any:
        runtime = self.create_runtime(session_id)
        try:
            self._initialize_runtime(runtime, run_id, query, start_agent, context)
        except Exception:
            self._cleanup_runtime_mcp({"runtime": runtime})
            raise
        return runtime

    def _initialize_runtime(
        self, runtime: Any, run_id: str, query: Any, start_agent: str,
        context: Dict[str, Any],
    ) -> None:
        initialize = getattr(runtime, "initialize_run", None)
        if callable(initialize):
            initialize(run_id, query, start_agent, context)
            return
        state = runtime.get_state()
        state.context.update(context, initial_input=query, original_query=query)
        state.current_agent = start_agent

    def _register_run_record(self, record: Dict[str, Any], req: Any, session_id: str) -> None:
        record["idempotency_key"] = req.idempotency_key
        record["idempotency_fingerprint"] = req._idempotency_fingerprint
        record["state"].status = RuntimeStatus.RUNNING
        self.runs[record["run_id"]] = record
        self.session_latest[session_id] = record["run_id"]

    def _persist_run_acceptance(
        self, runtime: Any, hook: Optional[Callable[[str, str], None]],
        run_id: str, session_id: str,
    ) -> None:
        self._bind_runtime_persistence(runtime)
        if self.store_enabled and not self._save_store():
            raise RunStoreAcceptanceError("Run acceptance persistence is unavailable")
        self._run_acceptance_hook(hook, run_id, session_id)

    def _mark_conversation_acceptance_failed(self, record, error: Exception) -> None:
        runtime = record.get("runtime")
        state = runtime.get_state() if runtime is not None else record.get("state")
        if state is not None:
            state.status = RuntimeStatus.FAILED
            state.error_message = "User Conversation message persistence failed"
            record["state"] = state
        self._cleanup_runtime_mcp(record)
        if self.store_enabled and not self._save_store():
            logging.getLogger(__name__).exception("Failed to persist Run after Conversation acceptance failure")

    def _run_acceptance_hook(
        self, hook: Optional[Callable[[str, str], None]], run_id: str, session_id: str
    ) -> None:
        if hook is not None:
            hook(run_id, session_id)

    def _rollback_run_acceptance(
        self, run_id: str, session_id: str, previous_run_id: Optional[str],
        record: Dict[str, Any],
    ) -> None:
        self.runs.pop(run_id, None)
        if previous_run_id is None:
            self.session_latest.pop(session_id, None)
        else:
            self.session_latest[session_id] = previous_run_id
        self._cleanup_runtime_mcp(record)
        self._save_store()

    async def _execute_foreground(
        self, record: Dict[str, Any], query: Any, start_agent: str, context: Dict[str, Any]
    ) -> Dict[str, Any]:
        state = await record["runtime"].execute(
            query, start_agent=start_agent, initial_context=context
        )
        record["state"] = state
        await self._cleanup_runtime_mcp_if_terminal(record)
        if self.store_enabled and not self._save_store():
            raise HTTPException(status_code=503, detail="Run state persistence failed")
        message_saved = self._persist_final_message(record)
        store_saved = not self.store_enabled or self._save_store()
        if not message_saved:
            raise HTTPException(
                status_code=503,
                detail="Final Conversation message persistence failed",
            )
        if not store_saved:
            raise HTTPException(status_code=503, detail="Run state persistence failed")
        return self._response(record)

