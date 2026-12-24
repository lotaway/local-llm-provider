import asyncio
import hmac
import json
import logging
import math
import os
import threading
from types import SimpleNamespace
import time
import uuid
from typing import Any, Dict, Literal, Optional

import httpx

from fastapi import APIRouter, Header, HTTPException, Query, Request
from fastapi.responses import Response
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, model_validator

from clients.agents.agent_runtime import AgentRuntime, RUNTIME_ENVIRONMENT_CONTEXT_KEYS
from domain.sensitive_data import redact_persisted_data, redact_persisted_text, redact_public_data
from clients.agents.context_storage import ContextStorage, MemoryContextStorage
from clients.agents.runtime_factory import RuntimeFactory
from clients.agents.runtime_state import RuntimeStatus
from interfaces.http.routes.agent_client_registry import ClientRegistrationRequest, ClientRegistryMixin
from interfaces.http.routes.agent_run_store import AgentRunStoreMixin
from interfaces.http.routes.agent_run_conversation import AgentRunConversationMixin
from interfaces.http.routes.agent_run_acceptance import AgentRunAcceptanceMixin
from interfaces.http.routes.session_routes import router as session_router
from interfaces.http.routes.run_conversation import create_run_with_conversation

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/v1/agents", tags=["agents"])
router.include_router(session_router)


class ContextPolicyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    mode: Literal["continue", "current_only", "window"] = "continue"
    history_limit: int = Field(default=100, ge=1, le=100, strict=True)


def _assert_single_process_deployment() -> None:
    for name in ("WEB_CONCURRENCY", "UVICORN_WORKERS", "GUNICORN_WORKERS"):
        configured = os.getenv(name, "").strip()
        if not configured:
            continue
        try:
            workers = int(configured)
        except ValueError as error:
            raise RuntimeError(f"{name} must be a positive integer") from error
        if workers < 1:
            raise RuntimeError(f"{name} must be a positive integer")
        if workers > 1:
            raise RuntimeError(
                "Agent Host requires one process per instance because its local Runtime state is process-local; use registered single-process instances for horizontal scaling"
            )


def _quota_bytes(value: Any, name: str, default: int) -> None:
    try:
        maximum = int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        maximum = default
    maximum = min(max(maximum, 1024), 16 * 1024 * 1024)
    size = len(json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str).encode("utf-8"))
    if size > maximum:
        raise ValueError(f"{name.lower()}_exceeded")


class OrchestrationRequestPolicy(BaseModel):
    mode: Literal["auto", "single_agent"] = "auto"
    allowed_agents: list[str] = Field(default_factory=list, max_length=5)
    max_tasks: Optional[int] = Field(default=None, ge=1, le=128)
    max_parallel_tasks: Optional[int] = Field(default=None, ge=1, le=64)
    max_parallel_tasks_per_agent: Optional[int] = Field(default=None, ge=1, le=64)

    @model_validator(mode="after")
    def validate_agent_names(self):
        if any(not name or len(name) > 128 for name in self.allowed_agents):
            raise ValueError("orchestration_agent_name_invalid")
        if len(set(self.allowed_agents)) != len(self.allowed_agents):
            raise ValueError("orchestration_agent_names_must_be_unique")
        return self


class RunRequest(BaseModel):
    query: Any = None
    messages: Optional[list] = None
    session_id: Optional[str] = Field(default=None, max_length=128)
    idempotency_key: Optional[str] = Field(default=None, min_length=1, max_length=128)
    _idempotency_fingerprint: Optional[str] = PrivateAttr(default=None)
    start_agent: str = Field(default="qa", min_length=1, max_length=128)
    context: Dict[str, Any] = Field(default_factory=dict)
    client_capabilities: list[str] = Field(default_factory=list, max_length=64)
    context_policy: ContextPolicyRequest = Field(default_factory=ContextPolicyRequest)
    orchestration_policy: OrchestrationRequestPolicy = Field(default_factory=OrchestrationRequestPolicy)
    background: bool = True

    @model_validator(mode="after")
    def validate_request_quotas(self):
        if self.messages is not None and len(self.messages) > 100:
            raise ValueError("run_message_count_exceeded")
        _quota_bytes(
            self.query if self.query is not None else self.messages,
            "AGENT_RUN_INPUT_MAX_BYTES",
            131072,
        )
        _quota_bytes(self.context, "AGENT_RUN_CONTEXT_MAX_BYTES", 262144)
        _quota_bytes(self.model_dump(exclude={"_idempotency_fingerprint"}), "AGENT_RUN_REQUEST_MAX_BYTES", 1048576)
        if any(not item or len(item) > 128 for item in self.client_capabilities):
            raise ValueError("client_capability_invalid")
        return self


class DecisionRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=128)
    pending_id: str = Field(min_length=1, max_length=128)
    decision: Literal[
        "approve",
        "reject",
        "authorization_completed",
        "cancel",
        "mark_completed",
        "confirm_retry",
    ] = Field(description="Decision allowed by the current pending kind")
    feedback: str = Field(default="", max_length=8192)
    data: Any = None

    @model_validator(mode="after")
    def validate_data_quota(self):
        _quota_bytes(self.data, "AGENT_DECISION_DATA_MAX_BYTES", 65536)
        return self


class ClientExecutionResultRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=128)
    execution_id: str = Field(min_length=1, max_length=128)
    success: bool = True
    data: Any = None
    error: str = Field(default="", max_length=8192)

    @model_validator(mode="after")
    def validate_data_quota(self):
        _quota_bytes(self.data, "AGENT_CLIENT_RESULT_MAX_BYTES", 262144)
        return self


class AgentRunManager(AgentRunAcceptanceMixin, AgentRunStoreMixin, AgentRunConversationMixin, ClientRegistryMixin):
    def __init__(self) -> None:
        _assert_single_process_deployment()
        self.runs: Dict[str, Dict[str, Any]] = {}
        self.session_latest: Dict[str, str] = {}
        self.tasks: Dict[str, asyncio.Task] = {}
        self.locks: Dict[str, asyncio.Lock] = {}
        self.run_admission_lock = asyncio.Lock()
        self.run_reservations: Dict[str, int] = {}
        self.client_registry: Dict[str, Dict[str, Any]] = {}
        self.shared_client_registry = None
        self._shared_context_storage = None
        self.session_context_service = None
        self._memory_context_service = None
        self._memory_context_service_initialized = False
        self._memory_dependencies = None
        self._memory_extraction_service_instance = None
        self._session_deletion_service_instance = None
        self._memory_worker_task = None
        self._store_lock = threading.RLock()
        self.store_path = os.getenv("AGENT_RUN_STORE_PATH", "").strip()
        self.run_store_backend = os.getenv("AGENT_RUN_STORE_BACKEND", "file").strip().lower()
        if self.run_store_backend not in {"file", "redis"}:
            raise RuntimeError("AGENT_RUN_STORE_BACKEND must be file or redis")
        configured_public_url = os.getenv("AGENT_HOST_PUBLIC_URL", "").strip()
        if configured_public_url:
            required_backends = (
                "RUN_ADMISSION_BACKEND",
                "RESOURCE_LOCK_BACKEND",
                "GLOBAL_CONCURRENCY_BACKEND",
                "RUN_QUOTA_BACKEND",
            )
            for backend_name in required_backends:
                configured_backend = os.getenv(backend_name, "memory").strip().lower() or "memory"
                if configured_backend != "redis":
                    raise RuntimeError(
                        f"Multi-instance Host registration requires {backend_name}=redis"
                    )
        configured_worker_id = os.getenv("AGENT_HOST_WORKER_ID", "").strip()
        self.runtime_worker_id = configured_worker_id or uuid.uuid4().hex
        self.runtime_worker_base_url = os.getenv("AGENT_HOST_PUBLIC_URL", "").strip().rstrip("/")
        self.runtime_worker_internal_token = os.getenv("AGENT_HOST_INTERNAL_TOKEN", "").strip()
        self.runtime_worker_registry = None
        self.runtime_worker_lease = None
        self.runtime_worker_heartbeat_task = None
        if self.runtime_worker_base_url and not configured_worker_id:
            raise RuntimeError("AGENT_HOST_WORKER_ID is required when AGENT_HOST_PUBLIC_URL is configured")
        if self.runtime_worker_base_url and self.run_store_backend != "redis":
            raise RuntimeError("Runtime worker registration requires AGENT_RUN_STORE_BACKEND=redis")
        if self.runtime_worker_base_url and len(self.runtime_worker_internal_token) < 32:
            raise RuntimeError("Multi-instance Host registration requires AGENT_HOST_INTERNAL_TOKEN with at least 32 characters")
        from application.runtime.active_run_admission import get_active_run_admission
        self.active_run_admission = get_active_run_admission()
        self.active_run_lease_tasks: Dict[str, asyncio.Task] = {}
        self.store_enabled = (
            self.run_store_backend == "redis"
            or os.getenv("AGENT_RUN_STORE_ENABLED", "").lower() in {"1","true","yes"}
            or bool(self.store_path)
        )
        self._store_versions: Dict[str, int] = {}
        self.idempotency_reservations = None
        if self.run_store_backend == "redis":
            from application.runtime.shared_run_store import get_shared_run_store
            from application.runtime.idempotency_reservation import RedisIdempotencyReservations
            self.shared_run_store = get_shared_run_store()
            from application.runtime.runtime_worker_registry import RedisRuntimeWorkerRegistry
            self.runtime_worker_registry = RedisRuntimeWorkerRegistry(
                self.shared_run_store.client,
                os.getenv("AGENT_HOST_WORKER_REGISTRY_PREFIX", "agent_runtime_worker:").strip() or "agent_runtime_worker:",
            )
            from application.runtime.client_registry import RedisClientRegistry
            self.shared_client_registry = RedisClientRegistry(
                self.shared_run_store.client,
                os.getenv("RUN_CLIENT_REGISTRY_REDIS_PREFIX", "agent_client_registry:").strip() or "agent_client_registry:",
            )
            try:
                idempotency_lease = int(os.getenv("RUN_IDEMPOTENCY_RESERVATION_LEASE_SECONDS", "900"))
            except (TypeError, ValueError):
                idempotency_lease = 900
            idempotency_lease = min(max(idempotency_lease, 30), 86400)
            self.idempotency_reservations = RedisIdempotencyReservations(
                self.shared_run_store.client,
                os.getenv("RUN_IDEMPOTENCY_REDIS_PREFIX", "agent_idempotency:").strip() or "agent_idempotency:",
                idempotency_lease,
            )
        from application.runtime.active_run_admission import RedisActiveRunAdmission
        if isinstance(self.active_run_admission, RedisActiveRunAdmission) and not self.store_enabled:
            raise RuntimeError("Redis active Run admission requires a durable Run Store")
        if self.store_enabled:
            self._load_store()

    async def startup(self) -> None:
        from application.runtime.active_run_admission import (
            ActiveRunLimitExceeded,
            ActiveRunReservation,
            RedisActiveRunAdmission,
        )

        worker_registry = getattr(self, "runtime_worker_registry", None)
        worker_base_url = getattr(self, "runtime_worker_base_url", "")
        if worker_registry is not None and worker_base_url and getattr(self, "runtime_worker_lease", None) is None:
            lease_seconds = self._active_run_limit("AGENT_HOST_WORKER_LEASE_SECONDS", 30, 3600)
            self.runtime_worker_lease = await asyncio.to_thread(
                worker_registry.register,
                getattr(self, "runtime_worker_id", ""),
                self.runtime_worker_base_url,
                max(10, lease_seconds),
            )
            self.runtime_worker_heartbeat_task = asyncio.create_task(
                self._heartbeat_runtime_worker(max(10, lease_seconds))
            )
        if not isinstance(self.active_run_admission, RedisActiveRunAdmission):
            return
        for record in list(self.runs.values()):
            if self._record_status(record) not in {"running", "waiting_human", "waiting_client"}:
                continue
            saved = record.get("active_run_reservation")
            reservation = None
            if isinstance(saved, dict):
                try:
                    reservation = ActiveRunReservation(
                        owner_id=str(saved["owner_id"]),
                        token=str(saved["token"]),
                        expires_at=float(saved["expires_at"]),
                        lease_seconds=int(saved["lease_seconds"]),
                        owner_key=str(saved["owner_key"]),
                        global_key=str(saved["global_key"]),
                    )
                except (KeyError, TypeError, ValueError):
                    reservation = None
            if reservation is None or not await asyncio.to_thread(
                self.active_run_admission.renew,
                reservation,
            ):
                try:
                    reservation = await asyncio.to_thread(
                        self.active_run_admission.reserve,
                        str(record.get("client_id") or "anonymous"),
                        self._active_run_limit("MAX_ACTIVE_RUNS_PER_CLIENT", 4, 256),
                        self._active_run_limit("MAX_ACTIVE_RUNS_GLOBAL", 64, 4096),
                    )
                except ActiveRunLimitExceeded as error:
                    raise RuntimeError("Recovered active Runs exceed shared admission limits") from error
            record["active_run_reservation"] = self._serialize_active_run_reservation(reservation)
            self._start_active_run_lease(record, reservation)
        self._save_store()

    async def _heartbeat_runtime_worker(self, lease_seconds: int) -> None:
        lease = self.runtime_worker_lease
        registry = self.runtime_worker_registry
        if lease is None or registry is None:
            return
        interval = min(
            self._active_run_limit("AGENT_HOST_WORKER_HEARTBEAT_SECONDS", 10, 300),
            max(1, lease_seconds // 3),
        )
        while True:
            await asyncio.sleep(interval)
            try:
                renewed = await asyncio.to_thread(registry.heartbeat, lease)
            except Exception as error:
                logger.error(
                    "Runtime worker heartbeat failed",
                    extra={"worker_id": self.runtime_worker_id, "error_type": type(error).__name__},
                )
                renewed = False
            if not renewed:
                logger.error(
                    "Runtime worker registration lease was lost",
                    extra={"worker_id": self.runtime_worker_id},
                )
                self.runtime_worker_lease = None
                return

    @staticmethod
    def _active_run_limit(name: str, default: int, maximum: int) -> int:
        try:
            value = int(os.getenv(name, str(default)))
        except (TypeError, ValueError):
            value = default
        return min(max(value, 1), maximum)

    @staticmethod
    def _serialize_active_run_reservation(reservation) -> Dict[str, Any]:
        return {
            "owner_id": reservation.owner_id,
            "token": reservation.token,
            "expires_at": reservation.expires_at,
            "lease_seconds": reservation.lease_seconds,
            "owner_key": reservation.owner_key,
            "global_key": reservation.global_key,
        }

    def _start_active_run_lease(self, record: Dict[str, Any], reservation) -> None:
        run_id = str(record.get("run_id") or "")
        existing = self.active_run_lease_tasks.get(run_id)
        if existing is not None and not existing.done():
            return

        async def renew():
            interval = max(1, reservation.lease_seconds / 3)
            while True:
                await asyncio.sleep(interval)
                try:
                    renewed = await asyncio.to_thread(
                        self.active_run_admission.renew,
                        reservation,
                    )
                except Exception:
                    renewed = False
                if not renewed:
                    logger.error("Active Run admission lease was lost", extra={"run_id": run_id})
                    await self._cancel_background_task(run_id)
                    await self._mark_cancelled(record)
                    await self._cleanup_runtime_mcp_if_terminal(record)
                    self._persist_final_message(record)
                    self._save_store()
                    return

        self.active_run_lease_tasks[run_id] = asyncio.create_task(renew())

    async def _release_active_run_lease(self, record: Dict[str, Any]) -> None:
        reservation_data = record.pop("active_run_reservation", None)
        run_id = str(record.get("run_id") or "")
        task = self.active_run_lease_tasks.pop(run_id, None)
        if task is not None and task is not asyncio.current_task() and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        if not isinstance(reservation_data, dict):
            return
        from application.runtime.active_run_admission import ActiveRunReservation, RedisActiveRunAdmission

        if not isinstance(self.active_run_admission, RedisActiveRunAdmission):
            return
        try:
            reservation = ActiveRunReservation(
                owner_id=str(reservation_data["owner_id"]),
                token=str(reservation_data["token"]),
                expires_at=float(reservation_data["expires_at"]),
                lease_seconds=int(reservation_data["lease_seconds"]),
                owner_key=str(reservation_data["owner_key"]),
                global_key=str(reservation_data["global_key"]),
            )
            await asyncio.to_thread(self.active_run_admission.release, reservation)
        except Exception as error:
            logger.error(
                "Failed to release active Run admission lease",
                extra={"run_id": run_id, "error_type": type(error).__name__},
            )

    def create_runtime(self, session_id: str) -> AgentRuntime:
        model = self._load_model()
        rag = self._load_rag(model)
        storage = self._context_storage()
        runtime = RuntimeFactory.create_with_all_agents(
            model, rag_instance=rag, session_id=session_id, context_storage=storage,
            max_iterations=RuntimeFactory._bounded_env_int("MAX_ITERATIONS", 100, 1000),
            session_context_service=self._session_context_service(model, rag),
        )
        return runtime

    def _session_context_service(self, model, rag=None):
        if self.session_context_service is not None:
            return self.session_context_service
        from application.conversation.session_context import ConversationSessionContextService
        from application.conversation.token_counter import ModelTokenCounter
        from bootstrap.container import get_container

        container = get_container()
        message_service = container.conversation_message_service()
        try:
            summary_service = container.conversation_summary_service()
        except Exception as error:
            logger.warning(
                "Session Summary service initialization failed",
                extra={"error_type": type(error).__name__},
            )
            summary_service = None
        memory_context_service = self._session_memory_context_service(rag)
        return ConversationSessionContextService(
            message_service, ModelTokenCounter(model), summary_service, memory_context_service
        )

    def _session_memory_context_service(self, rag=None):
        if self._memory_context_service_initialized:
            return self._memory_context_service
        try:
            from application.conversation.memory_context import ScopedMemoryContextService
            from bootstrap.molt_dependencies import build_molt_dependencies
            from infrastructure.rag.session_memory_retriever import LtmIndexSessionMemoryRetriever
            from bootstrap.container import get_container

            dependencies = build_molt_dependencies(rag)
            self._memory_dependencies = dependencies
            memory_repository = get_container().conversation_memory_repository()
            ltm_index = dependencies.ltm_index
            if ltm_index is None:
                self._memory_context_service_initialized = True
                return None
            self._memory_context_service = ScopedMemoryContextService(
                LtmIndexSessionMemoryRetriever(ltm_index, dependencies.neo4j_repo, memory_repository),
                reranker=getattr(rag, "reranker", None),
            )
            self._memory_context_service_initialized = True
            return self._memory_context_service
        except Exception as error:
            logger.warning("Session memory retriever initialization failed", extra={"error_type": type(error).__name__})
            self._memory_dependencies = SimpleNamespace(ltm_index=None, neo4j_repo=None)
            self._memory_context_service_initialized = True
            return None


    def _enqueue_memory_extraction(self, record: Dict[str, Any]) -> None:
        final_state = self._final_state(record)
        if not self._is_successful_final_state(final_state) or not record.get("final_message_id"):
            return
        try:
            service = self._memory_extraction_service()
            service.enqueue(
                record["run_id"], record["session_id"], record["client_id"], final_state["status"]
            )
            self._ensure_memory_extraction_worker()
        except Exception as error:
            logger.warning("Memory extraction enqueue failed", extra={"error_type": type(error).__name__})

    def _memory_extraction_service(self):
        dependencies = self._memory_dependencies
        if self._memory_extraction_service_instance is not None:
            indexer = getattr(self._memory_extraction_service_instance, "_indexer", None)
            existing_index = getattr(indexer, "_ltm_index", None)
            existing_graph = getattr(indexer, "_neo4j", None)
            if existing_index is not None or existing_graph is not None or dependencies is None:
                return self._memory_extraction_service_instance
            if getattr(dependencies, "ltm_index", None) is None and getattr(dependencies, "neo4j_repo", None) is None:
                return self._memory_extraction_service_instance
        from application.conversation.memory_extraction import ConversationMemoryExtractionService
        from bootstrap.container import get_container
        from infrastructure.conversation.ltm_memory_indexer import LtmMemoryIndexer

        container = get_container()
        indexer = LtmMemoryIndexer(
            getattr(dependencies, "ltm_index", None),
            getattr(dependencies, "neo4j_repo", None),
        )
        self._memory_extraction_service_instance = ConversationMemoryExtractionService(
            container.conversation_message_service(),
            container.conversation_memory_repository(),
            container.memory_extraction_job_repository(),
            memory_indexer=indexer,
        )
        return self._memory_extraction_service_instance

    def _session_deletion_service(self):
        if self._session_deletion_service_instance is not None:
            return self._session_deletion_service_instance
        from application.conversation.session_deletion import SessionDeletionService
        from bootstrap.container import get_container
        from bootstrap.molt_dependencies import build_molt_dependencies
        from infrastructure.conversation.ltm_memory_indexer import LtmMemoryIndexer
        import globals as backend_globals

        container = get_container()
        dependencies = self._memory_dependencies or build_molt_dependencies(
            getattr(backend_globals, "local_rag", None)
        )
        indexer = LtmMemoryIndexer(
            getattr(dependencies, "ltm_index", None),
            getattr(dependencies, "neo4j_repo", None),
        )
        self._session_deletion_service_instance = SessionDeletionService(
            container.conversation_session_service(),
            container.session_deletion_job_repository(),
            container.conversation_message_repository(),
            container.conversation_summary_repository(),
            container.conversation_memory_repository(),
            container.memory_extraction_job_repository(),
            self,
            indexer,
            worker_id=self.runtime_worker_id,
            worker_registry=self.runtime_worker_registry,
        )
        return self._session_deletion_service_instance

    async def delete_session(self, session_id: str, owner_id: str) -> Dict[str, Any]:
        result = await self._session_deletion_service().delete(session_id, owner_id)
        self._ensure_memory_extraction_worker()
        return result

    def get_session_deletion_status(self, session_id: str, owner_id: str) -> Dict[str, Any]:
        return self._session_deletion_service().get_status(session_id, owner_id)

    def _ensure_memory_extraction_worker(self) -> None:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        worker_task = getattr(self, "_memory_worker_task", None)
        if worker_task is None or worker_task.done():
            self._memory_worker_task = loop.create_task(self._run_memory_extraction_worker())

    async def _run_memory_extraction_worker(self) -> None:
        while True:
            processed = False
            if getattr(self, "_memory_dependencies", None) is not None:
                try:
                    processed = await asyncio.to_thread(self._memory_extraction_service().process_next)
                except asyncio.CancelledError:
                    raise
                except Exception as error:
                    logger.warning("Memory extraction worker failed", extra={"error_type": type(error).__name__})
            deletion_service = getattr(self, "_session_deletion_service_instance", None)
            if deletion_service is not None:
                try:
                    process_next = getattr(deletion_service, "process_next_async", None)
                    if callable(process_next):
                        deleted = await process_next()
                    else:
                        deleted = await asyncio.to_thread(deletion_service.process_next)
                    processed = bool(deleted) or processed
                except asyncio.CancelledError:
                    raise
                except Exception as error:
                    logger.warning("Session deletion worker failed", extra={"error_type": type(error).__name__})
            if not processed:
                await asyncio.sleep(1)

    def _bind_runtime_persistence(self, runtime: AgentRuntime) -> None:
        if getattr(runtime, "_host_persistence_bound", False):
            return
        runtime._host_persistence_bound = True
        runtime.single_agent_fencing_enabled = (
            self.store_enabled and getattr(self, "run_store_backend", "file") == "redis"
        )
        if self.store_enabled:
            def persist_owned_run():
                run_id = str(runtime.state.context.get("run_id") or "")
                record = self.runs.get(run_id)
                owner_epoch = int(getattr(runtime, "runtime_owner_epoch", 1) or 1)
                if (
                    not isinstance(record, dict)
                    or record.get("runtime_owner_worker_id") != self.runtime_worker_id
                    or record.get("runtime_owner_epoch") != owner_epoch
                    or getattr(runtime, "runtime_owner_worker_id", "") != self.runtime_worker_id
                ):
                    raise RuntimeError("run_owner_fence_lost")
                if getattr(self, "run_store_backend", "file") == "redis":
                    stored = self.shared_run_store.get(run_id)
                    if not isinstance(stored, tuple) or len(stored) != 2:
                        raise RuntimeError("run_owner_fence_lost")
                    version, snapshot = stored
                    if (
                        not isinstance(snapshot, dict)
                        or snapshot.get("runtime_owner_worker_id") != self.runtime_worker_id
                        or snapshot.get("runtime_owner_epoch") != owner_epoch
                    ):
                        raise RuntimeError("run_owner_fence_lost")
                    self._store_versions[run_id] = version
                    if not self._save_owned_run_checkpoint(run_id):
                        raise RuntimeError("run_owner_fence_lost")
                elif not self._save_store():
                    raise RuntimeError("run_owner_fence_lost")
                return True

            runtime._persist_callback = persist_owned_run
        observability = getattr(runtime, "task_observability", None)
        add_event_sink = getattr(observability, "add_event_sink", None)
        if callable(add_event_sink):
            async def sink(event):
                record = self.runs.get(str(event.run_id))
                if record is None:
                    return
                serialized = self._serialize_task_event(event)
                with self._store_lock:
                    events = record.setdefault("events", [])
                    events.append(serialized)
                    if len(events) > 2000:
                        del events[:len(events) - 2000]
                    should_save = self.store_enabled and len(events) % 25 == 0
                if should_save:
                    persist = getattr(runtime, "_persist_callback", None)
                    if callable(persist):
                        await asyncio.to_thread(persist)

            add_event_sink(sink)

    @staticmethod
    def _serialize_task_event(event) -> Dict[str, Any]:
        allowed_types = {
            "task_queued", "task_started", "task_completed", "task_failed",
            "task_cancelled", "task_retry", "task_pending", "task_waiting",
            "dependency_wait", "resource_wait", "tool_call_started",
            "tool_call_completed", "tool_call_failed", "plan_created",
            "plan_revised", "run_completed", "run_failed", "run_cancelled",
            "llm_call",
        }
        def safe_code(value):
            code = str(value or "").split(":", 1)[0].strip()
            if not code or len(code) > 80 or not all(char.isalnum() or char in "._-" for char in code):
                return "task_failed" if value else None
            return code

        metadata = dict(getattr(event, "metadata", {}) or {})
        if "error_code" in metadata:
            metadata["error_code"] = safe_code(metadata["error_code"])
        return redact_public_data({
            "event_id": str(event.event_id),
            "run_id": str(event.run_id),
            "session_id": str(event.session_id),
            "task_id": str(event.task_id) if event.task_id is not None else None,
            "agent_name": str(event.agent_name) if event.agent_name is not None else None,
            "event_type": event.event_type if event.event_type in allowed_types else "unknown",
            "timestamp": float(event.timestamp),
            "status": event.status,
            "duration_ms": event.duration_ms,
            "queue_wait_ms": event.queue_wait_ms,
            "error_code": safe_code(event.error_code),
            "retry_count": event.retry_count,
            "metadata": metadata,
        })

    def _context_storage(self):
        if self._shared_context_storage is None:
            backend = self._context_storage_backend()
            self._shared_context_storage = self._create_context_storage(backend)
        return self._shared_context_storage

    @staticmethod
    def _context_storage_backend() -> str:
        value = os.getenv("CONTEXT_STORAGE_BACKEND") or os.getenv("AGENT_CONTEXT_STORAGE") or "memory"
        return value.strip().lower()

    def _create_context_storage(self, backend: str):
        if backend == "memory":
            return MemoryContextStorage()
        if backend == "redis":
            return self._redis_context_storage()
        if backend in {"postgres", "postgresql"}:
            return self._postgres_context_storage()
        logger.warning("Unknown context storage backend '%s', falling back to memory", backend)
        return MemoryContextStorage()

    @staticmethod
    def _redis_context_storage():
        from clients.agents.context_storage import RedisContextStorage

        return RedisContextStorage(os.getenv("REDIS_URL", "redis://localhost:6379/0"))

    @staticmethod
    def _postgres_context_storage():
        from clients.agents.context_storage import PostgreSQLContextStorage

        url = os.getenv("POSTGRES_URL") or os.getenv("DATABASE_URL") or ""
        return PostgreSQLContextStorage(url)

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

    def _resolve_session_id(self, session_id: Optional[str], client_id: str) -> str:
        if session_id is not None and not str(session_id).strip():
            raise HTTPException(status_code=400, detail="session_id must be omitted or non-empty")
        if getattr(self, "run_store_backend", "file") == "redis":
            self._refresh_shared_session_latest()
        sid = str(session_id).strip() if session_id else str(uuid.uuid4())
        latest = self.session_latest.get(sid)
        if latest and latest not in self.runs:
            self._refresh_shared_run_record(latest)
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
        for key in {
            "operation_approvals", "_active_operation_approval",
            "_approved_tool_execution", "pending_human_tool",
            "pending_client_execution", "permission_grants",
            "tool_permissions", "authorization_context", "approval_token",
            "task_id", "active_task_id", "current_task_id", "current_task",
            "task_plan", "task_results", "pending_task_decisions",
            "mcp_registry", "skill_registry", "available_mcp_tools",
            "capabilities", "planning_hints", "last_client_execution",
            "decided_client_execution_ids", "last_tool_result", "tool_results",
            "skill_results", "owner_id", "client_id", "client_role",
            "authorized_capabilities", "run_id", "session_id",
            "tool_arguments", "tool_result", "request_correlation_id",
            "operation", "tool_identity_fingerprint", "tool_schema_version",
            "resource_lock_manager", "permission_manager", "client_identity",
            "client_registration", "system_prompt", "developer_prompt",
            "system_message", "messages", "history", "current_agent",
            "agent_config", "model_config", "max_iterations", "prompt_template",
            "available_skills", "skill_load_errors", "available_figma_tools",
            "planning_policy", "llm_budget_policy", "default_model_id",
            "model_router", "model_catalog", "agent_registry", "tool_registry",
        }:
            context.pop(key, None)
        context["owner_id"] = client_id
        context["client_id"] = client_id
        context["client_role"] = str((client_identity or {}).get("role") or "client")
        context["authorized_capabilities"] = self._authorized_client_capabilities(client_id, client_identity)
        context["runtime_policy"] = self._resolve_context_policy(req.context_policy)
        context["orchestration_request_policy"] = req.orchestration_policy.model_dump(exclude_none=True)
        context.pop("client_capabilities", None)
        requested_caps = [str(c) for c in (req.client_capabilities or [])]
        context["client_capabilities"] = self._effective_client_capabilities(client_id, client_identity, requested_caps)
        return context

    @staticmethod
    def _resolve_context_policy(policy: ContextPolicyRequest) -> Dict[str, Any]:
        history_limit = 0 if policy.mode == "current_only" else 100
        if policy.mode == "window":
            history_limit = policy.history_limit
        return {
            "policy_version": "session-context-v2",
            "mode": policy.mode,
            "history_limit": history_limit,
        }

    def _start_background(self, record: Dict[str, Any], query: Any, start_agent: str, context: Dict[str, Any]) -> Dict[str, Any]:
        run_id = record["run_id"]
        runtime = record.get("runtime")
        if runtime is not None:
            runtime.runtime_owner_epoch = int(record.get("runtime_owner_epoch") or 1)
            runtime.runtime_owner_worker_id = str(record.get("runtime_owner_worker_id") or self.runtime_worker_id)
            self._bind_runtime_persistence(runtime)
        task = asyncio.create_task(self._run_background(record, query, start_agent, context))
        self.tasks[run_id] = task
        task.add_done_callback(lambda _: self.tasks.pop(run_id, None))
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
            logger.error("Background agent run failed", extra={"error_type": type(exc).__name__})
            state = runtime.get_state()
            state.status = RuntimeStatus.FAILED
            state.error_message = f"Run failed ({type(exc).__name__})"
            record["state"] = state
        finally:
            await self._cleanup_runtime_mcp_if_terminal(record)
            message_saved = self._persist_final_message(record)
            persist = getattr(runtime, "_persist_callback", None)
            try:
                store_saved = not self.store_enabled or bool(persist() if callable(persist) else self._save_store())
            except Exception:
                store_saved = False
            if not message_saved:
                logger.error("Completed Run is awaiting final Conversation message persistence")
            if not store_saved:
                logger.error("Completed Run state could not be persisted")

    def _record(
        self,
        run_id: str,
        session_id: str,
        runtime: AgentRuntime,
        state,
        client_id: str = "",
        owner_id: str = "",
        active_run_reservation: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        return {
            "run_id": run_id,
            "session_id": session_id,
            "runtime": runtime,
            "state": state,
            "client_id": client_id,
            "owner_id": owner_id or client_id,
            "runtime_owner_worker_id": self.runtime_worker_id,
            "runtime_owner_epoch": 1,
            "active_run_reservation": active_run_reservation,
            "decisions": [],
            "client_results": [],
            "events": [],
        }

    def _record_status(self, record: Dict[str, Any]) -> str:
        runtime = record.get("runtime")
        if runtime is not None:
            try:
                return str(runtime.get_state().status.value)
            except Exception:
                pass
        runtime_state = record.get("runtime_state")
        if isinstance(runtime_state, dict):
            status = str(runtime_state.get("status") or "")
            if status:
                return status
        stored = record.get("stored_response") or {}
        return str(stored.get("status") or "")

    def _lock_for(self, run_id: str):
        if (
            getattr(self, "run_store_backend", "file") == "redis"
            and os.getenv("RESOURCE_LOCK_BACKEND", "memory").strip().lower() == "redis"
        ):
            from application.runtime.resource_lock import (
                ValidatedResourceLockContext,
                get_global_resource_lock_manager,
            )
            return ValidatedResourceLockContext(
                get_global_resource_lock_manager(),
                f"agent-run:{run_id}",
            )
        lock = self.locks.get(run_id)
        if lock is None:
            lock = asyncio.Lock()
            self.locks[run_id] = lock
        return lock

    def _assert_owner(
        self,
        record: Dict[str, Any],
        client_id: str,
        client_identity: Optional[Dict[str, Any]] = None,
    ) -> None:
        owner = str(record.get("client_id") or "")
        is_admin = str((client_identity or {}).get("role") or "") == "admin"
        if not client_id or is_admin:
            return
        if owner and owner != client_id:
            raise HTTPException(status_code=403, detail="Run does not belong to client")

    def get_runtime_owner_worker(
        self,
        run_id: str,
        client_id: str = "",
        client_identity: Optional[Dict[str, Any]] = None,
        allow_offline: bool = False,
    ) -> Optional[Dict[str, Any]]:
        if self.run_store_backend != "redis":
            return None
        try:
            stored = self.shared_run_store.get(run_id)
        except Exception as error:
            raise HTTPException(status_code=503, detail="Shared Run state is unavailable") from error
        if stored is None:
            return None
        _, snapshot = stored
        if not isinstance(snapshot, dict):
            raise HTTPException(status_code=503, detail="Shared Run snapshot is invalid")
        self._assert_owner(snapshot, client_id, client_identity)
        response = snapshot.get("stored_response") or snapshot.get("response") or {}
        runtime_state = snapshot.get("runtime_state") or {}
        status = str(response.get("status") or runtime_state.get("status") or "")
        if status in {"completed", "failed", "max_iterations", "cancelled"}:
            return None
        owner_id = str(snapshot.get("runtime_owner_worker_id") or "").strip()
        if not owner_id:
            raise HTTPException(status_code=503, detail="Active Run owner is not recorded")
        if owner_id == self.runtime_worker_id:
            return None
        registry = self.runtime_worker_registry
        if registry is None:
            raise HTTPException(status_code=503, detail="Runtime worker registry is unavailable")
        try:
            worker = registry.get(owner_id)
        except Exception as error:
            raise HTTPException(status_code=503, detail="Runtime worker registry is unavailable") from error
        if not isinstance(worker, dict) or worker.get("status") != "online":
            if allow_offline:
                return None
            raise HTTPException(status_code=503, detail="Runtime owner worker is unavailable")
        try:
            expires_at = float(worker.get("expires_at") or 0)
        except (TypeError, ValueError):
            expires_at = 0
        base_url = str(worker.get("base_url") or "").strip().rstrip("/")
        if expires_at <= time.time() or not base_url:
            if allow_offline:
                return None
            raise HTTPException(status_code=503, detail="Runtime owner worker lease is unavailable")
        return worker

    def get_session_runtime_owner_worker(
        self,
        session_id: str,
        client_id: str = "",
        client_identity: Optional[Dict[str, Any]] = None,
        allow_offline: bool = False,
    ) -> Optional[Dict[str, Any]]:
        if self.run_store_backend != "redis":
            return None
        self._refresh_shared_session_latest()
        run_id = self.session_latest.get(session_id)
        if not run_id:
            return None
        return self.get_runtime_owner_worker(
            str(run_id), client_id, client_identity, allow_offline=allow_offline
        )

    def get_run(
        self, run_id: str, client_id: str = "",
        client_identity: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        record = self._refresh_shared_run_record(run_id)
        if not record:
            raise HTTPException(status_code=404, detail="Run not found")
        self._assert_owner(record, client_id, client_identity)
        message_saved = self._persist_final_message(record)
        response = self._response(record)
        self._persist_recovered_pending_projection(record, response)
        store_saved = not self.store_enabled or self._save_store()
        if not message_saved:
            raise HTTPException(status_code=503, detail="Final Conversation message persistence failed")
        if not store_saved:
            raise HTTPException(status_code=503, detail="Run state persistence failed")
        return response

    def get_context_metadata(
        self, run_id: str, client_id: str = "",
        client_identity: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        record = self._refresh_shared_run_record(run_id)
        if not record:
            raise HTTPException(status_code=404, detail="Run not found")
        self._assert_owner(record, client_id, client_identity)
        context = self._run_context(record)
        metadata = context.get("context_snapshot")
        return redact_persisted_data({
            "run_id": run_id,
            "context_snapshot": dict(metadata) if isinstance(metadata, dict) else {},
        })

    @staticmethod
    def _run_context(record: Dict[str, Any]) -> Dict[str, Any]:
        runtime = record.get("runtime")
        if runtime is not None:
            return runtime.get_state().context
        state = record.get("runtime_state") or {}
        context = state.get("context") or {}
        return context if isinstance(context, dict) else {}

    def get_session_status(
        self, session_id: str, client_id: str = "",
        client_identity: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        if getattr(self, "run_store_backend", "file") == "redis":
            self._refresh_shared_session_latest()
        run_id = self.session_latest.get(session_id)
        if not run_id:
            raise HTTPException(status_code=404, detail="Session not found")
        record = self._refresh_shared_run_record(run_id)
        if record:
            self._assert_owner(record, client_id, client_identity)
        return self.get_run(run_id, client_id=client_id, client_identity=client_identity)

    async def delete_session_runs(self, session_id: str, owner_id: str) -> list[str]:
        if not session_id or not owner_id:
            raise ValueError("session_id and owner_id are required")
        async with self._session_start_lock_for(session_id):
            return await self._delete_session_runs_locked(session_id, owner_id)

    async def _delete_session_runs_locked(self, session_id: str, owner_id: str) -> list[str]:
        if not session_id or not owner_id:
            raise ValueError("session_id and owner_id are required")
        if getattr(self, "run_store_backend", "file") == "redis":
            self._refresh_shared_session_latest()
            try:
                from interfaces.http.routes.agent_run_store import SHARED_RUN_STORE_METADATA_ID
                for run_id, _, snapshot in self.shared_run_store.list():
                    if run_id != SHARED_RUN_STORE_METADATA_ID and snapshot.get("session_id") == session_id:
                        self._refresh_shared_run_record(run_id)
            except HTTPException:
                raise
            except Exception as error:
                raise HTTPException(status_code=503, detail="Shared Session Runs are unavailable") from error
        run_ids = [
            run_id
            for run_id, record in self.runs.items()
            if record.get("session_id") == session_id and record.get("client_id") == owner_id
        ]
        storage = getattr(self, "_shared_context_storage", None)
        for run_id in run_ids:
            task = self.tasks.get(run_id)
            if task is not None and not task.done():
                task.cancel()
                try:
                    await asyncio.wait_for(task, timeout=5)
                except asyncio.CancelledError:
                    pass
                except asyncio.TimeoutError as error:
                    raise RuntimeError("Run task did not stop before Session deletion") from error
            record = self.runs.get(run_id)
            if record is not None:
                await self._acleanup_runtime_mcp(record)
            if storage is not None:
                deleted = await asyncio.to_thread(storage.delete, run_id)
                if deleted is False:
                    raise RuntimeError("Run ContextStorage deletion failed")
            self.tasks.pop(run_id, None)
            self.runs.pop(run_id, None)
            self.locks.pop(run_id, None)
        if self.session_latest.get(session_id) in run_ids or session_id in self.session_latest:
            self.session_latest.pop(session_id, None)
        if self.store_enabled and not self._save_store():
            raise RuntimeError("Run Store deletion failed")
        return run_ids

    def _rehydrate_runtime(self, record: Dict[str, Any]) -> Optional[AgentRuntime]:
        runtime = record.get("runtime")
        if runtime is not None:
            return runtime
        state_dict = record.get("runtime_state")
        if not self._is_resumable_state(record, state_dict):
            return None
        try:
            runtime = self.create_runtime(str(record.get("session_id") or ""))
        except Exception as error:
            logger.error(
                "Failed to reconstruct Run Runtime",
                extra={"run_id": record.get("run_id"), "error_type": type(error).__name__},
            )
            self._mark_recovery_failed(record, f"Runtime reconstruction failed ({type(error).__name__})")
            return None
        restored = self._restore_runtime_state(runtime, state_dict)
        if restored is None:
            runtime.close()
            self._mark_recovery_failed(record, "Run recovery state could not be restored")
            return None
        runtime.state = restored
        runtime.runtime_owner_epoch = int(record.get("runtime_owner_epoch") or 1)
        runtime.runtime_owner_worker_id = str(record.get("runtime_owner_worker_id") or self.runtime_worker_id)
        single_checkpoint = restored.context.get("single_agent_checkpoint")
        if isinstance(single_checkpoint, dict):
            single_checkpoint["run_owner_epoch"] = runtime.runtime_owner_epoch
            single_checkpoint["runtime_owner_worker_id"] = runtime.runtime_owner_worker_id
        if (
            restored.status == RuntimeStatus.RUNNING
            and (
                isinstance(restored.context.get("orchestration_resume_snapshot"), dict)
                or isinstance(single_checkpoint, dict)
            )
        ):
            runtime._run_prepared = True
        runtime.state.context.update({
            "run_id": str(record.get("run_id") or ""),
            "session_id": str(record.get("session_id") or runtime.session_id or ""),
            "owner_id": str(record.get("owner_id") or record.get("client_id") or ""),
            "client_id": str(record.get("client_id") or ""),
        })
        set_quota_scope = getattr(runtime, "set_quota_scope", None)
        if callable(set_quota_scope):
            set_quota_scope(
                record.get("owner_id") or record.get("client_id"),
                record.get("session_id") or runtime.session_id,
            )
        client_entry = self._client_registry_get(str(record.get("client_id") or ""))
        if isinstance(client_entry, dict):
            runtime.state.context["client_capabilities"] = list(client_entry.get("capabilities") or [])
        snapshot_ref = runtime.state.context.get("context_snapshot")
        if isinstance(snapshot_ref, dict):
            if runtime.session_context_service is None:
                runtime.close()
                self._mark_recovery_failed(record, "Run Conversation context cannot be restored")
                raise HTTPException(
                    status_code=409,
                    detail="Run Conversation context cannot be restored",
                )
            try:
                current_input = (
                    runtime.state.context.get("initial_input")
                    or runtime.state.context.get("original_query")
                )
                assembled = runtime._assemble_session_context(current_input, runtime.state.context)
                runtime.state.context.update(runtime._validated_session_context(assembled))
            except Exception as error:
                runtime.close()
                logger.error("Failed to restore Run Conversation context", extra={"error_type": type(error).__name__})
                self._mark_recovery_failed(record, "Run Conversation context snapshot is unavailable")
                raise HTTPException(
                    status_code=409,
                    detail="Run Conversation context snapshot is unavailable",
                ) from error
        try:
            refresh_binding = getattr(runtime, "_refresh_orchestration_binding", None)
            if callable(refresh_binding):
                refresh_binding()
        except Exception as error:
            runtime.close()
            self._mark_recovery_failed(record, f"Orchestration Runtime reconstruction failed ({type(error).__name__})")
            raise HTTPException(
                status_code=409,
                detail="Run orchestration recovery could not be initialized",
            ) from error
        record["runtime"] = runtime
        self._bind_runtime_persistence(runtime)
        if isinstance(single_checkpoint, dict):
            try:
                runtime._restore_single_agent_checkpoint_state()
            except RuntimeError:
                persist = getattr(runtime, "_persist_callback", None)
                if callable(persist):
                    try:
                        persist()
                    except Exception:
                        logger.error("Failed to persist Single-Agent recovery failure", extra={"run_id": record.get("run_id")})
        return runtime

    @staticmethod
    def _is_resumable_state(record: Dict[str, Any], state_dict: Any) -> bool:
        if not isinstance(state_dict, dict):
            return False
        status = str(state_dict.get("status") or (record.get("stored_response") or {}).get("status") or "")
        if status in {"waiting_human", "waiting_client"}:
            return True
        context = state_dict.get("context") or {}
        if not isinstance(context, dict) or context.get("initial_input") is None:
            return False
        snapshot = context.get("orchestration_resume_snapshot")
        if (
            status == "running"
            and isinstance(snapshot, dict)
            and snapshot.get("schema_version") == 2
            and isinstance(snapshot.get("dag"), dict)
        ):
            return True
        checkpoint = context.get("single_agent_checkpoint")
        if status != "running" or not isinstance(checkpoint, dict):
            return False
        task_epoch = checkpoint.get("task_epoch")
        owner_epoch = checkpoint.get("run_owner_epoch")
        record_owner_epoch = record.get("runtime_owner_epoch")
        record_owner_worker_id = record.get("runtime_owner_worker_id")
        phase = checkpoint.get("phase")
        budgets = checkpoint.get("budgets")
        deadline_at_unix = checkpoint.get("deadline_at_unix")
        if (
            not isinstance(budgets, dict)
            or set(budgets) != {"llm", "tool"}
            or any(value is not None and not isinstance(value, dict) for value in budgets.values())
            or deadline_at_unix != context.get("run_deadline_at_unix")
            or deadline_at_unix is not None and (
                isinstance(deadline_at_unix, bool)
                or not isinstance(deadline_at_unix, (int, float))
                or not math.isfinite(deadline_at_unix)
                or deadline_at_unix <= time.time()
            )
        ):
            return False
        if (
            checkpoint.get("schema_version") != 1
            or phase not in {
                "agent_execution_started",
                "tool_execution_started",
                "tool_execution_completed",
                "agent_result_completed",
                "pending",
                "step_completed",
            }
            or not isinstance(checkpoint.get("agent_name"), str)
            or not checkpoint.get("agent_name")
            or not isinstance(checkpoint.get("task_id"), str)
            or not checkpoint.get("task_id")
            or not isinstance(checkpoint.get("input_fingerprint"), str)
            or not checkpoint.get("input_fingerprint")
            or isinstance(task_epoch, bool)
            or not isinstance(task_epoch, int)
            or task_epoch < 1
            or isinstance(owner_epoch, bool)
            or not isinstance(owner_epoch, int)
            or owner_epoch < 1
            or isinstance(record_owner_epoch, bool)
            or not isinstance(record_owner_epoch, int)
            or owner_epoch != record_owner_epoch
            or not isinstance(record_owner_worker_id, str)
            or not record_owner_worker_id
            or checkpoint.get("runtime_owner_worker_id") != record_owner_worker_id
            or task_epoch != state_dict.get("iteration_count")
        ):
            return False
        if (
            phase not in {"step_completed", "agent_result_completed"}
            and checkpoint.get("agent_name") != state_dict.get("current_agent")
        ):
            return False
        if (
            phase == "agent_result_completed"
            and checkpoint.get("history_index") is None
            and checkpoint.get("agent_name") != state_dict.get("current_agent")
        ):
            return False
        return True

    def _mark_recovery_failed(self, record: Dict[str, Any], message: str) -> None:
        record["runtime_state"] = None
        record["stored_response"] = self._recovery_failure_response(
            str(record.get("run_id") or ""),
            str(record.get("session_id") or ""),
            message,
        )
        if self.store_enabled:
            self._save_store()

    def _restore_runtime_state(self, runtime: AgentRuntime, state_dict: Dict[str, Any]):
        try:
            restored = runtime.state.__class__.from_dict(state_dict)
        except (TypeError, ValueError, KeyError, AttributeError):
            return None
        self._restore_preserved_context(runtime, restored)
        return restored

    @staticmethod
    def _restore_preserved_context(runtime: AgentRuntime, restored: Any) -> None:
        try:
            preserved = runtime._preserved_context()
        except (AttributeError, RuntimeError, TypeError, ValueError):
            return
        for key in RUNTIME_ENVIRONMENT_CONTEXT_KEYS:
            restored.context.pop(key, None)
        restored.context.update(preserved)

    async def decide(
        self,
        run_id: str,
        req: DecisionRequest,
        client_id: str = "",
        client_identity: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        record = self._get_owned_record(run_id, client_id, client_identity)
        self._assert_session(record, req.session_id)
        async with self._lock_for(run_id):
            record = self._get_owned_record(run_id, client_id, client_identity)
            self._assert_session(record, req.session_id)
            if self._is_decision_replay(record, req):
                return await self._save_updated_record(record)
            runtime = self._require_resumable_runtime(record)
            if req.decision not in {"reject", "cancel", "mark_completed"}:
                await self._validate_decision_pending(runtime, req.pending_id)
                self._refresh_runtime_client_context(runtime, client_id, client_identity)
            await self._apply_decision(runtime, req)
            return await self._save_updated_record(record)

    def _refresh_runtime_client_context(
        self,
        runtime: AgentRuntime,
        client_id: str,
        client_identity: Optional[Dict[str, Any]],
    ) -> list[str]:
        if not client_id:
            current = list(runtime.state.context.get("client_capabilities") or [])
            self._rebuild_runtime_authorization_context(runtime)
            return current
        identity = client_identity or {}
        if str(identity.get("role") or "") == "admin":
            authorized = self._authorized_client_capabilities(client_id, identity)
            runtime.state.context.update({
                "client_id": client_id,
                "owner_id": client_id,
                "client_role": "admin",
                "authorized_capabilities": authorized,
            })
            self._rebuild_runtime_authorization_context(runtime)
            return list(runtime.state.context.get("client_capabilities") or [])
        requested = list(runtime.state.context.get("client_capabilities") or [])
        current = self._effective_client_capabilities(client_id, identity, requested)
        runtime.state.context.update({
            "client_id": client_id,
            "owner_id": client_id,
            "client_role": str(identity.get("role") or "client"),
            "authorized_capabilities": self._authorized_client_capabilities(client_id, identity),
            "client_capabilities": current,
        })
        self._rebuild_runtime_authorization_context(runtime)
        return current

    def _rebuild_runtime_authorization_context(self, runtime: AgentRuntime) -> None:
        if getattr(runtime, "model_router", None) is None:
            return
        from clients.agents.runtime_factory import RuntimeFactory

        old_registry = runtime.skill_registry
        task_agent = runtime.agents.get("task_mcp") or runtime.agents.get("task_figma")
        permission_manager = getattr(task_agent, "permission_manager", None)
        try:
            RuntimeFactory._setup_context(runtime, permission_manager)
        except Exception as error:
            new_registry = runtime.skill_registry
            if new_registry is not None and new_registry is not old_registry:
                try:
                    new_registry.close()
                except Exception as error:
                    logger.error("Failed to close incomplete Skill Run scope", extra={"error_type": type(error).__name__})
            runtime.skill_registry = old_registry
            skill_agent = runtime.agents.get("task_skill")
            if skill_agent is not None and old_registry is not None:
                try:
                    from application.runtime.resource_lock import get_global_resource_lock_manager
                    skill_agent.configure_registry(
                        old_registry, permission_manager, get_global_resource_lock_manager()
                    )
                except Exception as error:
                    logger.error("Failed to restore previous Skill Run scope", extra={"error_type": type(error).__name__})
            logger.error("Failed to rebuild Run authorization context", extra={"error_type": type(error).__name__})
            raise HTTPException(
                status_code=503,
                detail="Run authorization context could not be refreshed",
            ) from error
        if old_registry is not None and old_registry is not runtime.skill_registry:
            try:
                old_registry.close()
            except Exception as error:
                logger.error("Failed to close previous Skill Run scope", extra={"error_type": type(error).__name__})

    def _get_owned_record(
        self, run_id: str, client_id: str,
        client_identity: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        record = self._refresh_shared_run_record(run_id)
        if record is None:
            raise HTTPException(status_code=404, detail="Run not found")
        self._assert_owner(record, client_id, client_identity)
        return record


    async def _validate_decision_pending(self, runtime: AgentRuntime, pending_id: str) -> None:
        pending = runtime.state.context.get("pending_human_tool") or {}
        if str(pending.get("pending_id") or "") == pending_id:
            return
        lookup = getattr(runtime, "_orchestration_pending_payload", None)
        if callable(lookup):
            try:
                if await lookup(pending_id) is not None:
                    return
            except ValueError as error:
                raise HTTPException(status_code=409, detail=str(error)) from error
            except Exception as error:
                raise HTTPException(status_code=503, detail="Pending state is unavailable") from error
        raise HTTPException(status_code=409, detail="pending_id does not match current pending")

    @staticmethod
    def _record_runtime_context(record: Dict[str, Any]) -> Dict[str, Any]:
        runtime = record.get("runtime")
        if runtime is not None:
            state = runtime.get_state()
            context = getattr(state, "context", None)
            if isinstance(context, dict):
                return context
        state = record.get("runtime_state")
        if not isinstance(state, dict):
            state_object = record.get("state")
            serializer = getattr(state_object, "to_dict", None)
            state = serializer() if callable(serializer) else {}
        context = state.get("context") if isinstance(state, dict) else None
        return context if isinstance(context, dict) else {}

    def _is_decision_replay(self, record: Dict[str, Any], req: DecisionRequest) -> bool:
        decided = self._record_runtime_context(record).get("decided_pending_ids") or {}
        previous = decided.get(req.pending_id) if isinstance(decided, dict) else None
        if not isinstance(previous, dict):
            return False
        if previous.get("decision") and previous["decision"] != req.decision:
            raise HTTPException(status_code=409, detail="decision conflicts with previous submission")
        return True

    def _is_client_result_replay(
        self, record: Dict[str, Any], req: ClientExecutionResultRequest
    ) -> bool:
        decided = self._record_runtime_context(record).get("decided_client_execution_ids") or {}
        previous = decided.get(req.execution_id) if isinstance(decided, dict) else None
        if not isinstance(previous, dict):
            return False
        import hashlib
        import json

        payload = json.dumps(
            {"success": req.success, "data": req.data, "error": req.error or ""},
            sort_keys=True,
            default=str,
        )
        fingerprint = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        previous_fingerprint = previous.get("fingerprint")
        if not isinstance(previous_fingerprint, str) or not previous_fingerprint:
            raise HTTPException(status_code=409, detail="previous client execution result cannot be verified")
        if previous_fingerprint != fingerprint:
            raise HTTPException(status_code=409, detail="client execution result conflicts with previous submission")
        return True

    def _require_resumable_runtime(self, record: Dict[str, Any]) -> AgentRuntime:
        runtime = record.get("runtime") or self._rehydrate_runtime(record)
        if runtime is None:
            raise HTTPException(status_code=409, detail="Run is not resumable after server restart")
        return runtime

    async def _apply_decision(self, runtime: AgentRuntime, req: DecisionRequest) -> None:
        try:
            await runtime.handle_decision(
                approved=req.decision in {"approve", "authorization_completed"},
                feedback=req.feedback, data=req.data,
                decision=req.decision, pending_id=req.pending_id,
            )
        except ValueError as error:
            raise HTTPException(status_code=409, detail=redact_persisted_text(str(error))) from error
        except Exception as error:
            raise HTTPException(status_code=400, detail=redact_persisted_text(str(error))) from error

    async def _save_updated_record(self, record: Dict[str, Any]) -> Dict[str, Any]:
        await self._cleanup_runtime_mcp_if_terminal(record)
        message_saved = self._persist_final_message(record)
        store_saved = not self.store_enabled or self._save_store()
        if not message_saved:
            raise HTTPException(status_code=503, detail="Final Conversation message persistence failed")
        if not store_saved:
            raise HTTPException(status_code=503, detail="Run state persistence failed")
        return self._response(record)

    async def submit_client_result(
        self,
        run_id: str,
        req: ClientExecutionResultRequest,
        client_id: str = "",
        client_identity: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        record = self._get_owned_record(run_id, client_id, client_identity)
        self._assert_session(record, req.session_id)
        async with self._lock_for(run_id):
            record = self._get_owned_record(run_id, client_id, client_identity)
            self._assert_session(record, req.session_id)
            if self._is_client_result_replay(record, req):
                return await self._save_updated_record(record)
            runtime = self._require_resumable_runtime(record)
            pending = runtime.state.context.get("pending_client_execution") or {}
            if pending:
                pending_client_id = str(pending.get("client_id") or "")
                if pending_client_id and pending_client_id != client_id:
                    raise HTTPException(status_code=403, detail="Pending execution belongs to another client")
                if client_id and str((client_identity or {}).get("role") or "") != "admin":
                    current_capabilities = self._refresh_runtime_client_context(
                        runtime, client_id, client_identity
                    )
                    required = str(pending.get("required_capability") or "")
                    if required and required not in current_capabilities:
                        raise HTTPException(status_code=403, detail="Client capability was revoked")
                    pending["client_capabilities"] = current_capabilities
            await self._apply_client_result(runtime, req)
            return await self._save_updated_record(record)

    async def _apply_client_result(
        self, runtime: AgentRuntime, req: ClientExecutionResultRequest
    ) -> None:
        try:
            await runtime.handle_client_result(
                result_data=req.data, success=req.success, error=req.error,
                execution_id=req.execution_id, session_id=req.session_id,
            )
        except ValueError as error:
            raise HTTPException(status_code=409, detail=str(error)) from error
        except Exception as error:
            raise HTTPException(status_code=400, detail=str(error)) from error

    @staticmethod
    def _assert_session(record: Dict[str, Any], session_id: str) -> None:
        if not session_id:
            raise HTTPException(status_code=400, detail="session_id is required")
        if session_id != record["session_id"]:
            raise HTTPException(status_code=409, detail="session_id does not match run")

    def _cleanup_runtime_mcp(self, record: Dict[str, Any]) -> None:
        runtime = record.get("runtime")
        close = getattr(runtime, "close", None)
        if callable(close):
            try:
                close()
                return
            except Exception as error:
                logger.error("Failed to synchronously close Agent Runtime", extra={"error_type": type(error).__name__})
        aclose = getattr(runtime, "aclose", None)
        if callable(aclose):
            try:
                asyncio.get_running_loop().create_task(aclose())
            except RuntimeError:
                try:
                    asyncio.run(aclose())
                except Exception as error:
                    logger.error("Failed to asynchronously close Agent Runtime", extra={"error_type": type(error).__name__})
            return
        try:
            self._cleanup_legacy_runtime_mcp(runtime)
        except Exception as error:
            logger.error("Failed to close legacy MCP runtime resources", extra={"error_type": type(error).__name__})

    def _cleanup_legacy_runtime_mcp(self, runtime: Any) -> None:
        context = getattr(getattr(runtime, "state", None), "context", {})
        registry = context.get("mcp_registry") if isinstance(context, dict) else None
        if registry is None:
            return
        from utils.mcp_loader import stop_all
        stop_all(registry)

    async def _acleanup_runtime_mcp(self, record: Dict[str, Any]) -> None:
        runtime = record.get("runtime")
        if runtime is None:
            return
        aclose = getattr(runtime, "aclose", None)
        if callable(aclose):
            try:
                await aclose()
                return
            except Exception as error:
                logger.error("Failed to asynchronously close Agent Runtime", extra={"error_type": type(error).__name__})
        close = getattr(runtime, "close", None)
        if callable(close):
            try:
                await asyncio.to_thread(close)
                return
            except Exception as error:
                logger.error("Failed to close Agent Runtime", extra={"error_type": type(error).__name__})
        try:
            await asyncio.to_thread(self._cleanup_legacy_runtime_mcp, runtime)
        except Exception as error:
            logger.error("Failed to close legacy MCP runtime resources", extra={"error_type": type(error).__name__})

    async def _cleanup_runtime_mcp_if_terminal(self, record: Dict[str, Any]) -> None:
        status = self._record_status(record)
        if status in {"completed", "failed", "max_iterations", "cancelled"}:
            await self._acleanup_runtime_mcp(record)
            await self._release_active_run_lease(record)

    async def cancel_run(
        self, run_id: str, client_id: str = "",
        client_identity: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        record = self._get_owned_record(run_id, client_id, client_identity)
        async with self._lock_for(run_id):
            record = self._get_owned_record(run_id, client_id, client_identity)
            await self._cancel_background_task(run_id)
            await self._mark_cancelled(record)
            self._save_store()
            return self._response(record)

    async def _cancel_background_task(self, run_id: str) -> None:
        task = self.tasks.get(run_id)
        if task is None or task.done():
            return
        task.cancel()
        try:
            await asyncio.wait_for(asyncio.shield(task), timeout=0.1)
        except (asyncio.CancelledError, Exception):
            return

    async def _mark_cancelled(self, record: Dict[str, Any]) -> None:
        runtime = record.get("runtime")
        if runtime is None:
            self._mark_stored_cancelled(record)
            await self._release_active_run_lease(record)
            return
        cancel = getattr(runtime, "cancel", None)
        if callable(cancel):
            try:
                await cancel("host_cancelled")
            except Exception as error:
                logger.error(
                    "Failed to cancel Agent Runtime",
                    extra={"error_type": type(error).__name__},
                )
        state = runtime.get_state()
        if state.status.value in {"running", "waiting_human", "waiting_client", "cancelled"}:
            state.status = RuntimeStatus.FAILED
            state.error_message = "Run cancelled"
        await self._acleanup_runtime_mcp(record)
        await self._release_active_run_lease(record)

    @staticmethod
    def _mark_stored_cancelled(record: Dict[str, Any]) -> None:
        stored = record.get("stored_response") or {}
        stored["status"] = "failed"
        state = stored.setdefault("state", {})
        if isinstance(state, dict):
            state["status"] = "failed"
            state["error_message"] = "Run cancelled"
        runtime_state = record.get("runtime_state")
        if isinstance(runtime_state, dict):
            runtime_state["status"] = "failed"
            runtime_state["error_message"] = "Run cancelled"
            context = runtime_state.setdefault("context", {})
            if isinstance(context, dict):
                pending_by_task = {}
                for pending in context.get("task_pending_records") or []:
                    if not isinstance(pending, dict):
                        continue
                    if pending.get("task_id"):
                        pending_by_task[str(pending["task_id"])] = pending
                    if pending.get("status") == "claimed":
                        pending.setdefault("task_outcome", {
                            "error": "claimed_action_interrupted",
                            "side_effect_state": "uncertain",
                        })
                        pending["status"] = "cancelled"
                    elif pending.get("status") == "pending":
                        pending["status"] = "cancelled"
                context.pop("pending_human_tool", None)
                context.pop("pending_client_execution", None)
                context["pending_tasks"] = []
                context["orchestration_pending_tasks"] = []
                context["orchestration_waiting_task_ids"] = []
                context["orchestration_status"] = "cancelled"
        tasks = record.get("tasks") or []
        runtime_state = record.get("runtime_state")
        context = runtime_state.get("context") if isinstance(runtime_state, dict) else {}
        pending_by_task = {
            str(item.get("task_id")): item
            for item in context.get("task_pending_records", []) or []
            if isinstance(item, dict) and item.get("task_id")
        } if isinstance(context, dict) else {}
        for task in tasks:
            if isinstance(task, dict) and task.get("status") in {
                "pending", "ready", "running", "waiting_human", "waiting_client",
            }:
                pending = pending_by_task.get(str(task.get("task_id") or ""))
                outcome = pending.get("task_outcome") or {} if pending is not None else {}
                interrupted = isinstance(outcome, dict) and outcome.get("error") == "claimed_action_interrupted"
                task["status"] = "cancelled"
                task["progress"] = 100
                task["error_summary"] = "side_effect_uncertain" if interrupted else ""
        orchestration = record.get("orchestration")
        if isinstance(orchestration, dict):
            orchestration["status"] = "cancelled"
            orchestration["waiting_human_count"] = 0
            orchestration["waiting_client_count"] = 0
            orchestration["cancelled_count"] = sum(
                task.get("status") == "cancelled"
                for task in tasks
                if isinstance(task, dict)
            )
        stored_orchestration = stored.get("orchestration")
        if isinstance(stored_orchestration, dict):
            stored_orchestration["status"] = "cancelled"
            stored_orchestration["waiting_human_count"] = 0
            stored_orchestration["waiting_client_count"] = 0
        record["stored_response"] = stored

    def metrics_snapshot(self) -> Dict[str, Any]:
        statuses: Dict[str, int] = {}
        task_metrics = {
            key: 0 for key in (
                "queued", "started", "completed", "failed", "cancelled",
                "retries", "pending", "tool_calls", "llm_requests", "llm_tokens",
            )
        }
        for record in self.runs.values():
            status = self._record_status(record)
            statuses[status] = statuses.get(status, 0) + 1
            runtime = record.get("runtime")
            observability = getattr(runtime, "task_observability", None)
            if observability is None:
                continue
            metrics = observability.metrics(str(record.get("run_id") or ""))
            for key in task_metrics:
                task_metrics[key] += int(metrics.get(key, 0) or 0)
        active = sum(statuses.get(status, 0) for status in ("running", "waiting_human", "waiting_client"))
        return {
            "runs_total": len(self.runs),
            "runs_by_status": statuses,
            "active_runs": active,
            "online_clients": (
                shared.count_online()
                if (shared := getattr(self, "shared_client_registry", None)) is not None
                else sum(item.get("status") == "online" for item in getattr(self, "client_registry", {}).values())
            ),
            "task_metrics": task_metrics,
        }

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
            await self._acleanup_runtime_mcp(record)
        active_run_lease_tasks = getattr(self, "active_run_lease_tasks", {})
        for task in list(active_run_lease_tasks.values()):
            if not task.done():
                task.cancel()
        for task in list(active_run_lease_tasks.values()):
            try:
                await task
            except asyncio.CancelledError:
                pass
        active_run_lease_tasks.clear()
        self.tasks.clear()
        memory_worker = getattr(self, "_memory_worker_task", None)
        if memory_worker is not None and not memory_worker.done():
            worker = memory_worker
            current_loop = asyncio.get_running_loop()
            worker_loop = worker.get_loop()

            async def stop_worker():
                worker.cancel()
                try:
                    await worker
                except asyncio.CancelledError:
                    pass

            if worker_loop is current_loop:
                await stop_worker()
            elif worker_loop.is_running():
                future = asyncio.run_coroutine_threadsafe(stop_worker(), worker_loop)
                try:
                    await asyncio.wait_for(asyncio.wrap_future(future), timeout=5)
                except (asyncio.CancelledError, Exception) as error:
                    logger.warning(
                        "Memory extraction worker shutdown did not complete",
                        extra={"error_type": type(error).__name__},
                    )
            elif not worker_loop.is_closed():
                worker_loop.call_soon_threadsafe(worker.cancel)
        self._memory_worker_task = None
        worker_heartbeat = getattr(self, "runtime_worker_heartbeat_task", None)
        self.runtime_worker_heartbeat_task = None
        if worker_heartbeat is not None and worker_heartbeat is not asyncio.current_task() and not worker_heartbeat.done():
            worker_heartbeat.cancel()
            try:
                await worker_heartbeat
            except asyncio.CancelledError:
                pass
        worker_lease = getattr(self, "runtime_worker_lease", None)
        self.runtime_worker_lease = None
        worker_registry = getattr(self, "runtime_worker_registry", None)
        if worker_lease is not None and worker_registry is not None:
            try:
                await asyncio.to_thread(worker_registry.unregister, worker_lease)
            except Exception as error:
                logger.error(
                    "Failed to unregister Runtime worker",
                    extra={"worker_id": self.runtime_worker_id, "error_type": type(error).__name__},
                )
        self._save_store()
        storage = getattr(self, "_shared_context_storage", None)
        close = getattr(storage, "close", None)
        if callable(close):
            try:
                await asyncio.to_thread(close)
            except Exception as error:
                logger.error("Failed to close shared Run ContextStorage", extra={"error_type": type(error).__name__})
        self._shared_context_storage = None


manager = AgentRunManager()


def get_manager() -> AgentRunManager:
    return manager


def _manager_for_request(request: Request) -> AgentRunManager:
    app = getattr(request, "app", None)
    app_state = getattr(app, "state", None)
    app_manager = getattr(app_state, "agent_run_manager", None)
    return app_manager if app_manager is not None else get_manager()


def _client_identity(request: Request) -> Dict[str, Any]:
    identity = getattr(getattr(request, "state", None), "client_identity", None)
    return identity if isinstance(identity, dict) else {}


def _client_id(request: Request) -> str:
    return str(_client_identity(request).get("client_id") or "")


_HOP_BY_HOP_HEADERS = {
    "connection",
    "content-length",
    "host",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
}


_RESPONSE_STRIP_HEADERS = _HOP_BY_HOP_HEADERS | {"content-encoding"}


def _validate_internal_forward_token(request: Request, manager: AgentRunManager) -> None:
    token = request.headers.get("x-agent-host-forward-token")
    if token is None:
        return
    expected = str(getattr(manager, "runtime_worker_internal_token", "") or "")
    if len(expected) < 32 or not hmac.compare_digest(token, expected):
        raise HTTPException(status_code=403, detail="Invalid internal forwarding token")


async def _forward_request_to_runtime_worker(request: Request, worker: Dict[str, Any]):
    manager = _manager_for_request(request)
    _validate_internal_forward_token(request, manager)
    if request.headers.get("x-agent-host-forward-token") is not None:
        raise HTTPException(status_code=503, detail="Forwarded request reached a non-owner worker")
    internal_token = str(getattr(manager, "runtime_worker_internal_token", "") or "")
    if len(internal_token) < 32:
        raise HTTPException(status_code=503, detail="Internal worker forwarding is not configured")
    base_url = str(worker.get("base_url") or "").strip().rstrip("/")
    if not base_url:
        raise HTTPException(status_code=503, detail="Runtime owner worker URL is unavailable")
    headers = {
        key: value
        for key, value in request.headers.items()
        if key.lower() not in _HOP_BY_HOP_HEADERS
        and not key.lower().startswith("x-forwarded-")
        and key.lower() not in {
            "forwarded",
            "host",
            "proxy-connection",
            "x-agent-host-forward-token",
            "x-agent-host-forwarded",
            "x-agent-host-forwarded-by",
            "x-forwarded-for",
            "x-forwarded-host",
            "x-forwarded-proto",
            "x-real-ip",
        }
    }
    headers["X-Agent-Host-Forward-Token"] = internal_token
    headers["X-Agent-Host-Forwarded-By"] = manager.runtime_worker_id
    try:
        timeout_seconds = float(os.getenv("AGENT_HOST_FORWARD_TIMEOUT_SECONDS", "120"))
    except (TypeError, ValueError):
        timeout_seconds = 120
    if not math.isfinite(timeout_seconds):
        timeout_seconds = 120
    timeout_seconds = min(max(timeout_seconds, 1), 600)
    try:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(timeout_seconds, connect=3),
            follow_redirects=False,
            trust_env=False,
        ) as client:
            response = await client.request(
                request.method,
                f"{base_url}{request.url.path}",
                params=request.query_params,
                headers=headers,
                content=await request.body(),
            )
    except httpx.RequestError as error:
        raise HTTPException(status_code=503, detail="Runtime owner worker is unavailable") from error
    response_headers = {
        key: value
        for key, value in response.headers.items()
        if key.lower() not in _RESPONSE_STRIP_HEADERS
    }
    return Response(content=response.content, status_code=response.status_code, headers=response_headers)


async def _forward_run_if_remote_owner(run_id: str, request: Request):
    manager = _manager_for_request(request)
    _validate_internal_forward_token(request, manager)
    worker = await asyncio.to_thread(
        manager.get_runtime_owner_worker,
        run_id,
        client_id=_client_id(request),
        client_identity=_client_identity(request),
        allow_offline=True,
    )
    if worker is None:
        await manager.takeover_offline_runtime(
            run_id,
            client_id=_client_id(request),
            client_identity=_client_identity(request),
        )
        return None
    return await _forward_request_to_runtime_worker(request, worker)


async def _forward_session_if_remote_owner(session_id: str, request: Request):
    manager = _manager_for_request(request)
    _validate_internal_forward_token(request, manager)
    worker = await asyncio.to_thread(
        manager.get_session_runtime_owner_worker,
        session_id,
        client_id=_client_id(request),
        client_identity=_client_identity(request),
        allow_offline=True,
    )
    if worker is None:
        await asyncio.to_thread(manager._refresh_shared_session_latest)
        run_id = manager.session_latest.get(session_id)
        if run_id:
            await manager.takeover_offline_runtime(
                str(run_id),
                client_id=_client_id(request),
                client_identity=_client_identity(request),
            )
        return None
    return await _forward_request_to_runtime_worker(request, worker)


@router.get("/metrics")
async def get_agent_metrics(request: Request):
    identity = getattr(getattr(request, "state", None), "client_identity", None)
    if not isinstance(identity, dict) or identity.get("role") != "admin":
        raise HTTPException(status_code=403, detail="Agent metrics require admin role")
    return manager.metrics_snapshot()


@router.post("/runs")
async def create_run(
    req: RunRequest,
    request: Request,
    idempotency_key: Optional[str] = Header(default=None, alias="Idempotency-Key"),
):
    identity = _client_identity(request)
    manager = _manager_for_request(request)
    if identity:
        return await create_run_with_conversation(req, identity, idempotency_key, manager)
    return await manager.start_run(req, client_identity=identity)


@router.get("/runs/{run_id}/context")
async def get_run_context(run_id: str, request: Request):
    forwarded = await _forward_run_if_remote_owner(run_id, request)
    if forwarded is not None:
        return forwarded
    identity = _client_identity(request)
    return _manager_for_request(request).get_context_metadata(
        run_id, client_id=_client_id(request), client_identity=identity
    )


@router.get("/runs/{run_id}/events")
async def get_run_events(
    run_id: str,
    request: Request,
    after_event_id: Optional[str] = None,
    limit: int = Query(100, ge=1, le=500),
):
    forwarded = await _forward_run_if_remote_owner(run_id, request)
    if forwarded is not None:
        return forwarded
    identity = _client_identity(request)
    return _manager_for_request(request).get_run_events(
        run_id,
        client_id=_client_id(request),
        client_identity=identity,
        after_event_id=after_event_id,
        limit=limit,
    )


@router.get("/runs/{run_id}")
async def get_run(run_id: str, request: Request):
    forwarded = await _forward_run_if_remote_owner(run_id, request)
    if forwarded is not None:
        return forwarded
    identity = _client_identity(request)
    return _manager_for_request(request).get_run(
        run_id, client_id=_client_id(request), client_identity=identity
    )


@router.post("/runs/{run_id}/decisions")
async def decide_run(run_id: str, req: DecisionRequest, request: Request):
    forwarded = await _forward_run_if_remote_owner(run_id, request)
    if forwarded is not None:
        return forwarded
    identity = _client_identity(request)
    return await _manager_for_request(request).decide(
        run_id, req, client_id=_client_id(request), client_identity=identity
    )


@router.post("/runs/{run_id}/client-results")
async def submit_client_result(run_id: str, req: ClientExecutionResultRequest, request: Request):
    forwarded = await _forward_run_if_remote_owner(run_id, request)
    if forwarded is not None:
        return forwarded
    identity = _client_identity(request)
    return await _manager_for_request(request).submit_client_result(
        run_id, req, client_id=_client_id(request), client_identity=identity
    )


@router.get("/sessions/{session_id}/status")
async def session_status(session_id: str, request: Request):
    forwarded = await _forward_session_if_remote_owner(session_id, request)
    if forwarded is not None:
        return forwarded
    identity = _client_identity(request)
    return _manager_for_request(request).get_session_status(
        session_id, client_id=_client_id(request), client_identity=identity
    )


@router.post("/runs/{run_id}/cancel")
async def cancel_run(run_id: str, request: Request):
    forwarded = await _forward_run_if_remote_owner(run_id, request)
    if forwarded is not None:
        return forwarded
    identity = _client_identity(request)
    return await _manager_for_request(request).cancel_run(
        run_id, client_id=_client_id(request), client_identity=identity
    )


@router.post("/clients/register")
async def register_client(req: ClientRegistrationRequest, request: Request):
    identity = _client_identity(request)
    return _manager_for_request(request).register_client(_client_id(request), identity, req)


@router.post("/clients/heartbeat")
async def heartbeat_client(request: Request):
    return _manager_for_request(request).heartbeat_client(_client_id(request))


@router.post("/clients/disconnect")
async def disconnect_client(request: Request):
    return _manager_for_request(request).disconnect_client(_client_id(request))


@router.get("/clients/me")
async def get_client_me(request: Request):
    identity = _client_identity(request)
    return _manager_for_request(request).get_client_registration(_client_id(request), identity)


class MemoryCorrectionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    content: str = Field(min_length=1, max_length=1000)
    source_message_id: str = Field(min_length=1, max_length=128)
    run_id: str = Field(min_length=1, max_length=128)


@router.delete("/memories/{memory_id}")
async def forget_memory(memory_id: str, request: Request):
    owner_id = _client_id(request)
    if not owner_id:
        raise HTTPException(status_code=401, detail="Authenticated owner is required")
    service = _manager_for_request(request)._memory_extraction_service()
    invalidated = service.forget(memory_id, owner_id)
    return {"invalidated": invalidated}


@router.put("/memories/{memory_id}")
async def correct_memory(memory_id: str, payload: MemoryCorrectionRequest, request: Request):
    owner_id = _client_id(request)
    if not owner_id:
        raise HTTPException(status_code=401, detail="Authenticated owner is required")
    corrected = _manager_for_request(request)._memory_extraction_service().correct(
        memory_id, owner_id, payload.content, payload.source_message_id, payload.run_id
    )
    if corrected is None:
        raise HTTPException(status_code=404, detail="Memory not found")
    return {
        "memory_id": corrected["memory_id"],
        "topic_version": corrected["topic_version"],
        "status": corrected["status"],
        "supersedes_id": corrected.get("supersedes_id"),
    }


@router.get("/memories")
async def list_memories(request: Request, limit: int = Query(default=50, ge=1, le=100)):
    owner_id = _client_id(request)
    if not owner_id:
        raise HTTPException(status_code=401, detail="Authenticated owner is required")
    memories = _manager_for_request(request)._memory_extraction_service().list_active(owner_id, limit)
    return {"items": memories}
