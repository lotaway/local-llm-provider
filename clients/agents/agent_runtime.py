import logging
import asyncio
import inspect
import math
import os
import time
import traceback
import uuid
from collections.abc import Mapping
from typing import Dict, Any, Mapping, Optional

from infrastructure.external_auth.audit import emit
from application.conversation.session_context import SessionContextService
from .agent_base import BaseAgent, AgentResult, AgentStatus
from .context_storage import ContextStorage
from domain.sensitive_data import (
    is_sensitive_key,
    redact_persisted_data,
    redact_persisted_text,
)
from .runtime_state import RuntimeState, RuntimeStatus
from clients.agents.operation_fingerprint import arguments_fingerprint
from domain.runtime.recovery_schema import CURRENT_RUN_SNAPSHOT_SCHEMA_VERSION, CURRENT_SINGLE_AGENT_CHECKPOINT_SCHEMA_VERSION, CURRENT_TOOL_IDENTITY_SCHEMA_VERSION, RecoverySchemaError, migrate_run_snapshot, validate_tool_identity_schema_version

CLIENT_FORBIDDEN_CONTEXT_KEYS = frozenset({
    "operation_approvals",
    "_active_operation_approval",
    "_approved_tool_execution",
    "pending_human_tool",
    "pending_client_execution",
    "permission_grants",
    "tool_permissions",
    "authorization_context",
    "approval_token",
})

RUNTIME_ENVIRONMENT_CONTEXT_KEYS = (
    "mcp_registry",
    "available_mcp_tools",
    "available_figma_tools",
    "available_skills",
    "capabilities",
    "planning_hints",
    "planning_policy",
    "llm_budget_policy",
    "default_model_id",
    "runtime_environment_version",
)


class AgentRuntime:
    RESOURCE_CLEANUP_TIMEOUT_SECONDS = 10

    def __init__(
        self,
        llm_model,
        max_iterations: int,
        context_storage: ContextStorage = None,
        session_id: str = None,
        feedback_judge=None,
        evolution_dispatcher=None,
        session_context_service: Optional[SessionContextService] = None,
    ):
        self.llm = llm_model
        self.agents: Dict[str, BaseAgent] = {}
        self.state = RuntimeState(max_iterations=max_iterations)
        self.logger = logging.getLogger("agent.runtime")
        self.context_storage = context_storage
        self.session_id = session_id
        self.feedback_judge = feedback_judge
        self.evolution_dispatcher = evolution_dispatcher
        self.session_context_service = session_context_service
        self.llm_budget = None
        self.tool_call_budget = None
        self.model_router = None
        from application.runtime.task_pending import TaskPendingRegistry
        self.task_pending_registry = TaskPendingRegistry()
        from application.runtime.task_observability import TaskObservability
        self.task_observability = TaskObservability()
        self.skill_registry = None
        self.orchestrator = None
        self.orchestration_dispatcher = None
        self.orchestration_result_aggregator = None
        self._orchestration_binder = None
        self._orchestration_resume = None
        self._initialized = False
        self._run_prepared = False
        self._closed = False
        self.trace_collector = None
        self.human_callback = None
        self._persist_callback = None
        self._active_run_task = None
        self.runtime_owner_epoch = 1
        self.runtime_owner_worker_id = ""
        self.single_agent_fencing_enabled = False
        self._single_agent_checkpoint_restored = False
        self._stream_event_sink_bound = False
        self._stream_event_sink = None


    def set_llm_budget(self, budget, model_router):
        self.llm_budget = budget
        self.model_router = model_router
        for agent in self.agents.values():
            agent.llm_budget = budget
            agent.model_router = model_router

    def set_trace_collector(self, collector):
        self.trace_collector = collector

    def set_human_callback(self, callback):
        self.human_callback = callback

    def register_agent(self, name: str, agent: BaseAgent):
        if self._initialized or self._closed:
            raise RuntimeError("Agents cannot be registered after runtime initialization")
        self.agents[name] = agent

    def initialize(self, initial_context: Dict[str, Any] = None) -> None:
        if self._closed or self._initialized or not self.agents:
            raise RuntimeError("Runtime cannot be initialized in its current state")
        environment_context = dict(self.state.context)
        self.state = RuntimeState(max_iterations=self.state.max_iterations)
        self.state.context.update(environment_context)
        self.state.context.update(self._validated_context(initial_context))
        self._initialized = True
        self._run_prepared = False

    def _has_pending_orchestration(self) -> bool:
        orchestrator = self.orchestrator
        if orchestrator is None:
            return False
        phase = getattr(getattr(orchestrator, "phase", None), "value", "")
        if phase in {"complete", "fail", "cancel"} or self.state.status == RuntimeStatus.COMPLETED:
            return False
        run_id = str(self.state.context.get("run_id") or "")
        active_deadline = run_id in getattr(orchestrator, "_run_deadlines", {})
        active_operation = run_id in getattr(orchestrator, "_run_operations", {})
        return active_deadline or active_operation or isinstance(self._orchestration_resume, dict) or getattr(orchestrator, "_dag", None) is not None

    async def _cancel_active_orchestration(self, reason: str) -> None:
        if not self._has_pending_orchestration():
            return
        orchestrator = self.orchestrator
        resume = self._orchestration_resume if isinstance(self._orchestration_resume, dict) else {}
        input_data = resume.get("input_data")
        dag = resume.get("dag") or getattr(orchestrator, "_dag", None)
        if input_data is None:
            current_input = self.state.context.get("current_input")
            if current_input is None:
                raise RuntimeError("cannot cancel orchestration without its Run input")
            input_data = self._build_orchestration_input(current_input)
        result = await orchestrator.cancel_execution(input_data, dag, message=reason)
        await self.task_observability.flush()
        cleanup_errors = result.metadata.get("cleanup_errors", ()) if result is not None else ()
        if cleanup_errors:
            self.state.context.setdefault("runtime_cleanup_errors", []).extend(cleanup_errors)
        self.state.status = RuntimeStatus.CANCELLED
        self.state.error_message = "orchestration_cancelled"
        self.state.context["orchestration_status"] = "cancelled"
        self.state.context.pop("pending_human_tool", None)
        self.state.context.pop("pending_client_execution", None)
        self.state.context["pending_tasks"] = []
        self.state.context["orchestration_pending_tasks"] = []
        self.state.context["orchestration_waiting_task_ids"] = []
        self.state.context["task_pending_records"] = []
        self._orchestration_resume = None
        self._record_orchestration_decision("multi_agent_cancelled", reason)

    async def cancel(self, reason: str = "user_cancelled") -> RuntimeState:
        if self.state.status == RuntimeStatus.COMPLETED:
            return self.state
        if self.state.status in {RuntimeStatus.FAILED, RuntimeStatus.CANCELLED}:
            terminal_status = self.state.status
            terminal_error = self.state.error_message
            try:
                if self._has_pending_orchestration():
                    await self._cancel_active_orchestration(reason)
                else:
                    await self._drain_active_run_task()
            except asyncio.CancelledError:
                raise
            except Exception as error:
                self.state.context.setdefault("runtime_cleanup_errors", []).append({
                    "phase": "terminal_cancellation",
                    "error_type": type(error).__name__,
                })
            finally:
                self.state.context.pop("pending_human_tool", None)
                self.state.context.pop("pending_client_execution", None)
                self.state.context["pending_tasks"] = []
                self.state.context["orchestration_pending_tasks"] = []
                self.state.context["orchestration_waiting_task_ids"] = []
                self.state.context["task_pending_records"] = []
                self.state.status = terminal_status
                self.state.error_message = terminal_error
                self._save_current_state()
            return self.state
        if self._has_pending_orchestration():
            await self._cancel_active_orchestration(reason)
        else:
            await self._drain_active_run_task()
            self.state.context.pop("pending_human_tool", None)
            self.state.context.pop("pending_client_execution", None)
            self.state.context["pending_tasks"] = []
            self.state.context["orchestration_pending_tasks"] = []
            self.state.context["orchestration_waiting_task_ids"] = []
            self.state.context["task_pending_records"] = []
            self.state.status = RuntimeStatus.CANCELLED
            self.state.error_message = "cancelled"
        self._save_current_state()
        return self.state

    def close(self) -> None:
        if self._closed:
            return
        if self._has_pending_orchestration() or (
            self._active_run_task is not None and not self._active_run_task.done()
        ):
            raise RuntimeError("use await aclose() to cancel and drain an active Run")
        registry = self.state.context.get("mcp_registry")
        try:
            if registry is not None:
                close = getattr(registry, "close", None) or getattr(registry, "clear", None)
                if callable(close):
                    close()
                else:
                    from utils.mcp_loader import stop_all
                    stop_all(registry)
        except Exception:
            self.logger.error("Failed to close MCP runtime resources")
        try:
            if self.skill_registry is not None:
                self.skill_registry.close()
        except Exception:
            self.logger.error("Failed to close Skill runtime resources")
        finally:
            self._closed = True

    async def _drain_active_run_task(self) -> None:
        task = self._active_run_task
        current = asyncio.current_task()
        if task is None or task is current or task.done():
            return
        task.cancel()
        try:
            async with asyncio.timeout(10):
                await task
        except asyncio.CancelledError:
            current = asyncio.current_task()
            if current is not None and current.cancelling():
                raise
        except Exception as error:
            self.state.context.setdefault("runtime_cleanup_errors", []).append({
                "resource": "active_run_task",
                "error": f"{type(error).__name__}: {error}",
            })
            if isinstance(error, TimeoutError):
                raise RuntimeError("active Run task did not stop before the cleanup timeout") from error

    async def aclose(self):
        if self._closed:
            return
        await self._cancel_active_orchestration("runtime_cleanup")
        await self._drain_active_run_task()
        await self.task_observability.flush()
        registry = self.state.context.get("mcp_registry")
        try:
            if registry is not None:
                aclose = getattr(registry, "aclose", None)
                if callable(aclose):
                    async with asyncio.timeout(self.RESOURCE_CLEANUP_TIMEOUT_SECONDS):
                        await aclose()
                else:
                    close = getattr(registry, "close", None) or getattr(registry, "clear", None)
                    if callable(close):
                        async with asyncio.timeout(self.RESOURCE_CLEANUP_TIMEOUT_SECONDS):
                            await asyncio.to_thread(close)
                    else:
                        from utils.mcp_loader import stop_all
                        async with asyncio.timeout(self.RESOURCE_CLEANUP_TIMEOUT_SECONDS):
                            await asyncio.to_thread(stop_all, registry)
        except Exception as error:
            self.state.context.setdefault("runtime_cleanup_errors", []).append({
                "resource": "mcp_registry",
                "error": f"{type(error).__name__}: {error}",
            })
            self.logger.error("Failed to close MCP runtime resources")
        try:
            if self.skill_registry is not None:
                async with asyncio.timeout(self.RESOURCE_CLEANUP_TIMEOUT_SECONDS):
                    await self.skill_registry.aclose()
        except Exception as error:
            self.state.context.setdefault("runtime_cleanup_errors", []).append({
                "resource": "skill_registry",
                "error": f"{type(error).__name__}: {error}",
            })
            self.logger.error("Failed to close Skill runtime resources")
        finally:
            self._closed = True

    @staticmethod
    def _validated_initial_context(context: Dict[str, Any] = None) -> Dict[str, Any]:
        value = AgentRuntime._validated_context(context)
        for key in CLIENT_FORBIDDEN_CONTEXT_KEYS:
            value.pop(key, None)
        return value

    @staticmethod
    def _validated_context(context: Dict[str, Any] = None) -> Dict[str, Any]:
        if context is None:
            return {}
        if not isinstance(context, dict):
            raise TypeError("Runtime context must be a dictionary")
        return dict(context)

    def get_state(self) -> RuntimeState:
        return self.state

    def reset(self):
        if self._has_pending_orchestration() or (
            self._active_run_task is not None and not self._active_run_task.done()
        ):
            raise RuntimeError("active Run must be cancelled asynchronously before reset")
        self._clear_orchestration_stream_sink()
        context = self._preserved_context()
        self.state = RuntimeState(max_iterations=self.state.max_iterations)
        self.state.context.update(context)
        self._orchestration_resume = None
        self._initialized = False
        self._run_prepared = False

    def initialize_run(
        self, run_id: str, current_input: Any, start_agent: str = "qa",
        initial_context: Dict[str, Any] = None,
    ) -> None:
        if self._closed:
            raise RuntimeError("Runtime is closed")
        if not self._initialized:
            self.initialize()
        self._clear_orchestration_stream_sink()
        run_id = str(run_id or uuid.uuid4())
        context = self._validated_initial_context(initial_context)
        if self.llm_budget:
            self.llm_budget.reset()
        if self.tool_call_budget:
            self.tool_call_budget.reset()
        context["run_id"] = run_id
        assembled = self._assemble_session_context(current_input, context)
        environment = {
            key: self.state.context[key]
            for key in RUNTIME_ENVIRONMENT_CONTEXT_KEYS
            if key in self.state.context
        }
        self.state.context.update(context)
        self.state.context.update(environment)
        self.state.context.update(self._validated_session_context(assembled))
        self.set_quota_scope(
            context.get("owner_id") or context.get("client_id"),
            context.get("session_id") or self.session_id,
        )
        self.state.context.update(
            current_input=current_input,
            initial_input=current_input,
            original_query=current_input,
        )
        self.state.current_agent = start_agent
        self._refresh_orchestration_binding()
        self._run_prepared = True

    def set_quota_scope(self, owner_id=None, session_id=None) -> None:
        from application.runtime.quota_ledger import build_quota_scopes

        scopes = build_quota_scopes(
            str(owner_id) if owner_id else None,
            str(session_id) if session_id else None,
        )
        if self.llm_budget is not None:
            self.llm_budget.set_quota_scopes(scopes)
        if self.tool_call_budget is not None:
            self.tool_call_budget.set_quota_scopes(scopes)

    async def execute(
        self,
        initial_input: Any,
        start_agent: str = "qa",
        stream_callback=None,
        initial_context: Dict[str, Any] = None,
    ) -> RuntimeState:
        if self._closed:
            raise RuntimeError("Runtime is closed")
        if not self._run_prepared:
            context = self._validated_context(initial_context)
            self.initialize_run(str(context.get("run_id") or ""), initial_input, start_agent, context)
        elif self.state.context.get("initial_input") != initial_input:
            raise RuntimeError("Runtime was initialized for a different input")

        if self.trace_collector:
            self.trace_collector.start_workflow(self.session_id or "default", str(initial_input))

        current_input = initial_input
        if (
            self._run_prepared
            and isinstance(self.state.context.get("single_agent_checkpoint"), dict)
            and "single_agent_current_input" in self.state.context
        ):
            current_input = self.state.context["single_agent_current_input"]
        result = await self._run_loop(current_input, stream_callback)
        self._save_current_state()
        return result

    def _assemble_session_context(self, current_input: Any, initial_context: Dict[str, Any] = None) -> Dict[str, Any]:
        if self.session_context_service is None:
            return {}
        context = initial_context or {}
        policy = dict(context.get("runtime_policy") or {})
        snapshot_ref = context.get("context_snapshot")
        if isinstance(snapshot_ref, dict):
            policy["context_snapshot"] = snapshot_ref
        assembled = self.session_context_service.assemble(
            self.session_id, str(context.get("run_id") or ""),
            str(context.get("owner_id") or ""), current_input, policy,
        )
        return self._validated_context(assembled)

    @staticmethod
    def _validated_session_context(context: Dict[str, Any]) -> Dict[str, Any]:
        value = AgentRuntime._validated_context(context)
        AgentRuntime._validate_history(value.get("conversation_history", []))
        AgentRuntime._validate_optional_text(value.get("session_summary"), "session_summary")
        AgentRuntime._validate_memory_references(value.get("relevant_memories", []))
        AgentRuntime._validate_snapshot_metadata(value.get("context_snapshot"))
        return value

    @staticmethod
    def _validate_history(history: Any) -> None:
        if not isinstance(history, (list, tuple)):
            raise TypeError("conversation_history must be a list or tuple")
        for item in history:
            if not isinstance(item, dict) or item.get("role") not in {"user", "assistant"}:
                raise ValueError("conversation_history contains an invalid message")
            if not isinstance(item.get("content"), str):
                raise ValueError("conversation_history message content must be text")

    @staticmethod
    def _validate_optional_text(value: Any, name: str) -> None:
        if value is not None and not isinstance(value, str):
            raise TypeError(f"{name} must be text or None")

    @staticmethod
    def _validate_memory_references(memories: Any) -> None:
        if not isinstance(memories, (list, tuple)):
            raise TypeError("relevant_memories must be a list or tuple")
        if any(not isinstance(item, dict) or not item.get("memory_id") for item in memories):
            raise ValueError("relevant_memories contains an invalid reference")

    @staticmethod
    def _validate_snapshot_metadata(metadata: Any) -> None:
        if metadata is not None and not isinstance(metadata, dict):
            raise TypeError("context_snapshot must be a dictionary")

    def _restore_single_agent_checkpoint_state(self) -> None:
        checkpoint = self.state.context.get("single_agent_checkpoint")
        if not isinstance(checkpoint, dict):
            return
        if checkpoint.get("schema_version") != CURRENT_SINGLE_AGENT_CHECKPOINT_SCHEMA_VERSION:
            self._mark_recovery_failed("single_agent_checkpoint_schema_unsupported")
            raise RuntimeError("single_agent_checkpoint_schema_unsupported")
        owner_epoch = checkpoint.get("run_owner_epoch")
        if (
            isinstance(owner_epoch, bool)
            or not isinstance(owner_epoch, int)
            or owner_epoch < 1
            or owner_epoch != self.runtime_owner_epoch
            or checkpoint.get("runtime_owner_worker_id", "") != str(self.runtime_owner_worker_id or "")
        ):
            self._mark_recovery_failed("single_agent_checkpoint_owner_epoch_invalid")
            raise RuntimeError("single_agent_checkpoint_owner_epoch_invalid")
        deadline_at_unix = checkpoint.get("deadline_at_unix")
        if deadline_at_unix != self.state.context.get("run_deadline_at_unix"):
            self._mark_recovery_failed("single_agent_run_deadline_snapshot_mismatch")
            raise RuntimeError("single_agent_run_deadline_snapshot_mismatch")
        if deadline_at_unix is not None:
            if (
                isinstance(deadline_at_unix, bool)
                or not isinstance(deadline_at_unix, (int, float))
                or not math.isfinite(deadline_at_unix)
            ):
                self._mark_recovery_failed("single_agent_run_deadline_invalid")
                raise RuntimeError("single_agent_run_deadline_invalid")
            if time.time() >= float(deadline_at_unix):
                self._mark_recovery_failed("single_agent_run_deadline_exceeded")
                raise RuntimeError("single_agent_run_deadline_exceeded")
        try:
            self._restore_orchestration_budget_snapshot(checkpoint.get("budgets"))
        except ValueError as error:
            self._mark_recovery_failed("single_agent_budget_snapshot_incompatible")
            raise RuntimeError("single_agent_budget_snapshot_incompatible") from error
        self._single_agent_checkpoint_restored = True

    def _single_agent_resume_checkpoint(self, current_input: Any = None) -> Optional[Dict[str, Any]]:
        checkpoint = self.state.context.get("single_agent_checkpoint")
        if not isinstance(checkpoint, dict):
            return None
        if checkpoint.get("schema_version") != CURRENT_SINGLE_AGENT_CHECKPOINT_SCHEMA_VERSION:
            return None
        if checkpoint.get("phase") not in {
            "agent_execution_started",
            "tool_execution_started",
            "tool_execution_completed",
            "agent_result_completed",
            "pending",
        }:
            return None
        completed_result = (
            checkpoint.get("phase") == "agent_result_completed"
            and checkpoint.get("history_index") is not None
        )
        if checkpoint.get("agent_name") != self.state.current_agent and not completed_result:
            return None
        task_id = checkpoint.get("task_id")
        task_epoch = checkpoint.get("task_epoch")
        owner_epoch = checkpoint.get("run_owner_epoch")
        if not isinstance(task_id, str) or not task_id:
            raise RuntimeError("single_agent_checkpoint_task_identity_missing")
        if isinstance(task_epoch, bool) or not isinstance(task_epoch, int) or task_epoch < 1:
            raise RuntimeError("single_agent_checkpoint_task_epoch_invalid")
        if isinstance(owner_epoch, bool) or not isinstance(owner_epoch, int) or owner_epoch < 1:
            raise RuntimeError("single_agent_checkpoint_owner_epoch_invalid")
        if owner_epoch != self.runtime_owner_epoch:
            raise RuntimeError("single_agent_checkpoint_owner_epoch_mismatch")
        deadline_at_unix = checkpoint.get("deadline_at_unix")
        if deadline_at_unix != self.state.context.get("run_deadline_at_unix"):
            self._mark_recovery_failed("single_agent_run_deadline_snapshot_mismatch")
            raise RuntimeError("single_agent_run_deadline_snapshot_mismatch")
        if deadline_at_unix is not None:
            if (
                isinstance(deadline_at_unix, bool)
                or not isinstance(deadline_at_unix, (int, float))
                or not math.isfinite(deadline_at_unix)
            ):
                self._mark_recovery_failed("single_agent_run_deadline_invalid")
                raise RuntimeError("single_agent_run_deadline_invalid")
            if time.time() >= float(deadline_at_unix):
                self._mark_recovery_failed("single_agent_run_deadline_exceeded")
                raise RuntimeError("single_agent_run_deadline_exceeded")
        if task_epoch != self.state.iteration_count:
            return None
        if current_input is not None and checkpoint.get("phase") in {"agent_execution_started", "agent_result_completed"} and not completed_result:
            expected_fingerprint = arguments_fingerprint({"input": current_input})
            if checkpoint.get("input_fingerprint") != expected_fingerprint:
                if checkpoint.get("effect") in {"idempotent_write", "non_idempotent_write"}:
                    raise RuntimeError("single_agent_checkpoint_input_identity_mismatch")
                return None
        return checkpoint

    async def _prepare_single_agent_pending_resume(self, current_input: Any) -> None:
        checkpoint = self.state.context.get("single_agent_checkpoint")
        if not isinstance(checkpoint, dict) or checkpoint.get("schema_version") != CURRENT_SINGLE_AGENT_CHECKPOINT_SCHEMA_VERSION:
            return
        task_id = checkpoint.get("task_id")
        task_epoch = checkpoint.get("task_epoch")
        if not isinstance(task_id, str) or not task_id:
            raise RuntimeError("single_agent_pending_task_identity_missing")
        if isinstance(task_epoch, bool) or not isinstance(task_epoch, int) or task_epoch < 1:
            raise RuntimeError("single_agent_pending_task_epoch_invalid")
        self.state.context["single_agent_current_input"] = current_input
        await self._persist_single_agent_checkpoint(
            str(checkpoint.get("agent_name") or self.state.current_agent),
            task_id,
            task_epoch,
            str(checkpoint.get("input_fingerprint") or arguments_fingerprint({"input": current_input})),
            "pending",
        )

    async def _persist_single_agent_checkpoint(
        self,
        agent_name: str,
        task_id: str,
        task_epoch: int,
        input_fingerprint: str,
        phase: str,
        checkpoint: Optional[Dict[str, Any]] = None,
        history_index: Optional[int] = None,
        next_agent: Optional[str] = None,
        result_status: Optional[str] = None,
    ) -> None:
        deadline_at_unix = self.state.context.get("run_deadline_at_unix")
        if deadline_at_unix is not None and (
            isinstance(deadline_at_unix, bool)
            or not isinstance(deadline_at_unix, (int, float))
            or not math.isfinite(deadline_at_unix)
        ):
            raise RuntimeError("single_agent_run_deadline_invalid")
        record = {
            "schema_version": CURRENT_SINGLE_AGENT_CHECKPOINT_SCHEMA_VERSION,
            "phase": phase,
            "agent_name": agent_name,
            "task_id": task_id,
            "task_epoch": task_epoch,
            "run_owner_epoch": int(self.runtime_owner_epoch or 1),
            "runtime_owner_worker_id": str(self.runtime_owner_worker_id or ""),
            "input_fingerprint": input_fingerprint,
            "budgets": self._orchestration_budget_snapshot(),
            "deadline_at_unix": deadline_at_unix,
        }
        if checkpoint:
            record["checkpoint_phase"] = checkpoint.get("phase")
            record["effect"] = checkpoint.get("effect")
            record["side_effect_state"] = checkpoint.get("side_effect_state")
        if history_index is not None:
            record["history_index"] = history_index
        if next_agent is not None:
            record["next_agent"] = next_agent
        if result_status is not None:
            record["result_status"] = result_status
        self.state.context["single_agent_checkpoint"] = record
        callback = self._persist_callback
        if callable(callback):
            persisted = await asyncio.to_thread(callback)
            if persisted is False:
                raise RuntimeError("run_owner_fence_lost")
        self._save_current_state()

    def _restore_single_agent_result(self, checkpoint: Dict[str, Any], agent_name: str) -> Optional[AgentResult]:
        history_index = checkpoint.get("history_index")
        if isinstance(history_index, bool) or not isinstance(history_index, int):
            return None
        history = self.state.history
        if history_index < 0 or history_index >= len(history):
            raise RuntimeError("single_agent_result_checkpoint_history_missing")
        item = history[history_index]
        if not isinstance(item, dict) or item.get("agent") != agent_name:
            raise RuntimeError("single_agent_result_checkpoint_agent_mismatch")
        try:
            status = AgentStatus(str(item.get("status") or ""))
        except ValueError as error:
            raise RuntimeError("single_agent_result_checkpoint_status_invalid") from error
        if checkpoint.get("result_status") is not None and checkpoint.get("result_status") != status.value:
            raise RuntimeError("single_agent_result_checkpoint_status_mismatch")
        if item.get("iteration") != checkpoint.get("task_epoch"):
            raise RuntimeError("single_agent_result_checkpoint_iteration_mismatch")
        return AgentResult(
            status=status,
            data=item.get("data"),
            message=str(item.get("message") or ""),
            metadata=dict(item.get("metadata") or {}),
            next_agent=checkpoint.get("next_agent"),
        )

    async def _run_loop(self, current_input: Any, stream_callback=None) -> RuntimeState:
        current_task = asyncio.current_task()
        self._active_run_task = current_task
        try:
            orchestrated = await self._maybe_run_orchestration(current_input, stream_callback)
            if orchestrated is not None:
                return orchestrated
            if not self._single_agent_checkpoint_restored:
                self._restore_single_agent_checkpoint_state()
            while self.state.status == RuntimeStatus.RUNNING:
                deadline_at_unix = self.state.context.get("run_deadline_at_unix")
                if deadline_at_unix is not None:
                    if (
                        isinstance(deadline_at_unix, bool)
                        or not isinstance(deadline_at_unix, (int, float))
                        or not math.isfinite(deadline_at_unix)
                    ):
                        self._mark_recovery_failed("single_agent_run_deadline_invalid")
                        break
                    if time.time() >= float(deadline_at_unix):
                        self._mark_recovery_failed("single_agent_run_deadline_exceeded")
                        break
                resume_checkpoint = self._single_agent_resume_checkpoint(current_input)
                if self.state.iteration_count >= self.state.max_iterations and resume_checkpoint is None:
                    self._handle_iteration_limit()
                    break
                if (
                    resume_checkpoint is not None
                    and resume_checkpoint.get("phase") == "agent_result_completed"
                    and resume_checkpoint.get("history_index") is not None
                ):
                    result = self._restore_single_agent_result(
                        resume_checkpoint,
                        str(resume_checkpoint.get("agent_name") or ""),
                    )
                    if result is None:
                        raise RuntimeError("single_agent_result_checkpoint_invalid")
                    current_input = await self._process_result(result)
                    self.state.context["single_agent_current_input"] = current_input
                    phase = (
                        "pending"
                        if self.state.status in {RuntimeStatus.WAITING_HUMAN, RuntimeStatus.WAITING_CLIENT}
                        else "step_completed"
                    )
                    await self._persist_single_agent_checkpoint(
                        str(resume_checkpoint.get("agent_name") or ""),
                        str(resume_checkpoint["task_id"]),
                        int(resume_checkpoint["task_epoch"]),
                        arguments_fingerprint({"input": current_input}),
                        phase,
                    )
                    continue

                if resume_checkpoint is None:
                    self.state.iteration_count += 1
                    task_epoch = self.state.iteration_count
                    run_id = str(self.state.context.get("run_id") or "")
                    task_id = f"{run_id}:single-agent:{task_epoch}"
                else:
                    task_epoch = int(resume_checkpoint["task_epoch"])
                    task_id = str(resume_checkpoint["task_id"])

                agent = self.agents.get(self.state.current_agent)
                if not agent:
                    self._handle_missing_agent(self.state.current_agent)
                    break

                result = await self._step_agent(
                    agent,
                    current_input,
                    stream_callback,
                    task_id,
                    task_epoch,
                    resume_checkpoint,
                )
                current_input = await self._process_result(result)
                self.state.context["single_agent_current_input"] = current_input
                phase = (
                    "pending"
                    if self.state.status in {RuntimeStatus.WAITING_HUMAN, RuntimeStatus.WAITING_CLIENT}
                    else "step_completed"
                )
                await self._persist_single_agent_checkpoint(
                    agent.name,
                    task_id,
                    task_epoch,
                    arguments_fingerprint({"input": current_input}),
                    phase,
                )

            return self.state
        finally:
            if self._active_run_task is current_task:
                self._active_run_task = None

    async def _step_agent(
        self,
        agent,
        current_input,
        stream_callback,
        task_id: str,
        task_epoch: int,
        resume_checkpoint: Optional[Dict[str, Any]] = None,
    ) -> AgentResult:
        run_id = str(self.state.context.get("run_id") or "")
        owner_epoch = int(self.runtime_owner_epoch or 1)
        input_fingerprint = arguments_fingerprint({"input": current_input})
        context = self.state.context
        context.update({
            "single_agent_run": True,
            "single_agent_cross_worker_fencing": bool(self.single_agent_fencing_enabled),
            "task_id": task_id,
            "task_epoch": task_epoch,
            "run_owner_epoch": owner_epoch,
            "runtime_owner_worker_id": self.runtime_owner_worker_id,
            "agent_fencing": {
                "run_id": run_id,
                "task_id": task_id,
                "epoch": task_epoch,
                "worker_id": self.runtime_owner_worker_id,
                "run_owner_epoch": owner_epoch,
            },
            "single_agent_current_input": current_input,
        })
        context.pop("operation_id", None)

        private = self.state.private_contexts.setdefault(agent.name, {})
        if not isinstance(private, dict):
            private = dict(private)
            self.state.private_contexts[agent.name] = private
        stored_checkpoint = private.get("_agent_task_resume_checkpoint")
        if isinstance(stored_checkpoint, Mapping):
            stored_task_id = stored_checkpoint.get("task_id")
            stored_task_epoch = stored_checkpoint.get("task_epoch")
            stored_owner_epoch = stored_checkpoint.get("run_owner_epoch")
            if stored_owner_epoch is not None and (
                isinstance(stored_owner_epoch, bool)
                or not isinstance(stored_owner_epoch, int)
                or stored_owner_epoch > owner_epoch
            ):
                raise RuntimeError("single_agent_private_checkpoint_owner_epoch_invalid")
            if stored_task_id != task_id or stored_task_epoch != task_epoch:
                if (
                    resume_checkpoint is not None
                    and resume_checkpoint.get("task_id") == task_id
                    and (
                        stored_checkpoint.get("effect") in {"idempotent_write", "non_idempotent_write"}
                        or stored_checkpoint.get("side_effect_state") in {"committed", "uncertain"}
                    )
                ):
                    raise RuntimeError("single_agent_private_checkpoint_identity_mismatch")
                private.pop("_agent_task_resume_checkpoint", None)

        await self._persist_single_agent_checkpoint(
            agent.name,
            task_id,
            task_epoch,
            input_fingerprint,
            "agent_execution_started",
        )

        async def persist_agent_checkpoint(payload):
            normalized = dict(payload)
            normalized.setdefault("task_id", task_id)
            normalized.setdefault("task_epoch", task_epoch)
            normalized.setdefault("run_owner_epoch", owner_epoch)
            normalized.setdefault("agent_name", agent.name)
            private.pop("_agent_task_checkpoint", None)
            private["_agent_task_resume_checkpoint"] = normalized
            try:
                await self._persist_single_agent_checkpoint(
                    agent.name,
                    task_id,
                    task_epoch,
                    input_fingerprint,
                    str(normalized.get("phase") or "agent_execution_started"),
                    checkpoint=normalized,
                )
            finally:
                private["_agent_task_checkpoint"] = persist_agent_checkpoint
            return 1

        if resume_checkpoint and resume_checkpoint.get("phase") == "agent_result_completed" and resume_checkpoint.get("history_index") is not None:
            result = self._restore_single_agent_result(resume_checkpoint, agent.name)
            if result is None:
                raise RuntimeError("single_agent_result_checkpoint_invalid")
            restored_from_history = True
        else:
            private["_agent_task_checkpoint"] = persist_agent_checkpoint
            restored_from_history = False
            try:
                result = await agent.execute(
                    current_input,
                    context,
                    private,
                    stream_callback,
                )
            finally:
                private.pop("_agent_task_checkpoint", None)

        if result.private_data:
            self.state.private_contexts.setdefault(agent.name, {}).update(result.private_data)

        if result.status == AgentStatus.NEEDS_HUMAN:
            self.state.context["pending_human_tool"] = self._pending_payload(agent.name, result)
        if result.status == AgentStatus.NEEDS_CLIENT_EXECUTION:
            self.state.context["pending_client_execution"] = self._client_pending_payload(agent.name, result)
        if not restored_from_history:
            self.state.add_to_history(agent.name, result)
            self._notify_trace_collector(agent.name, current_input, result)
        history_index = len(self.state.history) - 1
        await self._persist_single_agent_checkpoint(
            agent.name,
            task_id,
            task_epoch,
            input_fingerprint,
            "agent_result_completed",
            history_index=history_index,
            next_agent=result.next_agent,
            result_status=result.status.value,
        )
        return result

    def _bind_orchestration_stream(self, stream_callback) -> None:
        if self._stream_event_sink_bound or stream_callback is None:
            return
        emitter = getattr(stream_callback, "emit_event", None)
        if not callable(emitter):
            emitter = getattr(stream_callback, "on_event", None)
        if not callable(emitter):
            return

        async def sink(event):
            payload = {
                "type": event.event_type,
                "event_id": event.event_id,
                "run_id": event.run_id,
                "session_id": event.session_id,
                "task_id": event.task_id,
                "agent_name": event.agent_name,
                "timestamp": event.timestamp,
                "status": event.status,
                "duration_ms": event.duration_ms,
                "queue_wait_ms": event.queue_wait_ms,
                "error_code": event.error_code,
                "retry_count": event.retry_count,
                "metadata": dict(event.metadata),
            }
            result = emitter(payload)
            if inspect.isawaitable(result):
                await result

        self.task_observability.add_event_sink(sink)
        self._stream_event_sink = sink
        self._stream_event_sink_bound = True

    def _clear_orchestration_stream_sink(self) -> None:
        if self._stream_event_sink is not None:
            self.task_observability.remove_event_sink(self._stream_event_sink)
        self._stream_event_sink = None
        self._stream_event_sink_bound = False

    def _refresh_orchestration_binding(self) -> None:
        binder = getattr(self, "_orchestration_binder", None)
        if callable(binder):
            binder()

    def _orchestration_enabled(self) -> bool:
        if self.orchestrator is None:
            return False
        request_policy = self.state.context.get("orchestration_request_policy")
        if isinstance(request_policy, dict) and request_policy.get("mode") == "single_agent":
            return False
        policy = self.state.context.get("orchestration_policy")
        if isinstance(policy, dict):
            return bool(policy.get("enabled"))
        return self.state.context.get("enable_multi_agent_orchestration") is True

    def _build_orchestration_input(self, current_input: Any = None):
        from application.conversation.context_snapshot import ContextSnapshot
        from application.orchestration.orchestrator import AgentDescriptor, OrchestrationInput, OrchestrationPolicy
        from datetime import datetime, timezone

        run_id = str(self.state.context.get("run_id") or "")
        session_id = str(self.state.context.get("session_id") or self.session_id or run_id)
        snapshot_meta = self.state.context.get("context_snapshot")
        if not isinstance(snapshot_meta, dict):
            snapshot_meta = {}
        generated_at = snapshot_meta.get("generated_at")
        if isinstance(generated_at, str):
            try:
                generated_at = datetime.fromisoformat(generated_at)
            except ValueError:
                generated_at = datetime.now(timezone.utc)
        if not isinstance(generated_at, datetime):
            generated_at = datetime.now(timezone.utc)
        if generated_at.tzinfo is None:
            generated_at = generated_at.replace(tzinfo=timezone.utc)
        snapshot = ContextSnapshot(
            session_id=session_id,
            run_id=run_id,
            conversation_version=int(snapshot_meta.get("conversation_version") or 0),
            generated_at=generated_at,
            policy_version=str(snapshot_meta.get("policy_version") or "runtime"),
            context_window_tokens=int(snapshot_meta.get("context_window_tokens") or 0),
            input_tokens=int(snapshot_meta.get("input_tokens") or 0),
            history_tokens=int(snapshot_meta.get("history_tokens") or 0),
            conversation_history=tuple(snapshot_meta.get("conversation_history") or self.state.context.get("conversation_history") or ()),
            source_message_ids=tuple(snapshot_meta.get("source_message_ids") or ()),
            session_summary=snapshot_meta.get("session_summary") if "session_summary" in snapshot_meta else self.state.context.get("session_summary"),
        )
        policy_data = self.state.context.get("orchestration_policy") or {}
        if not isinstance(policy_data, dict):
            policy_data = {}
        request_policy = self.state.context.get("orchestration_request_policy") or {}
        if not isinstance(request_policy, dict):
            request_policy = {}
        if request_policy.get("mode") == "single_agent":
            policy_data = {**policy_data, "enabled": False}
        for field_name in ("max_tasks", "max_parallel_tasks", "max_parallel_tasks_per_agent"):
            requested = request_policy.get(field_name)
            configured = policy_data.get(field_name)
            if isinstance(requested, int) and not isinstance(requested, bool):
                policy_data[field_name] = min(requested, configured) if isinstance(configured, int) else requested
        policy = OrchestrationPolicy(
            enabled=bool(policy_data.get("enabled", True)),
            allow_single_agent_fallback=bool(policy_data.get("allow_single_agent_fallback", True)),
            require_parallel_benefit=bool(policy_data.get("require_parallel_benefit", True)),
            min_tasks_for_orchestration=int(policy_data.get("min_tasks_for_orchestration", 2)),
            max_tasks=int(policy_data.get("max_tasks", 16)),
            max_parallel_tasks=min(
                int(policy_data.get("max_parallel_tasks", 4)),
                int(policy_data.get("max_tasks", 16)),
            ),
            max_parallel_tasks_per_agent=min(
                int(policy_data.get("max_parallel_tasks_per_agent", 2)),
                int(policy_data.get("max_parallel_tasks", 4)),
                int(policy_data.get("max_tasks", 16)),
            ),
            max_replans=int(policy_data.get("max_replans", 1)),
            max_validation_repairs=int(policy_data.get("max_validation_repairs", 1)),
            total_timeout_seconds=float(policy_data.get("total_timeout_seconds", 300.0)),
        )
        configured_agents = policy_data.get("allowed_agent_names")
        requested_agents = request_policy.get("allowed_agents")
        if isinstance(requested_agents, (list, tuple)) and requested_agents:
            requested_set = {name for name in requested_agents if isinstance(name, str) and name.strip()}
            configured_set = (
                {name for name in configured_agents if isinstance(name, str) and name.strip()}
                if isinstance(configured_agents, (list, tuple, set))
                else requested_set
            )
            policy_data["allowed_agent_names"] = tuple(configured_set.intersection(requested_set))
        configured_agents = policy_data.get("allowed_agent_names")

        allowed_agents = (
            {name for name in configured_agents if isinstance(name, str) and name.strip()}
            if isinstance(configured_agents, (list, tuple, set))
            else None
        )
        descriptors = []
        for name in ("task_llm", "task_rag", "task_mcp", "task_figma", "task_skill"):
            agent = self.agents.get(name)
            if agent is None:
                continue
            delegable = bool(getattr(agent, "delegable", True)) and bool(getattr(agent, "available", True))
            allowed_by_policy = allowed_agents is None or name in allowed_agents
            descriptors.append(AgentDescriptor(
                name=name,
                allowed=delegable and allowed_by_policy,
                capabilities=(name.replace("task_", ""),),
            ))
        metadata = dict(self.state.context)
        if current_input is not None:
            metadata["current_round_input"] = current_input
        cancel_signal = self.state.context.get("orchestration_cancel_signal") or self.state.context.get("cancel_signal")
        if cancel_signal is not None and not isinstance(cancel_signal, asyncio.Event) and not callable(cancel_signal):
            cancel_signal = None
        return OrchestrationInput(
            run_id=run_id,
            session_id=session_id,
            original_query=str(self.state.context.get("original_query") or self.state.context.get("initial_input") or ""),
            context_snapshot=snapshot,
            available_agents=tuple(descriptors),
            policy=policy,
            llm_budget=self.llm_budget,
            cancel_signal=cancel_signal,
            metadata=metadata,
        )

    async def _enter_orchestration_wait(self, input_data, dag, run_state) -> bool:
        waiting = [
            task for task in run_state.tasks
            if str(getattr(task.status, "value", task.status)) in {"waiting_human", "waiting_client"}
        ]
        if not waiting:
            return False
        run_id = str(self.state.context.get("run_id") or "")
        registry = self._orchestration_pending_registry()
        records = await registry.list_pending(run_id)
        records_by_id = {record.pending_id: record for record in records}
        human_pending = None
        client_pending = None
        pending_tasks = []
        waiting_task_ids = []
        for task_view in waiting:
            record = records_by_id.get(task_view.pending_id)
            if record is None or record.task_id != task_view.task_id or record.agent_name != task_view.agent_name:
                self.state.status = RuntimeStatus.FAILED
                self.state.error_message = "orchestration_pending_record_missing"
                return False
            payload = dict(record.payload)
            payload.update({
                "pending_id": record.pending_id,
                "execution_id": record.execution_id,
                "run_id": record.run_id,
                "session_id": str(self.state.context.get("session_id") or self.session_id or ""),
                "orchestration": True,
                "orchestration_task_id": task_view.task_id,
                "agent_name": task_view.agent_name,
                "agent": payload.get("agent") or task_view.agent_name,
                "execution_subject": record.execution_subject,
                "kind": record.kind,
                "expires_at": record.expires_at,
            })
            waiting_task_ids.append(task_view.task_id)
            pending_tasks.append({
                "pending_id": record.pending_id,
                "execution_id": record.execution_id,
                "task_id": record.task_id,
                "agent_name": record.agent_name,
                "kind": record.kind,
                "status": record.status,
                "expires_at": record.expires_at,
            })
            if record.kind == "client_execution_required":
                if client_pending is None:
                    client_pending = payload
            elif human_pending is None:
                human_pending = payload

        from application.orchestration.planning import serialize_dag
        from domain.runtime.task_dag import AgentTaskStatus
        self._orchestration_resume = {
            "input_data": input_data,
            "dag": dag,
        }
        self.state.context["orchestration_waiting_task_ids"] = waiting_task_ids
        self.state.context["orchestration_pending_tasks"] = pending_tasks
        self.state.context["orchestration_resume_snapshot"] = {
            "schema_version": CURRENT_RUN_SNAPSHOT_SCHEMA_VERSION,
            "dag": serialize_dag(dag, len(self.orchestrator.plan_records) or 1),
            "plan_version": len(self.orchestrator.plan_records) or 1,
            "replan_count": len(self.orchestrator.replan_records),
            "validation_repair_count": int(self.state.context.get("orchestration_validation_repair_count") or 0),
            "task_pending_records": await registry.snapshot_run(run_id),
            "task_result_records": await self.orchestration_dispatcher.result_snapshot(),
            "budgets": self._orchestration_budget_snapshot(),
            "remaining_timeout_seconds": self._remaining_orchestration_timeout(input_data),
            "deadline_at_unix": time.time() + self._remaining_orchestration_timeout(input_data),
        }
        self.state.context["task_pending_records"] = await registry.snapshot_run(run_id)
        self.state.context["pending_tasks"] = pending_tasks
        if human_pending is not None:
            self.state.context["pending_human_tool"] = human_pending
        else:
            self.state.context.pop("pending_human_tool", None)
        if client_pending is not None:
            self.state.context["pending_client_execution"] = client_pending
        else:
            self.state.context.pop("pending_client_execution", None)
        self.state.status = (
            RuntimeStatus.WAITING_HUMAN
            if human_pending is not None
            else RuntimeStatus.WAITING_CLIENT
        )
        self.state.current_agent = "orchestrator"
        task_map = run_state.task_map
        active_task_exists = any(
            task.status in {AgentTaskStatus.READY, AgentTaskStatus.RUNNING}
            or (
                task.status == AgentTaskStatus.PENDING
                and all(
                    task_map[dependency].status == AgentTaskStatus.SUCCEEDED
                    for dependency in task.dependencies
                )
            )
            for task in run_state.tasks
        )
        self.state.context["orchestration_status"] = (
            "running_with_waiting" if active_task_exists else "all_waiting"
        )
        self._record_orchestration_decision(
            "multi_agent_waiting",
            "pending_tasks",
            waiting_task_ids=waiting_task_ids,
            pending_count=len(waiting_task_ids),
        )
        self._save_current_state()
        return True

    async def _persist_orchestration_checkpoint(self, input_data, dag):
        if self.orchestrator is None or self.orchestration_dispatcher is None:
            raise RuntimeError("orchestration recovery services are unavailable")
        from application.orchestration.planning import serialize_dag

        run_id = str(input_data.run_id)
        registry = self._orchestration_pending_registry()
        pending_records = await registry.snapshot_run(run_id)
        result_records = await self.orchestration_dispatcher.result_snapshot()
        self.state.context["orchestration_resume_snapshot"] = {
            "schema_version": CURRENT_RUN_SNAPSHOT_SCHEMA_VERSION,
            "dag": serialize_dag(dag, len(self.orchestrator.plan_records) or 1),
            "plan_version": len(self.orchestrator.plan_records) or 1,
            "replan_count": len(self.orchestrator.replan_records),
            "validation_repair_count": int(
                self.state.context.get("orchestration_validation_repair_count") or 0
            ),
            "task_pending_records": pending_records,
            "task_result_records": result_records,
            "budgets": self._orchestration_budget_snapshot(),
            "remaining_timeout_seconds": self._remaining_orchestration_timeout(input_data),
            "deadline_at_unix": time.time() + self._remaining_orchestration_timeout(input_data),
        }
        self.state.context["orchestration_status"] = "running"
        self.state.current_agent = "orchestrator"
        self.state.context["task_pending_records"] = pending_records
        await asyncio.to_thread(self._save_current_state)
        if callable(self._persist_callback):
            persisted = await asyncio.to_thread(self._persist_callback)
            if not persisted:
                raise RuntimeError("orchestration recovery snapshot could not be persisted")

    def _orchestration_budget_snapshot(self):
        llm_snapshot = self.llm_budget.snapshot() if self.llm_budget is not None else None
        if llm_snapshot is not None:
            llm_snapshot.pop("metrics", None)
        return {
            "llm": llm_snapshot,
            "tool": self.tool_call_budget.snapshot() if self.tool_call_budget is not None else None,
        }

    def _restore_orchestration_budget_snapshot(self, snapshot):
        if not isinstance(snapshot, dict):
            raise ValueError("orchestration budget snapshot is invalid")
        llm_snapshot = snapshot.get("llm")
        tool_snapshot = snapshot.get("tool")
        if (llm_snapshot is None) != (self.llm_budget is None):
            raise ValueError("Run LLM budget configuration changed during recovery")
        if (tool_snapshot is None) != (self.tool_call_budget is None):
            raise ValueError("Run tool budget configuration changed during recovery")
        if llm_snapshot is not None:
            self.llm_budget.restore(llm_snapshot)
        if tool_snapshot is not None:
            self.tool_call_budget.restore(tool_snapshot)

    def _remaining_orchestration_timeout(self, input_data):
        loop = asyncio.get_running_loop()
        deadline = self.orchestrator._run_deadlines.get(input_data.run_id)
        if deadline is None:
            return input_data.policy.total_timeout_seconds
        return max(0.0, deadline - loop.time())

    def _mark_recovery_failed(self, error_code: str) -> None:
        self.state.status = RuntimeStatus.FAILED
        self.state.error_message = str(error_code)
        self.state.context.pop("pending_client_execution", None)
        self.state.context.pop("last_client_execution", None)
        self._save_current_state()

    async def _cancel_revoked_client_pending(self, pending: Mapping[str, Any], execution_id: str) -> None:
        was_claimed = pending.get("status") == "claimed"
        uncertain = was_claimed or str(pending.get("effect") or "unknown") != "read"
        if pending.get("orchestration") is True:
            registry = self._orchestration_pending_registry()
            await registry.cancel_pending(execution_id, uncertain=uncertain)
            if self._orchestration_resume is None:
                await self._restore_orchestration_resume(pending)
            elif self.orchestrator is not None:
                run_id = str(self.state.context.get("run_id") or "")
                records = await registry.snapshot_run(run_id)
                resume = self._orchestration_resume
                resume["dag"] = await self.orchestrator.reconcile_pending_records(
                    resume["input_data"],
                    resume["dag"],
                    records,
                )
                self.state.context["task_pending_records"] = records
        self.state.context.pop("pending_client_execution", None)
        self.state.context.pop("last_client_execution", None)
        self.state.status = RuntimeStatus.FAILED
        self.state.error_message = (
            "client_capability_revoked_after_claim"
            if uncertain
            else "client_capability_revoked"
        )
        if uncertain:
            self.state.context["client_execution_side_effect_state"] = "uncertain"
        self._save_current_state()

    async def _restore_orchestration_resume(self, pending=None):
        if isinstance(self._orchestration_resume, dict):
            resume = self._orchestration_resume
            registry = self._orchestration_pending_registry()
            run_id = str(self.state.context.get("run_id") or "")
            records = await registry.snapshot_run(run_id)
            resume["dag"] = await self.orchestrator.reconcile_pending_records(
                resume["input_data"],
                resume["dag"],
                records,
            )
            self.state.context["task_pending_records"] = records
            self._clear_expired_pending_context(records)
            return resume
        snapshot = self.state.context.get("orchestration_resume_snapshot")
        if not isinstance(snapshot, dict):
            return None
        try:
            snapshot = migrate_run_snapshot(
                snapshot,
                budgets_enabled=self.llm_budget is not None or self.tool_call_budget is not None,
            )
        except RecoverySchemaError as error:
            self._mark_recovery_failed(f"recovery_schema_incompatible:{error.schema_name}")
            raise
        version = snapshot.get("schema_version", 1)
        if self.orchestrator is None or self.orchestration_dispatcher is None:
            return None
        from application.orchestration.planning import deserialize_dag
        run_id = str(self.state.context.get("run_id") or "")
        try:
            dag = deserialize_dag(snapshot.get("dag") or {})
        except (ValueError, RuntimeError):
            self._mark_recovery_failed("orchestration_dag_snapshot_incompatible")
            raise
        if dag.run_id != run_id:
            self._mark_recovery_failed("orchestration_dag_run_identity_mismatch")
            raise ValueError("orchestration DAG snapshot belongs to another Run")
        if version == CURRENT_RUN_SNAPSHOT_SCHEMA_VERSION:
            try:
                self._restore_orchestration_budget_snapshot(snapshot.get("budgets"))
            except ValueError:
                self._mark_recovery_failed("orchestration_budget_snapshot_incompatible")
                raise
        registry = self._orchestration_pending_registry()
        pending_snapshots = list(snapshot.get("task_pending_records") or [])
        pending_indexes = {
            str(item.get("pending_id") or ""): index
            for index, item in enumerate(pending_snapshots)
            if isinstance(item, dict) and item.get("pending_id")
        }
        for item in await self.orchestration_dispatcher.recover_task_pending_snapshots(dag):
            pending_id = str(item.get("pending_id") or "")
            if not pending_id:
                continue
            index = pending_indexes.get(pending_id)
            if index is None:
                pending_indexes[pending_id] = len(pending_snapshots)
                pending_snapshots.append(item)
                continue
            existing = pending_snapshots[index]
            if existing.get("status") in {"claimed", "expired"} and item.get("status") == "pending":
                pending_snapshots[index] = item
        await self.orchestration_dispatcher.restore_result_snapshot(snapshot.get("task_result_records") or [])
        dag = await self.orchestration_dispatcher.reconcile_task_execution_leases(dag)
        terminal_task_ids = {
            task.task_id
            for task in dag.tasks
            if getattr(task.status, "value", task.status) in {"succeeded", "cancelled", "skipped", "failed"}
        }
        pending_snapshots = [
            item
            for item in pending_snapshots
            if not isinstance(item, dict) or str(item.get("task_id") or "") not in terminal_task_ids
        ]
        try:
            restored_pending = await registry.restore_run(run_id, pending_snapshots)
        except ValueError:
            self._mark_recovery_failed("orchestration_pending_snapshot_incompatible")
            raise
        input_data = self._build_orchestration_input(
            self.state.context.get("original_query")
            or self.state.context.get("initial_input")
            or self.state.context.get("current_input")
        )
        dag_snapshot = snapshot.get("dag") or {}
        plan_version = snapshot.get(
            "plan_version",
            dag_snapshot.get("plan_version", self.state.context.get("orchestration_plan_version", 1)),
        )
        if isinstance(plan_version, bool) or not isinstance(plan_version, int):
            raise ValueError("restored plan version is invalid")
        replan_count = snapshot.get("replan_count", plan_version - 1)
        dag = self.orchestrator.restore_state(
            input_data,
            dag,
            plan_version=plan_version,
            replan_count=replan_count,
        )
        dag = await self.orchestrator.reconcile_pending_records(
            input_data,
            dag,
            restored_pending,
        )
        pending_records = await registry.snapshot_run(run_id)
        self.state.context["task_pending_records"] = pending_records
        self._clear_expired_pending_context(pending_records)
        validation_repair_count = snapshot.get(
            "validation_repair_count",
            self.state.context.get("orchestration_validation_repair_count", 0),
        )
        if isinstance(validation_repair_count, bool) or not isinstance(validation_repair_count, int) or not 0 <= validation_repair_count <= input_data.policy.max_validation_repairs:
            raise ValueError("restored validation repair count is invalid")
        self.state.context["orchestration_plan_version"] = plan_version
        self.state.context["orchestration_replan_count"] = replan_count
        self.state.context["orchestration_validation_repair_count"] = validation_repair_count
        remaining_timeout = snapshot.get("remaining_timeout_seconds", input_data.policy.total_timeout_seconds)
        deadline_at_unix = snapshot.get("deadline_at_unix")
        if deadline_at_unix is not None:
            if isinstance(deadline_at_unix, bool) or not isinstance(deadline_at_unix, (int, float)) or not math.isfinite(deadline_at_unix):
                raise ValueError("restored orchestration deadline timestamp is invalid")
            remaining_timeout = max(0.0, float(deadline_at_unix) - time.time())
        if (
            isinstance(remaining_timeout, bool)
            or not isinstance(remaining_timeout, (int, float))
            or not math.isfinite(remaining_timeout)
            or remaining_timeout < 0
        ):
            raise ValueError("orchestration recovery deadline is invalid")
        self.orchestrator._run_deadlines[run_id] = asyncio.get_running_loop().time() + float(remaining_timeout)
        active_pending = pending or self.state.context.get("pending_human_tool") or self.state.context.get("pending_client_execution") or {}
        self._orchestration_resume = {
            "input_data": input_data,
            "dag": dag,
            "waiting_task_id": active_pending.get("orchestration_task_id"),
            "waiting_pending_id": active_pending.get("pending_id"),
            "waiting_kind": active_pending.get("kind"),
            "execution_subject": active_pending.get("execution_subject"),
            "agent_name": active_pending.get("agent_name"),
        }
        return self._orchestration_resume

    def _orchestration_pending_registry(self):
        orchestrator = self.orchestrator
        registry = getattr(orchestrator, "_pending_registry", None)
        if registry is not None:
            return registry
        for scheduler in (getattr(orchestrator, "_run_schedulers", {}) or {}).values():
            registry = getattr(scheduler, "_pending_registry", None)
            if registry is not None:
                return registry
        return self.task_pending_registry

    async def _orchestration_pending_payload(self, pending_id: str, client: bool = False):
        if not pending_id:
            return None
        resume = await self._restore_orchestration_resume()
        if not isinstance(resume, dict):
            return None
        registry = self._orchestration_pending_registry()
        records = await registry.list_pending(str(self.state.context.get("run_id") or ""))
        record = next(
            (
                item for item in records
                if item.pending_id == pending_id or (client and item.execution_id == pending_id)
            ),
            None,
        )
        if record is None:
            snapshots = await registry.snapshot_run(str(self.state.context.get("run_id") or ""))
            expired = next(
                (
                    item for item in snapshots
                    if item.get("pending_id") == pending_id
                    or (client and item.get("execution_id") == pending_id)
                ),
                None,
            )
            if expired is not None and expired.get("status") == "completed":
                record = await registry.get(str(expired.get("pending_id") or ""))
            elif expired is not None and expired.get("status") in {"expired", "cancelled"}:
                if not records and not any(
                    str(getattr(task.status, "value", task.status)) in {"waiting_human", "waiting_client"}
                    for task in resume["dag"].tasks
                ):
                    self.state.status = RuntimeStatus.RUNNING
                    await self._continue_orchestration_dag(resume["input_data"], resume["dag"])
                    self._save_current_state()
                    if self.state.status in {
                        RuntimeStatus.COMPLETED,
                        RuntimeStatus.FAILED,
                        RuntimeStatus.CANCELLED,
                    }:
                        return None
                raise ValueError("pending has expired" if expired.get("status") == "expired" else "pending was cancelled")
            else:
                return None
        task = resume["dag"].task_map.get(record.task_id)
        if task is None or task.agent_name != record.agent_name or task.pending_id != record.pending_id:
            raise ValueError("orchestration pending task identity mismatch")
        payload = dict(record.payload)
        payload.update({
            "pending_id": record.pending_id,
            "execution_id": record.execution_id,
            "run_id": record.run_id,
            "session_id": str(self.state.context.get("session_id") or self.session_id or ""),
            "orchestration": True,
            "orchestration_task_id": record.task_id,
            "agent_name": record.agent_name,
            "agent": payload.get("agent") or record.agent_name,
            "execution_subject": record.execution_subject,
            "kind": record.kind,
            "expires_at": record.expires_at,
            "decision_id": record.decision_id,
        })
        return payload

    async def _resume_orchestration_after_human(self, pending: Dict[str, Any], action: str, feedback: str, data: Any) -> RuntimeState:
        return await self._resume_orchestration_pending(
            pending,
            action,
            {"feedback": feedback, "data": data},
        )

    async def _resume_orchestration_after_client(self, pending: Dict[str, Any], success: bool, result_data: Any, error: str) -> RuntimeState:
        return await self._resume_orchestration_pending(
            pending,
            "client_result",
            {"success": success, "data": result_data, "error": error},
        )

    async def _resume_orchestration_pending(self, pending: Dict[str, Any], decision: str, result: Any) -> RuntimeState:
        resume = await self._restore_orchestration_resume(pending)
        if not isinstance(resume, dict):
            self.state.status = RuntimeStatus.FAILED
            self.state.error_message = "orchestration_resume_missing"
            return self.state
        dag = resume.get("dag")
        input_data = resume.get("input_data")
        resume["waiting_task_id"] = pending.get("orchestration_task_id")
        resume["waiting_pending_id"] = pending.get("pending_id")
        resume["execution_subject"] = pending.get("execution_subject")
        resume["agent_name"] = pending.get("agent_name")
        pending_id = str(resume.get("waiting_pending_id") or "")
        subject = str(resume.get("execution_subject") or "")
        if dag is None or not pending_id or not subject:
            self.state.status = RuntimeStatus.FAILED
            self.state.error_message = "orchestration_resume_invalid"
            return self.state
        orchestrator = self.orchestrator
        dispatcher = self.orchestration_dispatcher or getattr(orchestrator, "dispatcher", None)
        if orchestrator is None or dispatcher is None or not callable(getattr(dispatcher, "resume", None)):
            self.state.status = RuntimeStatus.FAILED
            self.state.error_message = "orchestration_resume_dispatcher_missing"
            return self.state

        async def execute_resumed(task, registered_pending, action, result_payload, agent, request):
            if registered_pending.kind == "client_execution_required":
                if result_payload.get("success"):
                    client_result = {
                        "success": True,
                        "data": result_payload.get("data"),
                        "error": "",
                    }
                    context = dict(request.context)
                    context["last_client_execution"] = client_result
                    context["client_execution_result"] = client_result
                    value = agent.execute(
                        dict(request.task_input),
                        context,
                        request.private_context,
                        None,
                    )
                    return await value if inspect.isawaitable(value) else value
                error_code = "client_offline" if "offline" in str(result_payload.get("error") or "").lower() else "client_execution_failed"
                return AgentResult(
                    AgentStatus.FAILURE,
                    None,
                    str(result_payload.get("error") or error_code),
                    metadata={"error_code": error_code},
                )

            payload = dict(registered_pending.payload)
            payload["pending_id"] = registered_pending.pending_id
            if payload.get("tool") and payload.get("agent") and payload.get("tool_identity_fingerprint"):
                replay_value = await self._execute_pending(
                    payload,
                    result_payload.get("data") if isinstance(result_payload, dict) else result_payload,
                    approval_required=True,
                )
                if self.state.status == RuntimeStatus.FAILED:
                    return AgentResult(
                        AgentStatus.FAILURE,
                        None,
                        self.state.error_message or "pending_resume_failed",
                        metadata={"error_code": "resume_execution_failed"},
                    )
                if self.state.status == RuntimeStatus.WAITING_HUMAN:
                    next_pending = self.state.context.get("pending_human_tool") or {}
                    return AgentResult(AgentStatus.NEEDS_HUMAN, next_pending, metadata={"quality_score": 0.0})
                metadata = {"quality_score": 1.0}
                if task.input.get("effect") in {"idempotent_write", "non_idempotent_write"}:
                    metadata["side_effect_state"] = "committed"
                return AgentResult(AgentStatus.SUCCESS, replay_value, metadata=metadata)

            context = dict(request.context)
            context["human_decision"] = {
                "approved": action in {"approve", "authorization_completed", "mark_completed"},
                "decision": action,
                "feedback": result_payload.get("feedback") if isinstance(result_payload, dict) else "",
                "data": result_payload.get("data") if isinstance(result_payload, dict) else result_payload,
            }
            context["approved_pending_id"] = registered_pending.pending_id
            value = agent.execute(
                dict(request.task_input),
                context,
                dict(request.private_context),
                None,
            )
            return await value if hasattr(value, "__await__") else value

        try:
            execution = await orchestrator._await_run_deadline(
                input_data,
                orchestrator.resume(
                    input_data,
                    dag,
                    pending_id=pending_id,
                    subject=subject,
                    decision=decision,
                    decision_id=str(pending.get("decision_id") or uuid.uuid4()),
                    handler=lambda task, registered_pending, action, payload: dispatcher.resume(
                        task,
                        registered_pending,
                        action,
                        payload,
                        executor=execute_resumed,
                    ),
                    result=result,
                ),
                dag,
            )
            self._orchestration_resume["dag"] = execution.dag
            from application.orchestration.planning import serialize_dag
            registry = self._orchestration_pending_registry()
            self.state.context["orchestration_resume_snapshot"] = {
                "schema_version": CURRENT_RUN_SNAPSHOT_SCHEMA_VERSION,
                "dag": serialize_dag(execution.dag, len(orchestrator.plan_records) or 1),
                "plan_version": len(orchestrator.plan_records) or 1,
                "replan_count": len(orchestrator.replan_records),
                "validation_repair_count": int(self.state.context.get("orchestration_validation_repair_count") or 0),
                "task_pending_records": await registry.snapshot_run(str(self.state.context.get("run_id") or "")),
                "task_result_records": await dispatcher.result_snapshot(),
                "budgets": self._orchestration_budget_snapshot(),
                "remaining_timeout_seconds": self._remaining_orchestration_timeout(input_data),
                "deadline_at_unix": time.time() + self._remaining_orchestration_timeout(input_data),
            }
            return await self._continue_orchestration_dag(input_data, execution.dag)
        except asyncio.CancelledError:
            self.state.status = RuntimeStatus.FAILED
            self.state.error_message = "orchestration_cancelled"
            raise
        except Exception as error:
            self._log_orchestration_error("resume", error)
            self.state.status = RuntimeStatus.FAILED
            self.state.error_message = f"orchestration_resume_error:{type(error).__name__}"
            self._record_orchestration_decision(
                "multi_agent_failed",
                f"orchestration_resume_error:{type(error).__name__}",
            )
            return self.state

    async def _finish_orchestration(self, input_data, execution) -> RuntimeState:
        orchestrator = self.orchestrator
        aggregator = self.orchestration_result_aggregator
        if orchestrator is None or aggregator is None:
            self.state.status = RuntimeStatus.FAILED
            self.state.error_message = "orchestration_not_available"
            if orchestrator is not None and orchestrator.phase.value not in {"complete", "fail", "cancel"}:
                orchestrator.fail(
                    input_data,
                    code="orchestration_aggregator_missing",
                    message="orchestration result aggregator is not available",
                    dag=execution.dag,
                    used_orchestration=True,
                )
                await asyncio.sleep(0)
                await self.task_observability.flush()
            return self.state
        replan_count = len(orchestrator.replan_records)
        validation_repair_count = int(self.state.context.get("orchestration_validation_repair_count") or 0)
        try:
            while True:
                run_state = orchestrator.run_state
                waiting_task_ids = tuple(getattr(run_state, "waiting_task_ids", ()) or execution.waiting_task_ids)
                if waiting_task_ids:
                    resumed = await self._enter_orchestration_wait(input_data, execution.dag, run_state)
                    if resumed:
                        return self.state
                    await orchestrator.cancel_execution(
                        input_data,
                        execution.dag,
                        message="orchestration_waiting_not_supported",
                    )
                    await self.task_observability.flush()
                    self.state.status = RuntimeStatus.FAILED
                    self.state.error_message = "orchestration_waiting_not_supported"
                    return self.state

                cancelled = tuple(
                    task.task_id
                    for task in (run_state.tasks if run_state else ())
                    if str(getattr(task.status, "value", task.status)) == "cancelled"
                )
                if cancelled or orchestrator.phase.value == "cancel":
                    await self.task_observability.flush()
                    self.state.status = RuntimeStatus.FAILED
                    self.state.error_message = "orchestration_cancelled"
                    self._record_orchestration_decision("multi_agent_cancelled", "cancelled", cancelled_task_ids=list(cancelled))
                    return self.state

                from domain.runtime.task_dag import AgentTaskStatus

                uncertain_tasks = [
                    task.task_id
                    for task in execution.dag.tasks
                    if task.status == AgentTaskStatus.FAILED and task.side_effect_state == "uncertain"
                ]
                if uncertain_tasks:
                    orchestrator.fail(
                        input_data,
                        code="uncertain_side_effect_reconciliation_required",
                        message="non-idempotent task outcomes require explicit reconciliation",
                        dag=execution.dag,
                        used_orchestration=True,
                    )
                    await asyncio.sleep(0)
                    await self.task_observability.flush()
                    self.state.status = RuntimeStatus.FAILED
                    self.state.error_message = "uncertain_side_effect_reconciliation_required"
                    self._record_orchestration_decision(
                        "multi_agent_failed",
                        "uncertain_side_effect_reconciliation_required",
                        task_ids=uncertain_tasks,
                    )
                    return self.state
                report = await orchestrator._await_run_deadline(
                    input_data,
                    aggregator.aggregate(execution.dag, replan_count=replan_count),
                    execution.dag,
                )
                if report.status == "ready":
                    def _pick_final(result_report):
                        dependencies = {dependency for task in execution.dag.tasks for dependency in task.dependencies}
                        terminals = [
                            task.task_id
                            for task in execution.dag.tasks
                            if task.task_id not in dependencies and task.task_id in result_report.outputs
                        ]
                        if not terminals:
                            terminals = list(result_report.outputs.keys())
                        if not terminals:
                            raise ValueError("orchestration produced no final output")
                        values = [result_report.outputs[task_id] for task_id in terminals]
                        return "\n\n".join(value if isinstance(value, str) else str(value) for value in values)

                    final = await orchestrator._await_run_deadline(
                        input_data,
                        aggregator.finalize(report, _pick_final),
                        execution.dag,
                    )
                    orchestrator.complete(
                        input_data,
                        dag=execution.dag,
                        aggregation=report,
                        final_answer=final.final_answer,
                        used_orchestration=True,
                    )
                    await asyncio.sleep(0)
                    await self.task_observability.flush()
                    self.state.status = RuntimeStatus.COMPLETED
                    self.state.final_result = final.final_answer
                    self.state.final_meta = {
                        "orchestrated": True,
                        "task_count": len(execution.dag.tasks),
                        "run_id": str(self.state.context.get("run_id") or ""),
                    }
                    if self.trace_collector:
                        self.trace_collector.persist_workflow(str(final.final_answer))
                    self._record_orchestration_decision(
                        "multi_agent_completed",
                        "completed_after_resume" if replan_count else "completed",
                        task_count=len(execution.dag.tasks),
                        replan_count=replan_count,
                    )
                    self._orchestration_resume = None
                    return self.state

                policy = orchestrator._policy_for(input_data)
                if report.retryable_task_ids and validation_repair_count < policy.max_validation_repairs:
                    self._record_orchestration_decision(
                        "multi_agent_validation_repair",
                        "task_output_validation_failed",
                        task_ids=list(report.retryable_task_ids),
                        repair_count=validation_repair_count + 1,
                    )
                    repaired = await orchestrator.prepare_validation_retry(
                        input_data,
                        execution.dag,
                        report.retryable_task_ids,
                        report.failures,
                    )
                    execution = await orchestrator.dispatch(input_data, repaired)
                    validation_repair_count += 1
                    self.state.context["orchestration_validation_repair_count"] = validation_repair_count
                    continue

                if report.can_replan and replan_count < policy.max_replans:
                    reason = "required task failures: " + ", ".join(sorted(report.failures))
                    self._record_orchestration_decision(
                        "multi_agent_replanning",
                        reason,
                        failed_task_ids=list(report.failures),
                        replan_count=replan_count + 1,
                    )
                    replanned = await orchestrator.replan(
                        input_data,
                        execution.dag,
                        reason,
                        failed_task_ids=tuple(report.failures),
                        failure_reasons=report.failures,
                    )
                    execution = await orchestrator.dispatch(input_data, replanned)
                    replan_count += 1
                    self.state.context["orchestration_replan_count"] = replan_count
                    self.state.context["orchestration_plan_version"] = len(orchestrator.plan_records)
                    continue

                orchestrator.fail(
                    input_data,
                    code=f"orchestration_aggregation_{report.status}",
                    message=f"orchestration aggregation {report.status}",
                    dag=execution.dag,
                    aggregation=report,
                    used_orchestration=True,
                )
                await asyncio.sleep(0)
                await self.task_observability.flush()
                self.state.status = RuntimeStatus.FAILED
                self.state.error_message = f"orchestration_aggregation_{report.status}"
                self._record_orchestration_decision(
                    "multi_agent_failed",
                    f"aggregation_{report.status}",
                    missing_required=list(report.missing_required),
                    can_replan=report.can_replan,
                )
                self._orchestration_resume = None
                return self.state
        except asyncio.CancelledError:
            self.state.status = RuntimeStatus.FAILED
            self.state.error_message = "orchestration_cancelled"
            raise
        except Exception as error:
            self._log_orchestration_error("lifecycle", error)
            if orchestrator.phase.value not in {"complete", "fail", "cancel"}:
                orchestrator.fail(
                    input_data,
                    code=f"orchestration_finalize_error:{type(error).__name__}",
                    message=str(error),
                    dag=execution.dag,
                    used_orchestration=True,
                )
            await asyncio.sleep(0)
            await self.task_observability.flush()
            self.state.status = RuntimeStatus.FAILED
            if orchestrator.phase.value == "cancel":
                self.state.error_message = "orchestration_cancelled"
            elif getattr(error, "code", None) == "deadline_exceeded":
                self.state.error_message = "orchestration_deadline_exceeded"
            else:
                self.state.error_message = f"orchestration_finalize_error:{type(error).__name__}"
            self._orchestration_resume = None
            return self.state

    async def _continue_orchestration_dag(self, input_data, dag) -> RuntimeState:
        orchestrator = self.orchestrator
        if orchestrator is None:
            self.state.status = RuntimeStatus.FAILED
            self.state.error_message = "orchestration_not_available"
            return self.state
        try:
            continue_dispatch = getattr(orchestrator, "continue_dispatch", None)
            execution = await orchestrator._await_run_deadline(
                input_data,
                continue_dispatch(input_data, dag)
                if callable(continue_dispatch)
                else orchestrator.dispatch(input_data, dag),
                dag,
            )
            return await self._finish_orchestration(input_data, execution)
        except asyncio.CancelledError:
            self.state.status = RuntimeStatus.FAILED
            self.state.error_message = "orchestration_cancelled"
            raise
        except Exception as error:
            self._log_orchestration_error("lifecycle", error)
            if orchestrator.phase.value not in {"complete", "fail", "cancel"}:
                orchestrator.fail(
                    input_data,
                    code=f"orchestration_resume_error:{type(error).__name__}",
                    message=str(error),
                    dag=dag,
                    used_orchestration=True,
                )
            await asyncio.sleep(0)
            await self.task_observability.flush()
            self.state.status = RuntimeStatus.FAILED
            if orchestrator.phase.value == "cancel":
                self.state.error_message = "orchestration_cancelled"
            elif getattr(error, "code", None) == "deadline_exceeded":
                self.state.error_message = "orchestration_deadline_exceeded"
            else:
                self.state.error_message = f"orchestration_resume_error:{type(error).__name__}"
            self._record_orchestration_decision(
                "multi_agent_failed",
                f"orchestration_resume_error:{type(error).__name__}",
            )
            return self.state


    def _clear_expired_pending_context(self, records) -> None:
        expired = {
            str(item.get("pending_id") or "")
            for item in records
            if isinstance(item, dict) and item.get("status") in {"expired", "cancelled"}
        }
        if not expired:
            return
        for key in ("pending_human_tool", "pending_client_execution"):
            pending = self.state.context.get(key)
            if isinstance(pending, dict) and str(pending.get("pending_id") or "") in expired:
                self.state.context.pop(key, None)
        for key in ("pending_tasks", "orchestration_pending_tasks"):
            pending_items = self.state.context.get(key)
            if isinstance(pending_items, list):
                self.state.context[key] = [
                    item for item in pending_items
                    if not isinstance(item, dict) or str(item.get("pending_id") or "") not in expired
                ]
        expired_tasks = {
            str(item.get("task_id") or "")
            for item in records
            if isinstance(item, dict)
            and item.get("status") in {"expired", "cancelled"}
            and item.get("task_id")
        }
        waiting = self.state.context.get("orchestration_waiting_task_ids")
        if isinstance(waiting, (list, tuple)):
            self.state.context["orchestration_waiting_task_ids"] = [
                task_id for task_id in waiting if str(task_id) not in expired_tasks
            ]

    def _log_orchestration_error(self, phase: str, error: Exception) -> None:
        frames = traceback.extract_tb(error.__traceback__) if error.__traceback__ else []
        location = frames[-1] if frames else None
        error_location = (
            f"{location.filename.rsplit('/', 1)[-1]}:{location.lineno}:{location.name}"
            if location is not None
            else "unknown"
        )
        self.logger.error(
            "Orchestration lifecycle error phase=%s error_type=%s location=%s",
            phase,
            type(error).__name__,
            error_location,
        )

    def _record_orchestration_decision(self, mode: str, reason: str, **extra: Any) -> None:
        record = {
            "mode": mode,
            "reason": reason,
            "run_id": self.state.context.get("run_id"),
            "session_id": self.state.context.get("session_id") or self.session_id,
        }
        record.update({k: v for k, v in extra.items() if v is not None})
        decisions = self.state.context.setdefault("orchestration_decisions", [])
        decisions.append(record)
        self.logger.info("orchestration_decision %s", record)

    def _orchestration_fallback_allowed(self) -> bool:
        policy = self.state.context.get("orchestration_policy") or {}
        if not isinstance(policy, dict):
            return True
        return bool(policy.get("allow_single_agent_fallback", True))

    async def _maybe_run_orchestration(self, current_input: Any, stream_callback=None) -> RuntimeState | None:
        if self.state.status != RuntimeStatus.RUNNING:
            return None
        if self.state.context.get("orchestration_status") == "running" and isinstance(
            self.state.context.get("orchestration_resume_snapshot"), dict
        ):
            self._refresh_orchestration_binding()
            resume = await self._restore_orchestration_resume()
            if not isinstance(resume, dict):
                self.state.status = RuntimeStatus.FAILED
                self.state.error_message = "orchestration_recovery_snapshot_unavailable"
                return self.state
            return await self._continue_orchestration_dag(resume["input_data"], resume["dag"])
        if self.orchestrator is None:
            return None
        if self.state.iteration_count != 0:
            return None
        if self.state.current_agent not in {"qa", "planning"}:
            return None
        if not self._orchestration_enabled():
            self._record_orchestration_decision("single_agent", "policy_or_availability")
            return None
        self._refresh_orchestration_binding()
        orchestrator = self.orchestrator
        if orchestrator is None:
            return None
        input_data = self._build_orchestration_input(current_input)
        mode = orchestrator.select_execution_mode(input_data, planned_task_count=input_data.policy.min_tasks_for_orchestration)
        if mode != "multi_agent":
            self._record_orchestration_decision("single_agent", "policy_or_availability")
            return None
        self._bind_orchestration_stream(stream_callback)
        self._record_orchestration_decision("multi_agent_candidate", "policy_allows", allowed_agents=list(input_data.allowed_agent_names))
        try:
            dag = await orchestrator.plan(input_data)
            self.state.context["orchestration_plan_version"] = len(orchestrator.plan_records)
            self.state.context["orchestration_replan_count"] = len(orchestrator.replan_records)
        except Exception as error:
            if getattr(error, "code", None) in {"cancelled", "deadline_exceeded"}:
                await asyncio.sleep(0)
                await self.task_observability.flush()
                self.state.status = RuntimeStatus.FAILED
                self.state.error_message = "orchestration_cancelled" if error.code == "cancelled" else "orchestration_deadline_exceeded"
                self._record_orchestration_decision("multi_agent_cancelled" if error.code == "cancelled" else "multi_agent_timed_out", error.code)
                return self.state
            self._record_orchestration_decision("single_agent", "planner_error", error_type=type(error).__name__)
            if self._orchestration_fallback_allowed():
                if orchestrator.phase.value not in {"complete", "fail", "cancel"}:
                    await orchestrator.cancel_execution(input_data, message="single_agent_fallback")
                    await self.task_observability.flush()
                return None
            raise
        if dag is None:
            record = orchestrator.last_plan_record
            reason = record.fallback_reason if record else "planner_fallback"
            if record is not None and record.final_answer and reason in {"planner_completed", "planner_clarification"}:
                self.state.final_result = record.final_answer
                self.state.current_agent = "planning"
                self.state.status = RuntimeStatus.COMPLETED
                self._record_orchestration_decision(
                    "clarification_requested" if reason == "planner_clarification" else "single_agent",
                    reason,
                )
                return self.state
            self._record_orchestration_decision("single_agent", reason)
            return None
        try:
            validated = await orchestrator.validate(input_data, dag)
        except Exception as error:
            self._record_orchestration_decision("single_agent", "validation_error", error_type=type(error).__name__)
            if self._orchestration_fallback_allowed():
                if orchestrator.phase.value not in {"complete", "fail", "cancel"}:
                    await orchestrator.cancel_execution(input_data, dag, message="single_agent_fallback")
                    await self.task_observability.flush()
                return None
            raise
        try:
            execution = await orchestrator.dispatch(input_data, validated)
            return await self._finish_orchestration(input_data, execution)
        except asyncio.CancelledError:
            self.state.status = RuntimeStatus.FAILED
            self.state.error_message = "orchestration_cancelled"
            self._record_orchestration_decision("multi_agent_cancelled", "cancelled")
            raise
        except Exception as error:
            self._log_orchestration_error("lifecycle", error)
            if orchestrator.phase.value not in {"complete", "fail", "cancel"}:
                orchestrator.fail(
                    input_data,
                    code=f"orchestration_error:{type(error).__name__}",
                    message=str(error),
                    dag=dag,
                    used_orchestration=True,
                )
                await asyncio.sleep(0)
                await self.task_observability.flush()
            elif getattr(error, "code", None) in {"cancelled", "deadline_exceeded"}:
                await asyncio.sleep(0)
                await self.task_observability.flush()
            if getattr(error, "code", None) == "deadline_exceeded":
                self._record_orchestration_decision("multi_agent_timed_out", "deadline_exceeded")
                self.state.error_message = "orchestration_deadline_exceeded"
            elif getattr(error, "code", None) == "cancelled" or orchestrator.phase.value == "cancel":
                self._record_orchestration_decision("multi_agent_cancelled", "cancelled")
                self.state.error_message = "orchestration_cancelled"
            else:
                self._record_orchestration_decision("multi_agent_failed", "orchestration_error", error_type=type(error).__name__)
                self.state.error_message = f"orchestration_error:{type(error).__name__}"
            self.state.status = RuntimeStatus.FAILED
            return self.state

    def _preserved_context(self) -> Dict[str, Any]:
        return {
            key: value
            for key, value in self.state.context.items()
            if key in RUNTIME_ENVIRONMENT_CONTEXT_KEYS
        }

    def _pending_payload(self, name, result) -> Dict[str, Any]:
        data = result.data if isinstance(result.data, dict) else {}
        payload = {
            "pending_id": str(uuid.uuid4()),
            "agent": name,
            "run_id": self.state.context.get("run_id", ""),
            "session_id": self.state.context.get("session_id") or self.session_id or "",
            "owner_id": self.state.context.get("owner_id", ""),
            "client_id": self.state.context.get("client_id", ""),
            "tool": data.get("tool", ""),
            "task": data.get("task", ""),
            "arguments": data.get("arguments", {}),
            "original_query": self.state.context.get("original_query", ""),
            "kind": data.get("kind") or data.get("action") or "tool_approval",
            "status": "pending",
            "expires_at": None,
            "resume_strategy": "resume_after_decision",
        }
        for key in ("action", "provider", "resource_metadata", "safety", "scope", "scopes", "authorize_url", "state", "redirect_uri", "effect", "operation", "operation_id", "arguments_fingerprint", "tool_schema_version", "tool_identity_fingerprint", "tool_identity_schema_version", "task_id", "task_epoch", "run_owner_epoch", "side_effect_state", "expires_at", "request_correlation_id"):
            if key in data and data.get(key) not in (None, ""):
                payload[key] = data[key]
        agent = self.agents.get(name)
        registered_tools = getattr(agent, "tools", {})
        tool_info = registered_tools.get(payload["tool"]) if isinstance(registered_tools, dict) else None
        identity_builder = getattr(agent, "_tool_identity_fingerprint", None)
        if isinstance(tool_info, dict) and callable(identity_builder):
            payload["tool_identity_fingerprint"] = identity_builder(tool_info)
            payload.setdefault("tool_schema_version", str(tool_info.get("schema_version") or "1"))
            payload.setdefault("tool_identity_schema_version", CURRENT_TOOL_IDENTITY_SCHEMA_VERSION)
        if "scope" not in payload and "scopes" in payload:
            payload["scope"] = payload.pop("scopes")
        else:
            payload.pop("scopes", None)
        return payload

    def _client_pending_payload(self, name, result) -> Dict[str, Any]:
        data = result.data if isinstance(result.data, dict) else {}
        pending_id = str(uuid.uuid4())
        try:
            ttl = float(os.getenv("CLIENT_EXECUTION_PENDING_TTL_SECONDS", "900"))
            if not math.isfinite(ttl) or ttl <= 0:
                ttl = 900.0
        except (TypeError, ValueError):
            ttl = 900.0
        ttl = min(max(ttl, 1.0), 86400.0)
        current_task = self.state.context.get("current_task")
        task_id = (
            data.get("task_id")
            or self.state.context.get("active_task_id")
            or self.state.context.get("current_task_id")
            or self.state.context.get("task_id")
            or (current_task.get("task_id") if isinstance(current_task, dict) else None)
            or name
        )
        payload = {
            "pending_id": pending_id, "execution_id": pending_id, "agent": name,
            "run_id": self.state.context.get("run_id", ""),
            "session_id": self.state.context.get("session_id") or self.session_id or "",
            "owner_id": self.state.context.get("owner_id", ""),
            "client_id": self.state.context.get("client_id", ""),
            "task_id": str(task_id),
            "tool": data.get("tool") or data.get("tool_name") or "",
            "task": data.get("task") or data.get("description") or "",
            "arguments": data.get("arguments") or {"description": data.get("description", "")},
            "original_query": self.state.context.get("original_query", ""),
            "kind": data.get("kind") or "client_execution_required",
            "action": data.get("action") or "client_execution_required",
            "execution_location": "client",
            "client_capabilities": list(self.state.context.get("client_capabilities") or []),
            "status": "pending",
            "expires_at": time.time() + ttl,
            "resume_strategy": "resume_after_client_result",
        }
        self._copy_optional(data, payload, ("backend_available", "reason", "required_capability"))
        return payload

    @staticmethod
    def _copy_optional(data: Dict[str, Any], payload: Dict[str, Any], keys: tuple[str, ...]) -> None:
        for key in keys:
            if key in data and data.get(key) not in (None, ""):
                payload[key] = data[key]

    def _notify_trace_collector(self, name, input_pay, result):
        if not self.trace_collector:
            return
            
        from schemas.evolution_trace import AgentExecutionTrace, TraceStatus
        self.trace_collector.record_agent_execution(AgentExecutionTrace(
            agent_name=name,
            input_payload=input_pay,
            output_message=result.message,
            status=TraceStatus.SUCCESS if result.status != AgentStatus.FAILURE else TraceStatus.FAILURE,
            thought_process=result.thought_process,
            tool_calls=result.tool_calls
        ))

    async def _process_result(self, result: AgentResult) -> Any:
        handlers = {
            AgentStatus.COMPLETE: self._on_complete,
            AgentStatus.NEEDS_HUMAN: self._on_human_required,
            AgentStatus.NEEDS_CLIENT_EXECUTION: self._on_client_execution_required,
            AgentStatus.FAILURE: self._on_failure,
            AgentStatus.NEEDS_RETRY: self._on_retry,
            AgentStatus.SUCCESS: self._on_continue,
            AgentStatus.CONTINUE: self._on_continue,
        }
        handler = handlers.get(result.status)
        if handler:
            return await handler(result)
        return result.data

    async def _on_complete(self, result: AgentResult) -> Any:
        self.state.status = RuntimeStatus.COMPLETED
        self.state.final_result = result.data
        if self.trace_collector:
            self.trace_collector.persist_workflow(str(result.data))
        return result.data

    async def _on_failure(self, result: AgentResult) -> Any:
        self.state.status = RuntimeStatus.FAILED
        self.state.error_message = redact_persisted_text(result.message or "")
        return result.data

    async def _on_human_required(self, result: AgentResult) -> Any:
        self.state.status = RuntimeStatus.WAITING_HUMAN
        self.state.current_agent = result.next_agent or "planning"
        return result.data

    async def _on_client_execution_required(self, result: AgentResult) -> Any:
        self.state.status = RuntimeStatus.WAITING_CLIENT
        self.state.current_agent = result.next_agent or self.state.current_agent
        return result.data

    async def _on_retry(self, result: AgentResult) -> Any:
        return result.data

    async def _on_continue(self, result: AgentResult) -> Any:
        if result.next_agent:
            self.state.current_agent = result.next_agent
        return result.data

    def _handle_iteration_limit(self):
        self.state.status = RuntimeStatus.MAX_ITERATIONS
        self.state.iteration_count_round += 1
        self.state.error_message = "IterationLimitReached"

    def _handle_missing_agent(self, name):
        self.state.status = RuntimeStatus.FAILED
        self.state.error_message = f"AgentNotFound: {name}"

    def _save_current_state(self):
        if not self.context_storage:
            return
        run_id = str(self.state.context.get("run_id") or "")
        if not run_id:
            return
        try:
            data = dict(self.state.to_dict())
            data["run_id"] = run_id
            data["session_id"] = self.session_id
            ctx = data.get("context")
            if isinstance(ctx, dict):
                ctx = dict(ctx)
                data["context"] = ctx
                for key in RUNTIME_ENVIRONMENT_CONTEXT_KEYS:
                    ctx.pop(key, None)
                for key in ("conversation_history", "session_summary", "relevant_memories"):
                    ctx.pop(key, None)
            data = redact_persisted_data(self._json_safe_snapshot(data))
            self.context_storage.save(run_id, data)
        except Exception:
            self.logger.error("Failed to save runtime state")

    @staticmethod
    def _json_safe_snapshot(value: Any, depth: int = 0) -> Any:
        if depth > 6:
            return redact_persisted_text(str(value))
        if isinstance(value, str):
            return redact_persisted_text(value)
        if value is None or isinstance(value, (int, float, bool)):
            return value
        if isinstance(value, dict):
            out = {}
            for key, item in value.items():
                name = str(key)
                if is_sensitive_key(name) or name in {
                    "authorization_context",
                    "client_identity",
                    "credentials",
                    "headers",
                    "mcp_env",
                    "mcp_headers",
                }:
                    continue
                if name in {"mcp_registry", "registry", "transport", "process", "client"} and not isinstance(item, (str, int, float, bool, list, dict)):
                    continue
                out[name] = AgentRuntime._json_safe_snapshot(item, depth + 1)
            return out
        if isinstance(value, (list, tuple, set)):
            return [AgentRuntime._json_safe_snapshot(item, depth + 1) for item in list(value)]
        try:
            import json as _json
            _json.dumps(value)
            return value
        except Exception:
            return redact_persisted_text(str(value))

    ALLOWED_DECISIONS = {"approve", "reject", "authorization_completed", "cancel", "mark_completed", "confirm_retry"}
    PENDING_DECISIONS = {
        "mcp_auth_required": {"authorization_completed", "reject", "cancel"},
        "operation_approval": {"approve", "reject", "cancel"},
        "tool_approval": {"approve", "reject", "cancel"},
        "write_outcome_confirmation": {"mark_completed", "confirm_retry", "cancel"},
        "orchestration_task_waiting": {"approve", "reject", "cancel"},
    }

    async def handle_decision(
        self, approved: bool = False, feedback: str = "", data: Any = None,
        decision: str = "", pending_id: str = "",
    ) -> RuntimeState:
        pending = self.state.context.get("pending_human_tool", {})
        if pending_id and (
            str(pending.get("pending_id") or "") != pending_id
            or pending.get("orchestration") is True
        ):
            orchestration_pending = await self._orchestration_pending_payload(pending_id)
            if orchestration_pending is not None:
                pending = orchestration_pending
            elif self.state.status in {RuntimeStatus.COMPLETED, RuntimeStatus.FAILED, RuntimeStatus.CANCELLED}:
                return self.state
        action = self._normalize_decision(decision, approved)
        if action not in self.ALLOWED_DECISIONS:
            raise ValueError(f"invalid decision: {action}")
        idem = self._idempotent_decision(pending_id, pending, action)
        if idem is not None:
            return idem
        if self.state.status != RuntimeStatus.WAITING_HUMAN:
            raise Exception("Agent is not waiting for human decision")
        self._assert_pending(pending_id, pending)
        expires_at = pending.get("expires_at")
        if expires_at is not None and float(expires_at) <= time.time():
            raise ValueError("pending has expired")
        self._validate_pending_decision(pending, action)
        if pending.get("orchestration") is True:
            if self._orchestration_resume is None:
                await self._restore_orchestration_resume(pending)
            self._validate_pending_identity(pending)
            if action == "cancel":
                self._record_decision(pending, action, feedback, data)
                return await self.cancel("user_cancelled")
            if action == "authorization_completed":
                self._assert_authorized(pending)
                self._validate_auth_resume_effect(pending)
                self._validate_registered_pending(pending)
            if (
                action in {"approve", "confirm_retry"}
                and pending.get("kind") in {"operation_approval", "tool_approval", "write_outcome_confirmation"}
                and pending.get("tool_identity_fingerprint")
            ):
                self._validate_operation_pending(pending)
                self._validate_registered_pending(pending)
            if action == "mark_completed":
                self._validate_operation_pending(pending)
                self._validate_registered_pending(pending)
            self._record_decision(pending, action, feedback, data)
            self.state.context.pop("pending_human_tool", None)
            self.state.status = RuntimeStatus.RUNNING
            result = await self._resume_orchestration_after_human(pending, action, feedback, data)
            self._save_current_state()
            return result
        if action == "authorization_completed":
            self._assert_authorized(pending)
            self._validate_auth_resume_effect(pending)
            self._validate_registered_pending(pending)
        if action in {"approve", "confirm_retry"}:
            if pending.get("kind") in {"operation_approval", "write_outcome_confirmation"}:
                self._validate_operation_pending(pending)
            self._validate_registered_pending(pending)
        if action == "mark_completed":
            self._validate_operation_pending(pending)
            self._validate_registered_pending(pending)
        self._record_decision(pending, action, feedback, data)
        self.state.context.pop("pending_human_tool", None)
        self.state.status = RuntimeStatus.RUNNING
        current_input = await self._resolve_decision(action, pending, feedback, data)
        if self.state.status not in {RuntimeStatus.FAILED, RuntimeStatus.WAITING_HUMAN}:
            self.state.status = RuntimeStatus.RUNNING
        if self.state.status == RuntimeStatus.RUNNING:
            await self._prepare_single_agent_pending_resume(current_input)
            result = await self._run_loop(current_input)
        else:
            result = self.state
        if callable(self._persist_callback):
            persisted = await asyncio.to_thread(self._persist_callback)
            if persisted is False:
                raise RuntimeError("run_owner_fence_lost")
        self._save_current_state()
        return result

    def _idempotent_decision(self, pending_id: str, pending: Dict[str, Any], action: str = ""):
        current = str(pending.get("pending_id") or "")
        decided = self.state.context.get("decided_pending_ids", {})
        prev = decided.get(pending_id)
        if pending_id and prev and pending_id != current:
            if action and prev.get("decision") and prev.get("decision") != action:
                raise ValueError("decision conflicts with previous submission")
            return self.state
        return None

    def _assert_pending(self, pending_id: str, pending: Dict[str, Any]) -> None:
        current = str(pending.get("pending_id") or "")
        decided = self.state.context.get("decided_pending_ids", {})
        if not pending_id:
            raise ValueError("pending_id is required")
        if not current:
            raise ValueError("no pending action")
        if pending_id != current:
            if pending_id in decided:
                raise ValueError("pending action already decided")
            raise ValueError("pending_id does not match current pending action")
        if current in decided:
            raise ValueError("pending action already decided")

    @staticmethod
    def _normalize_decision(decision: str, approved: bool) -> str:
        if decision:
            return decision
        return "approve" if approved else "reject"

    def _record_decision(self, pending, action, feedback, data) -> None:
        pid = str(pending.get("pending_id") or "")
        decided = self.state.context.setdefault("decided_pending_ids", {})
        if pid:
            decided[pid] = {"decision": action, "at": time.time()}
        self.state.context["human_decision"] = {
            "approved": action in {"approve", "authorization_completed"},
            "decision": action, "feedback": feedback, "data": data,
        }

    def _validate_pending_decision(self, pending: Dict[str, Any], action: str) -> None:
        kind = str(pending.get("kind") or "")
        allowed = self.PENDING_DECISIONS.get(kind)
        if not allowed or action not in allowed:
            raise ValueError(f"decision {action} is not allowed for pending kind {kind or 'unknown'}")

    @staticmethod
    def _canonical_fingerprint(value: Any) -> str:
        from .operation_fingerprint import arguments_fingerprint

        return arguments_fingerprint(value)

    def _validate_registered_pending(self, pending: Dict[str, Any]) -> None:
        self._validate_pending_identity(pending)
        agent_name = str(pending.get("agent") or "")
        tool_name = str(pending.get("tool") or "")
        agent = self.agents.get(agent_name)
        tool_registry = getattr(agent, "tools", {})
        tool_info = tool_registry.get(tool_name) if isinstance(tool_registry, dict) else None
        if not isinstance(tool_info, dict):
            raise ValueError("pending tool is no longer registered")
        effect = str(tool_info.get("effect") or "unknown")
        if effect != str(pending.get("effect") or "unknown"):
            raise ValueError("registered tool effect changed while pending")
        schema_version = str(tool_info.get("schema_version") or "1")
        if schema_version != str(pending.get("tool_schema_version") or "1"):
            raise ValueError("registered tool schema changed while pending")
        try:
            validate_tool_identity_schema_version(
                pending.get("tool_identity_schema_version", CURRENT_TOOL_IDENTITY_SCHEMA_VERSION)
            )
        except RecoverySchemaError as error:
            raise ValueError("pending tool identity schema is unsupported") from error
        identity_fingerprint = str(pending.get("tool_identity_fingerprint") or "")
        identity_builder = getattr(agent, "_tool_identity_fingerprint", None)
        if not identity_fingerprint or not callable(identity_builder):
            raise ValueError("pending tool identity is missing or cannot be verified")
        if identity_builder(tool_info) != identity_fingerprint:
            raise ValueError("registered tool identity changed while pending")
        arguments = pending.get("arguments")
        if arguments is None:
            arguments = {"description": pending.get("task", "")}
        fingerprint = pending.get("arguments_fingerprint")
        if fingerprint and self._canonical_fingerprint(arguments) != fingerprint:
            raise ValueError("pending arguments fingerprint mismatch")
        saved_operation = pending.get("operation")
        if saved_operation is not None:
            builder = getattr(agent, "_build_operation", None)
            if not callable(builder):
                raise ValueError("pending operation cannot be verified by the registered tool")
            if builder(tool_name, arguments) != saved_operation:
                raise ValueError("pending operation does not match registered tool definition")

    def _validate_pending_identity(self, pending, context=None):
        current = context if isinstance(context, dict) else self.state.context
        fields = {
            "run_id": current.get("run_id", ""),
            "session_id": current.get("session_id") or self.session_id or "",
            "owner_id": current.get("owner_id", ""),
            "client_id": current.get("client_id", ""),
        }
        for key, value in fields.items():
            pending_value = pending.get(key)
            if not value or not pending_value or pending_value == value:
                continue
            if key == "client_id":
                raise ValueError("pending decision identity mismatch")
            if key == "owner_id":
                raise ValueError("pending decision owner mismatch")
            raise ValueError("pending decision belongs to another Run identity")

    def _validate_operation_pending(self, pending: Dict[str, Any]) -> None:
        arguments = pending.get("arguments")
        if not isinstance(arguments, (dict, list, str, int, float, bool)) and arguments is not None:
            raise ValueError("operation arguments must contain JSON values")
        fingerprint = self._canonical_fingerprint(arguments)
        expected = str(pending.get("arguments_fingerprint") or "")
        if not expected or fingerprint != expected:
            raise ValueError("operation arguments fingerprint mismatch")
        expires_at = pending.get("expires_at")
        if expires_at is not None and float(expires_at) <= time.time():
            raise ValueError("operation approval has expired")
        try:
            validate_tool_identity_schema_version(
                pending.get("tool_identity_schema_version", CURRENT_TOOL_IDENTITY_SCHEMA_VERSION)
            )
        except RecoverySchemaError as error:
            raise ValueError("operation tool identity schema is unsupported") from error
        operation = pending.get("operation")
        if not isinstance(operation, dict) or not operation.get("effect"):
            raise ValueError("operation metadata is required")
        if operation.get("effect") not in {"idempotent_write", "non_idempotent_write"}:
            raise ValueError("operation approval requires a write effect")
        if pending.get("kind") == "write_outcome_confirmation" and operation.get("effect") != "non_idempotent_write":
            raise ValueError("write outcome confirmation requires a non-idempotent write")

    def _validate_auth_resume_effect(self, pending: Dict[str, Any]) -> None:
        effect = str(pending.get("effect") or "")
        if effect not in {"read", "idempotent_write", "non_idempotent_write"}:
            raise ValueError("tool effect is missing or unsupported; authorization resume is blocked")

    async def _resolve_single_agent_uncertain_checkpoint(
        self,
        pending: Dict[str, Any],
        resolution: str,
    ) -> None:
        if not self.state.context.get("single_agent_run"):
            return
        if pending.get("kind") != "write_outcome_confirmation" or pending.get("effect") != "non_idempotent_write":
            raise ValueError("Single-Agent uncertain resolution identity is invalid")
        agent_name = str(pending.get("agent") or "")
        private = self.state.private_contexts.get(agent_name)
        if not isinstance(private, dict):
            raise ValueError("Single-Agent uncertain checkpoint is missing")
        checkpoint = private.get("_agent_task_resume_checkpoint")
        if not isinstance(checkpoint, Mapping) or checkpoint.get("phase") != "tool_execution_started":
            raise ValueError("Single-Agent uncertain checkpoint phase is invalid")
        identity = {
            "tool_name": pending.get("tool"),
            "task_id": pending.get("task_id"),
            "task_epoch": pending.get("task_epoch"),
            "operation_id": pending.get("operation_id"),
            "arguments_fingerprint": pending.get("arguments_fingerprint"),
            "tool_identity_fingerprint": pending.get("tool_identity_fingerprint"),
        }
        if any(checkpoint.get(key) != value for key, value in identity.items()):
            raise ValueError("Single-Agent uncertain checkpoint identity mismatch")
        checkpoint_owner_epoch = checkpoint.get("run_owner_epoch")
        pending_owner_epoch = pending.get("run_owner_epoch")
        if (
            isinstance(checkpoint_owner_epoch, bool)
            or not isinstance(checkpoint_owner_epoch, int)
            or checkpoint_owner_epoch > self.runtime_owner_epoch
            or pending_owner_epoch != checkpoint_owner_epoch
            or pending.get("effect") != checkpoint.get("effect")
            or pending.get("operation") != checkpoint.get("operation")
        ):
            raise ValueError("Single-Agent uncertain checkpoint owner epoch or operation is invalid")
        if resolution not in {"completed", "retry"}:
            raise ValueError("Single-Agent uncertain resolution is invalid")
        resolved = dict(checkpoint)
        resolved["run_owner_epoch"] = int(self.runtime_owner_epoch or 1)
        if resolution == "completed":
            resolved["phase"] = "tool_execution_completed"
            resolved["side_effect_state"] = "committed"
            resolved["observation"] = {
                "confirmed_by_user": True,
                "operation_id": resolved.get("operation_id"),
            }
        else:
            resolved["phase"] = "reconciled_retry"
            resolved["side_effect_state"] = "none"
            resolved["recovery_resolution"] = "retry"
        private["_agent_task_resume_checkpoint"] = resolved
        current = self.state.context.get("single_agent_checkpoint") or {}
        input_fingerprint = str(
            current.get("input_fingerprint")
            or arguments_fingerprint({"input": self.state.context.get("single_agent_current_input")})
        )
        await self._persist_single_agent_checkpoint(
            agent_name,
            str(pending["task_id"]),
            int(pending["task_epoch"]),
            input_fingerprint,
            "pending",
            checkpoint=resolved,
        )

    async def _resolve_decision(self, action, pending, feedback, data) -> Any:
        if action in {"reject", "cancel"}:
            return feedback or f"User {action}ed the previous step."
        if action == "authorization_completed":
            effect = str(pending.get("effect") or "")
            if effect == "read":
                return await self._execute_pending(pending, data)
            return self._create_operation_approval(pending)
        if action == "approve":
            if pending.get("kind") == "operation_approval":
                return await self._execute_pending(pending, data, approval_required=True)
            return await self._execute_pending(pending, data, approval_required=True)
        if action == "mark_completed":
            await self._resolve_single_agent_uncertain_checkpoint(pending, "completed")
            self.state.context.setdefault("write_outcome_results", {})[pending["pending_id"]] = {
                "status": "confirmed_success",
                "at": time.time(),
            }
            return feedback or "The write operation was marked completed by the user."
        if action == "confirm_retry":
            await self._resolve_single_agent_uncertain_checkpoint(pending, "retry")
            retry_pending = dict(pending)
            retry_pending["pending_id"] = str(uuid.uuid4())
            retry_pending["kind"] = "operation_approval"
            retry_pending["action"] = "operation_approval"
            retry_pending["status"] = "pending"
            retry_pending["created_at"] = time.time()
            retry_pending["expires_at"] = time.time() + 600
            self.state.context["pending_human_tool"] = retry_pending
            self.state.status = RuntimeStatus.WAITING_HUMAN
            return retry_pending
        raise ValueError(f"invalid decision: {action}")

    def _create_operation_approval(self, pending: Dict[str, Any]) -> Dict[str, Any]:
        approval = dict(pending)
        arguments = approval.get("arguments") or {}
        fingerprint = self._canonical_fingerprint(arguments)
        approval["pending_id"] = str(uuid.uuid4())
        approval["kind"] = "operation_approval"
        approval["action"] = "operation_approval"
        approval["status"] = "pending"
        approval["created_at"] = time.time()
        approval["expires_at"] = time.time() + 600
        approval["arguments_fingerprint"] = fingerprint
        approval["operation"] = dict(pending.get("operation") or {"effect": pending.get("effect", "")})
        approval["operation"].setdefault("effect", pending.get("effect", ""))
        approval["operation"].setdefault("arguments_fingerprint", fingerprint)
        approval["operation"].setdefault("tool_schema_version", pending.get("tool_schema_version", "1"))
        self.state.context["pending_human_tool"] = approval
        self.state.status = RuntimeStatus.WAITING_HUMAN
        emit("operation_approval_required", tool=approval.get("tool", ""), provider=approval.get("provider", ""))
        return approval

    async def _execute_pending(self, pending: Dict[str, Any], data: Any, approval_required: bool = False) -> Any:
        self._validate_pending_identity(pending)
        tool = str(pending.get("tool") or "")
        agent_name = str(pending.get("agent") or "")
        agent = self.agents.get(agent_name)
        execute = getattr(agent, "execute", None)
        if not tool or not callable(execute):
            emit("replay_failed", tool=tool, reason="missing_execution_handler")
            return self._fallback_input(data)
        arguments = pending.get("arguments")
        if arguments is None:
            arguments = {"description": pending.get("task", "")}
        tool_registry = getattr(agent, "tools", {})
        tool_info = tool_registry.get(tool)
        if not isinstance(tool_info, dict):
            raise ValueError("pending tool is no longer registered")
        identity_fingerprint = str(pending.get("tool_identity_fingerprint") or "")
        identity_builder = getattr(agent, "_tool_identity_fingerprint", None)
        if not identity_fingerprint or not callable(identity_builder):
            raise ValueError("pending tool identity is missing or cannot be verified")
        if identity_builder(tool_info) != identity_fingerprint:
            raise ValueError("registered tool identity changed while pending")
        if str(tool_info.get("effect") or "unknown") != str(pending.get("effect") or "unknown"):
            raise ValueError("registered tool effect changed while pending")
        if str(tool_info.get("schema_version") or "1") != str(pending.get("tool_schema_version") or "1"):
            raise ValueError("registered tool schema changed while pending")
        builder = getattr(agent, "_build_operation", None)
        saved_operation = pending.get("operation")
        if saved_operation is not None and callable(builder):
            rebuilt_operation = builder(tool, arguments)
            if rebuilt_operation != saved_operation:
                raise ValueError("pending operation does not match registered tool definition")
        if approval_required:
            approvals = self.state.context.setdefault("operation_approvals", {})
            approvals[pending["pending_id"]] = {
                "run_id": self.state.context.get("run_id", ""),
                "session_id": self.session_id or "",
                "owner_id": self.state.context.get("owner_id", ""),
                "client_id": self.state.context.get("client_id", ""),
                "agent": agent_name,
                "pending_id": pending["pending_id"],
                "tool": tool,
                "tool_identity_fingerprint": identity_fingerprint,
                "arguments_fingerprint": self._canonical_fingerprint(arguments),
                "issued_at": time.time(),
                "expires_at": time.time() + 600,
                "consumed_at": time.time(),
                "consumed_for_execution": True,
            }
        context = self._replay_context(pending)
        try:
            self._validate_pending_identity(pending, context)
        except ValueError as error:
            self.state.status = RuntimeStatus.FAILED
            self.state.error_message = redact_persisted_text(str(error))
            return AgentResult(AgentStatus.FAILURE, None, self.state.error_message)
        if approval_required:
            context["_active_operation_approval"] = pending["pending_id"]
        recovery_pending = None
        if approval_required and tool_info.get("transport") in {"rest", "skill", "mcp"} and tool_info.get("effect") == "non_idempotent_write":
            if not callable(self._persist_callback):
                self.state.status = RuntimeStatus.FAILED
                self.state.error_message = "Unable to persist non-idempotent write recovery checkpoint"
                return AgentResult(AgentStatus.FAILURE, None, self.state.error_message)
            if not isinstance(saved_operation, dict):
                self.state.status = RuntimeStatus.FAILED
                self.state.error_message = "Non-idempotent operation cannot be checkpointed without an operation snapshot"
                return AgentResult(AgentStatus.FAILURE, None, self.state.error_message)
            now = time.time()
            correlation_id = str(uuid.uuid4())
            recovery_pending = {
                "pending_id": str(uuid.uuid4()),
                "run_id": self.state.context.get("run_id", ""),
                "session_id": self.state.context.get("session_id") or self.session_id or "",
                "owner_id": self.state.context.get("owner_id", ""),
                "client_id": self.state.context.get("client_id", ""),
                "kind": "write_outcome_confirmation",
                "action": "write_outcome_confirmation",
                "agent": agent_name,
                "tool": tool,
                "task": pending.get("task", ""),
                "arguments": arguments,
                "provider": tool_info.get("provider", ""),
                "effect": tool_info.get("effect"),
                "operation": saved_operation,
                "arguments_fingerprint": self._canonical_fingerprint(arguments),
                "tool_schema_version": tool_info.get("schema_version", "1"),
                "tool_identity_fingerprint": agent._tool_identity_fingerprint(tool_info),
                "request_correlation_id": correlation_id,
                "approval_pending_id": pending.get("pending_id"),
                "created_at": now,
                "expires_at": now + 600,
                "recovery_checkpoint": True,
            }
            self.state.context["pending_human_tool"] = recovery_pending
            self.state.status = RuntimeStatus.WAITING_HUMAN
            try:
                persisted = self._persist_callback()
            except Exception:
                persisted = False
            if not persisted:
                self.state.context.pop("pending_human_tool", None)
                self.state.status = RuntimeStatus.FAILED
                self.state.error_message = "Unable to persist non-idempotent write recovery checkpoint"
                return AgentResult(AgentStatus.FAILURE, None, self.state.error_message)
            self.state.context.pop("pending_human_tool", None)
            self.state.status = RuntimeStatus.RUNNING
            context["request_correlation_id"] = correlation_id
        task = {"tool_name": tool, "description": pending.get("task", ""), "arguments": arguments}
        private = self.state.private_contexts.setdefault(agent_name, {})
        if not isinstance(private, dict):
            private = dict(private)
            self.state.private_contexts[agent_name] = private
        checkpoint_callback = None
        if context.get("single_agent_run"):
            task_id = str(context.get("task_id") or "")
            task_epoch = context.get("task_epoch")
            if not task_id or isinstance(task_epoch, bool) or not isinstance(task_epoch, int) or task_epoch < 1:
                raise ValueError("Single-Agent replay task identity is invalid")
            owner_epoch = int(self.runtime_owner_epoch or 1)
            current_checkpoint = self.state.context.get("single_agent_checkpoint") or {}
            input_fingerprint = str(
                current_checkpoint.get("input_fingerprint")
                or arguments_fingerprint({"input": self.state.context.get("single_agent_current_input")})
            )

            async def checkpoint_callback(payload):
                normalized = dict(payload)
                normalized.setdefault("task_id", task_id)
                normalized.setdefault("task_epoch", task_epoch)
                normalized.setdefault("run_owner_epoch", owner_epoch)
                normalized.setdefault("agent_name", agent_name)
                private.pop("_agent_task_checkpoint", None)
                private["_agent_task_resume_checkpoint"] = normalized
                try:
                    await self._persist_single_agent_checkpoint(
                        agent_name,
                        task_id,
                        task_epoch,
                        input_fingerprint,
                        str(normalized.get("phase") or "agent_execution_started"),
                        checkpoint=normalized,
                    )
                finally:
                    private["_agent_task_checkpoint"] = checkpoint_callback
                return 1

            private["_agent_task_checkpoint"] = checkpoint_callback
        try:
            result = await execute(task, context, private, None)
        finally:
            if checkpoint_callback is not None:
                private.pop("_agent_task_checkpoint", None)
        self.state.context.pop("_active_operation_approval", None)
        if recovery_pending is not None:
            self.state.context.pop("pending_human_tool", None)
            self.state.status = RuntimeStatus.RUNNING
        approval_record = (self.state.context.get("operation_approvals") or {}).get(pending.get("pending_id"))
        if isinstance(approval_record, dict):
            approval_record.pop("consumed_for_execution", None)
        if result.private_data:
            self.state.private_contexts.setdefault(agent_name, {}).update(result.private_data)
        if result.status == AgentStatus.NEEDS_HUMAN:
            self.state.context["pending_human_tool"] = self._pending_payload(agent_name, result)
            self.state.status = RuntimeStatus.WAITING_HUMAN
        self.state.add_to_history(agent_name, result)
        if context.get("single_agent_run"):
            current_checkpoint = self.state.context.get("single_agent_checkpoint") or {}
            input_fingerprint = str(
                current_checkpoint.get("input_fingerprint")
                or arguments_fingerprint({"input": self.state.context.get("single_agent_current_input")})
            )
            await self._persist_single_agent_checkpoint(
                agent_name,
                str(context["task_id"]),
                int(context["task_epoch"]),
                input_fingerprint,
                "agent_result_completed",
                history_index=len(self.state.history) - 1,
                next_agent=result.next_agent,
                result_status=result.status.value,
            )
        event = "replay_succeeded" if result.status != AgentStatus.FAILURE else "replay_failed"
        emit(event, tool=tool, agent=agent_name, status=result.status.value)
        return self._after_replay(result, data, context)

    def _assert_authorized(self, pending: Dict[str, Any]) -> None:
        provider = str(pending.get("provider") or "")
        if not provider:
            raise ValueError("provider identity is missing; authorization resume is blocked")
        from infrastructure.mcp_transport.headers import AuthHeaders

        token_info = AuthHeaders(provider).token_info()
        status = str(token_info.get("status") or "missing")
        if status != "connected":
            raise ValueError(f"provider {provider} is not authorized: {status}")
        required_scopes = pending.get("scopes") or pending.get("scope") or []
        if isinstance(required_scopes, str):
            required_scopes = required_scopes.split()
        if not isinstance(required_scopes, (list, tuple, set)):
            raise ValueError("pending oauth scopes are invalid")
        granted_scopes = set(str(token_info.get("scope") or "").split())
        missing_scopes = {str(scope) for scope in required_scopes if str(scope)} - granted_scopes
        if missing_scopes:
            raise ValueError(f"provider {provider} is missing required scopes: {', '.join(sorted(missing_scopes))}")

    def _replay_context(self, pending: Dict[str, Any]) -> Dict[str, Any]:
        context = dict(self.state.context)
        arguments = pending.get("arguments")
        context["tool_arguments"] = arguments if arguments is not None else {"description": pending.get("task", "")}
        context["original_query"] = pending.get("original_query", "")
        context["approval_agent"] = pending.get("agent", "")
        if context.get("single_agent_run") and pending.get("task_id"):
            pending_agent = str(pending.get("agent") or "")
            if pending_agent:
                self.state.current_agent = pending_agent
            task_id = str(pending["task_id"])
            task_epoch = pending.get("task_epoch")
            pending_owner_epoch = pending.get("run_owner_epoch")
            if isinstance(task_epoch, bool) or not isinstance(task_epoch, int) or task_epoch < 1:
                raise ValueError("pending Single-Agent task epoch is invalid")
            if (
                pending_owner_epoch is not None
                and (
                    isinstance(pending_owner_epoch, bool)
                    or not isinstance(pending_owner_epoch, int)
                    or pending_owner_epoch > self.runtime_owner_epoch
                )
            ):
                raise ValueError("pending Single-Agent owner epoch is invalid")
            owner_epoch = int(self.runtime_owner_epoch or 1)
            replay_input = {
                "tool_name": str(pending.get("tool") or ""),
                "description": str(pending.get("task") or ""),
                "arguments": arguments if arguments is not None else {},
            }
            context.update({
                "task_id": task_id,
                "task_epoch": task_epoch,
                "run_owner_epoch": owner_epoch,
                "operation_id": pending.get("operation_id") or context.get("operation_id"),
                "single_agent_current_input": replay_input,
                "agent_fencing": {
                    "run_id": str(context.get("run_id") or ""),
                    "task_id": task_id,
                    "epoch": task_epoch,
                    "worker_id": self.runtime_owner_worker_id,
                    "run_owner_epoch": owner_epoch,
                },
            })
            self.state.context.update({
                "task_id": task_id,
                "task_epoch": task_epoch,
                "run_owner_epoch": owner_epoch,
                "single_agent_current_input": replay_input,
                "agent_fencing": context["agent_fencing"],
                "operation_id": context.get("operation_id"),
            })
        if pending.get("request_correlation_id"):
            context["request_correlation_id"] = pending["request_correlation_id"]
        return context

    def _after_replay(self, result, data: Any, replay_context: Optional[Dict[str, Any]] = None) -> Any:
        if replay_context is not None:
            for key in ("last_agent_type", "skills_used", "tool_arguments", "last_tool_result"):
                if key in replay_context:
                    self.state.context[key] = replay_context[key]
        if result.next_agent:
            self.state.current_agent = result.next_agent
        if result.status == AgentStatus.FAILURE:
            self.state.status = RuntimeStatus.FAILED
            self.state.error_message = redact_persisted_text(result.message or "")
        return result.data if result.data is not None else self._fallback_input(data)

    def _fallback_input(self, data: Any) -> Any:
        if data is not None:
            return data
        return self.state.history[-1]["data"] if self.state.history else None

    async def handle_client_result(
        self,
        result_data: Any,
        success: bool = True,
        error: str = "",
        execution_id: str = "",
        session_id: str = "",
    ) -> RuntimeState:
        pending = self.state.context.get("pending_client_execution", {})
        exec_id = str(execution_id or "")
        if not exec_id:
            raise ValueError("execution_id is required")
        if (
            str(pending.get("execution_id") or pending.get("pending_id") or "") != exec_id
            or pending.get("orchestration") is True
        ):
            orchestration_pending = await self._orchestration_pending_payload(exec_id, client=True)
            if orchestration_pending is not None:
                pending = orchestration_pending
            elif self.state.status in {RuntimeStatus.COMPLETED, RuntimeStatus.FAILED, RuntimeStatus.CANCELLED}:
                return self.state
        self._assert_client_session(session_id)
        if self._is_duplicate_client_result(exec_id, pending, success, result_data, error):
            return self.state
        self._validate_pending_identity(pending)
        self._assert_client_execution(exec_id, session_id, pending)
        if self.state.status != RuntimeStatus.WAITING_CLIENT and not (
            pending.get("orchestration") is True and self.state.status == RuntimeStatus.WAITING_HUMAN
        ):
            raise Exception("Agent is not waiting for client execution result")
        try:
            self._validate_client_result(pending, success, result_data, error)
        except RuntimeError as validation_error:
            if str(validation_error).startswith("client capability not allowed"):
                await self._cancel_revoked_client_pending(pending, exec_id)
                return self.state
            raise
        self._store_client_result(exec_id, result_data, success, error)
        if pending.get("orchestration") is True:
            if self._orchestration_resume is None:
                await self._restore_orchestration_resume(pending)
            self.state.status = RuntimeStatus.RUNNING
            result = await self._resume_orchestration_after_client(pending, success, result_data, error)
            self._save_current_state()
            return result
        from clients.agents.untrusted_context import UntrustedContextFormatter
        formatter = UntrustedContextFormatter()
        current_input = (
            formatter.format_data("client_execution", result_data)
            if success
            else formatter.format_data("client_execution_error", error)
        )
        self.state.status = RuntimeStatus.RUNNING
        await self._prepare_single_agent_pending_resume(current_input)
        result = await self._run_loop(current_input)
        self._save_current_state()
        return result

    def _client_result_fingerprint(self, success: bool, result_data: Any, error: str) -> str:
        import hashlib, json
        try:
            payload = json.dumps({"success": success, "data": result_data, "error": error}, sort_keys=True, default=str)
        except Exception:
            payload = repr({"success": success, "data": result_data, "error": error})
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _is_duplicate_client_result(self, exec_id: str, pending: Dict[str, Any], success: bool, result_data: Any, error: str) -> bool:
        decided = self.state.context.setdefault("decided_client_execution_ids", {})
        prev = decided.get(exec_id)
        if not prev:
            return False
        # if it's the current pending, don't treat as duplicate (should not happen normally)
        current = str(pending.get("execution_id") or pending.get("pending_id") or "")
        if current and exec_id == current:
            return False
        fp = self._client_result_fingerprint(success, result_data, error)
        if prev.get("fingerprint") and prev.get("fingerprint") != fp:
            raise ValueError("client execution result conflicts with previous submission")
        return True

    def _store_client_result(self, exec_id: str, result_data: Any, success: bool, error: str) -> None:
        decided = self.state.context.setdefault("decided_client_execution_ids", {})
        self.state.context["last_client_execution"] = {
            "success": success, "data": result_data, "error": error, "timestamp": time.time(), "execution_id": exec_id,
        }
        if exec_id:
            decided[exec_id] = {"success": success, "at": time.time(), "fingerprint": self._client_result_fingerprint(success, result_data, error)}
        self.state.context.pop("pending_client_execution", None)

    def _assert_client_session(self, session_id: str) -> None:
        if not session_id:
            raise ValueError("session_id is required")
        expected_session = str(self.session_id or "")
        if expected_session and session_id != expected_session:
            raise ValueError("session_id does not match runtime session")

    def _assert_client_execution(self, execution_id: str, session_id: str, pending: Dict[str, Any]) -> None:
        current = str(pending.get("execution_id") or pending.get("pending_id") or "")
        if not current:
            raise ValueError("no pending client execution")
        if execution_id != current:
            raise ValueError("execution_id does not match current pending client execution")
        pending_run = str(pending.get("run_id") or "")
        current_run = str(self.state.context.get("run_id") or "")
        if pending_run and current_run and pending_run != current_run:
            raise ValueError("pending client execution Run identity mismatch")
        pending_client = str(pending.get("client_id") or "")
        current_client = str(self.state.context.get("client_id") or "")
        if pending_client and current_client and pending_client != current_client:
            raise ValueError("pending client execution identity mismatch")
        pending_owner = str(pending.get("owner_id") or "")
        current_owner = str(self.state.context.get("owner_id") or "")
        if pending_owner and current_owner and pending_owner != current_owner:
            raise ValueError("pending client execution owner mismatch")
        expires_at = pending.get("expires_at")
        if expires_at is not None:
            try:
                expired = time.time() >= float(expires_at)
            except (TypeError, ValueError):
                raise ValueError("pending client execution expiry is invalid")
            if expired:
                raise ValueError("pending client execution expired")
        self._assert_client_session(session_id)

    def _validate_client_result(self, pending: Dict[str, Any], success: bool, result_data: Any, error: str) -> None:
        if not success and not str(error or "").strip():
            raise RuntimeError("error is required when client execution fails")
        required = str(pending.get("required_capability") or "")
        if required:
            allowed = set(str(x) for x in (self.state.context.get("client_capabilities") or []))
            if required not in allowed:
                raise RuntimeError(f"client capability not allowed for pending execution: {required}")
        if required == "shell" and success and not isinstance(result_data, dict):
            raise RuntimeError("shell execution result must be an object")
        if required == "filesystem" and success and result_data is None:
            raise RuntimeError("filesystem execution result must include data")
