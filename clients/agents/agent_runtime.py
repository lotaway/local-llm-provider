import logging
import inspect
import asyncio
import math
import os
import time
import uuid
from datetime import datetime, timezone
from typing import Dict, Any, List, Optional

from infrastructure.external_auth.audit import emit
from application.conversation.session_context import SessionContextService
from .agent_base import BaseAgent, AgentResult, AgentStatus
from .context_storage import ContextStorage
from domain.sensitive_data import (
    is_sensitive_key,
    redact_persisted_data,
    redact_persisted_text,
    redact_sensitive_text,
)
from .runtime_state import RuntimeState, RuntimeStatus

CLIENT_FORBIDDEN_CONTEXT_KEYS = frozenset({
    "operation_approvals",
    "_active_operation_approval",
    "_approved_tool_execution",
    "pending_human_tool",
    "pending_client_execution",
    "pending_tasks",
    "permission_grants",
    "tool_permissions",
    "authorization_context",
    "approval_token",
    "task_dag",
    "task_pending_records",
    "task_aggregation",
    "plan_version",
    "replan_history",
    "orchestration_attempted",
    "current_plan",
    "plan_history",
    "decided_pending_ids",
    "decided_client_execution_ids",
    "run_deadline_at",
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
        self._cancel_event = asyncio.Event()
        self.model_router = None
        from application.runtime.task_pending import TaskPendingRegistry
        self.task_pending_registry = TaskPendingRegistry()
        from application.runtime.task_observability import TaskObservability
        self.task_observability = TaskObservability()
        from application.runtime.tool_call_budget import RunToolCallBudget
        self.tool_call_budget = RunToolCallBudget()
        self.tool_call_budget.set_change_callback(self._persist_budget_usage)
        self._budget_restored_run_id = None
        self.task_scheduler = None
        self.task_dispatcher = None
        self.orchestrator = None
        self.orchestration_mode = "single_agent"
        self.skill_registry = None
        self._initialized = False
        self._run_prepared = False
        self._closed = False
        self.trace_collector = None
        self.human_callback = None
        self._persist_callback = None
        self._task_pending_restored_run_id = None


    def _persist_budget_usage(self):
        if self.llm_budget is not None:
            self.state.context["llm_budget_usage"] = self.llm_budget.usage_snapshot()
        if self.tool_call_budget is not None:
            self.state.context["tool_call_budget_usage"] = self.tool_call_budget.snapshot()
        if self.state.context.get("run_id") and self._run_prepared:
            self._save_current_state()

    def _restore_run_budgets(self):
        run_id = str(self.state.context.get("run_id") or "")
        if not run_id or self._budget_restored_run_id == run_id:
            return
        llm_usage = self.state.context.get("llm_budget_usage")
        tool_usage = self.state.context.get("tool_call_budget_usage")
        if self.llm_budget is not None and isinstance(llm_usage, dict):
            self.llm_budget.restore_usage(llm_usage)
        if self.tool_call_budget is not None and isinstance(tool_usage, dict):
            self.tool_call_budget.restore(tool_usage)
        self._budget_restored_run_id = run_id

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

    async def cancel(self):
        self._cancel_event.set()
        if self.state.status not in {RuntimeStatus.RUNNING, RuntimeStatus.WAITING_HUMAN, RuntimeStatus.WAITING_CLIENT}:
            return self.state
        run_id = str(self.state.context.get("run_id") or "")
        serialized = self.state.context.get("task_dag")
        if self.orchestrator is not None and run_id:
            dag = self.orchestrator.restore_dag(serialized) if isinstance(serialized, dict) else None
            execution = await self.orchestrator.cancel(run_id, dag)
            if execution is not None:
                self.state.context["task_dag"] = self._serialize_task_dag(execution.dag)
            self.state.context["task_pending_records"] = await self.task_pending_registry.snapshot_run(run_id)
        self.state.context.pop("pending_human_tool", None)
        self.state.context.pop("pending_client_execution", None)
        self.state.context.pop("pending_tasks", None)
        self.state.status = RuntimeStatus.CANCELLED
        if self.orchestrator is not None and run_id:
            self.state.context["orchestration_state"] = self.orchestrator.state_snapshot(run_id) or {}
        await self._emit_run_event(
            "run_cancelled",
            execution_mode="multi_agent" if isinstance(serialized, dict) else "single_agent",
        )
        self.state.error_message = ""
        self._save_current_state()
        return self.state

    def close(self) -> None:
        if self._closed:
            return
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

    async def aclose(self):
        if self._closed:
            return
        if self.state.status in {RuntimeStatus.RUNNING, RuntimeStatus.WAITING_HUMAN, RuntimeStatus.WAITING_CLIENT}:
            await self.cancel()
        registry = self.state.context.get("mcp_registry")
        try:
            if registry is not None:
                aclose = getattr(registry, "aclose", None)
                if callable(aclose):
                    await aclose()
                else:
                    close = getattr(registry, "close", None) or getattr(registry, "clear", None)
                    if callable(close):
                        await asyncio.to_thread(close)
                    else:
                        from utils.mcp_loader import stop_all
                        await asyncio.to_thread(stop_all, registry)
        except Exception:
            self.logger.error("Failed to close MCP runtime resources")
        try:
            if self.skill_registry is not None:
                await self.skill_registry.aclose()
        except Exception:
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
        context = self._preserved_context()
        self.state = RuntimeState(max_iterations=self.state.max_iterations)
        self.state.context.update(context)
        self._task_pending_restored_run_id = None
        self._initialized = False
        self._run_prepared = False

    def initialize_run(
        self, run_id: str, current_input: Any, start_agent: str = "qa",
        initial_context: Dict[str, Any] = None,
    ) -> None:
        self._cancel_event = asyncio.Event()
        if self._closed:
            raise RuntimeError("Runtime is closed")
        if not self._initialized:
            self.initialize()
        run_id = str(run_id or uuid.uuid4())
        context = self._validated_initial_context(initial_context)
        if self.llm_budget:
            self.llm_budget.reset()
        self.tool_call_budget.reset()
        self._task_pending_restored_run_id = None
        context["run_id"] = run_id
        context["execution_mode"] = self.orchestration_mode
        if start_agent == "planning" and self.orchestrator is None:
            start_agent = "qa"
            context["execution_mode"] = "single_agent_fallback"
            context.setdefault("orchestration_fallback_reason", "planner_unavailable")
        assembled = self._assemble_session_context(current_input, context)
        environment = {
            key: self.state.context[key]
            for key in RUNTIME_ENVIRONMENT_CONTEXT_KEYS
            if key in self.state.context
        }
        self.state.context.update(context)
        self.state.context.update(environment)
        self.state.context.update(self._validated_session_context(assembled))
        self.state.context.update(
            current_input=current_input,
            initial_input=current_input,
            original_query=current_input,
        )
        self.state.current_agent = start_agent
        self._run_prepared = True

    async def execute(
        self,
        initial_input: Any,
        start_agent: Optional[str] = None,
        stream_callback=None,
        initial_context: Dict[str, Any] = None,
    ) -> RuntimeState:
        if self._closed:
            raise RuntimeError("Runtime is closed")
        if not self._run_prepared:
            context = self._validated_context(initial_context)
            resolved_start_agent = start_agent or ("planning" if self.orchestrator is not None else "qa")
            self.initialize_run(str(context.get("run_id") or ""), initial_input, resolved_start_agent, context)
        elif self.state.context.get("initial_input") != initial_input:
            raise RuntimeError("Runtime was initialized for a different input")

        if self.task_dispatcher is not None:
            self.task_dispatcher.set_stream_callback(stream_callback)

        if self.trace_collector:
            self.trace_collector.start_workflow(self.session_id or "default", str(initial_input))

        if self.state.context.get("orchestration_fallback_reason") and self.orchestrator is None:
            await self._emit_run_event(
                "run_degraded",
                execution_mode="single_agent",
                reason_code=self.state.context["orchestration_fallback_reason"],
            )

        try:
            result = await self._run_loop(initial_input, stream_callback)
            self._save_current_state()
            return result
        finally:
            if self.task_dispatcher is not None:
                self.task_dispatcher.set_stream_callback(None)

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

    async def _run_loop(self, current_input: Any, stream_callback=None) -> RuntimeState:
        self._restore_run_budgets()
        while self.state.status == RuntimeStatus.RUNNING:
            if self.state.iteration_count >= self.state.max_iterations:
                self._handle_iteration_limit()
                break

            if (
                self.state.current_agent == "planning"
                and self.orchestrator is not None
                and not self.state.context.get("orchestration_attempted")
            ):
                self.state.context["orchestration_attempted"] = True
                self.state.iteration_count += 1
                current_input = await self._run_orchestration(current_input, stream_callback)
                if self.state.status != RuntimeStatus.RUNNING or current_input is None:
                    break
                continue

            self.state.iteration_count += 1
            agent = self.agents.get(self.state.current_agent)

            if not agent:
                self._handle_missing_agent(self.state.current_agent)
                break

            orchestration_state = self.state.context.get("orchestration_state") or {}
            if self.orchestrator is not None and orchestration_state.get("phase") == "single_agent_fallback":
                result = await self._run_with_deadline(
                    self._step_agent(agent, current_input, stream_callback)
                )
                if result is None:
                    break
            else:
                result = await self._step_agent(agent, current_input, stream_callback)
            current_input = await self._process_result(result)
            if self.orchestrator is not None:
                run_id = str(self.state.context.get("run_id") or "")
                orchestration_state = self.orchestrator.state_snapshot(run_id) if run_id else None
                if orchestration_state and orchestration_state.get("phase") == "single_agent_fallback":
                    if self.state.status == RuntimeStatus.COMPLETED:
                        self.orchestrator.mark_completed(run_id)
                        await self._emit_run_event("run_completed", execution_mode="single_agent")
                    elif self.state.status == RuntimeStatus.FAILED:
                        self.orchestrator.mark_failed(run_id, "single_agent_execution_failed")
                        await self._emit_run_event("run_failed", reason_code="single_agent_execution_failed")
                    elif self.state.status in {RuntimeStatus.WAITING_HUMAN, RuntimeStatus.WAITING_CLIENT}:
                        self.orchestrator.mark_single_agent_waiting(run_id)
                        await self._emit_run_event(
                            "run_waiting_human" if self.state.status == RuntimeStatus.WAITING_HUMAN else "run_waiting_client",
                            execution_mode="single_agent",
                        )
                    if self.orchestrator.state_snapshot(run_id):
                        self.state.context["orchestration_state"] = self.orchestrator.state_snapshot(run_id)

        return self.state

    def _ensure_run_deadline(self):
        deadline = self.state.context.get("run_deadline_at")
        if isinstance(deadline, (int, float)) and not isinstance(deadline, bool) and math.isfinite(deadline):
            return float(deadline)
        policy = self.state.context.get("planning_policy") or {}
        try:
            duration = float(policy.get("max_run_timeout_seconds", os.getenv("MAX_AGENT_RUN_TIMEOUT_SECONDS", 1800)))
        except (TypeError, ValueError):
            duration = 1800.0
        if not math.isfinite(duration) or not 1 <= duration <= 86400:
            duration = 1800.0
        deadline = time.time() + duration
        self.state.context["run_deadline_at"] = deadline
        return deadline

    async def _run_with_deadline(self, awaitable):
        remaining = self._ensure_run_deadline() - time.time()
        if remaining <= 0:
            await self._expire_run_deadline()
            return None
        try:
            async with asyncio.timeout(remaining):
                return await awaitable
        except TimeoutError:
            await self._expire_run_deadline()
            return None

    async def _expire_run_deadline(self):
        serialized = self.state.context.get("task_dag")
        if self.orchestrator is not None and isinstance(serialized, dict):
            try:
                dag = self.orchestrator.restore_dag(serialized)
                cancelled = await self.orchestrator.cancel(dag.run_id, dag)
                self.state.context["task_dag"] = self._serialize_task_dag(cancelled.dag)
            except Exception:
                self.logger.exception("Failed to cancel expired orchestration Run")
        self.state.status = RuntimeStatus.FAILED
        if self.orchestrator is not None:
            run_id = str(self.state.context.get("run_id") or "")
            if run_id:
                self.orchestrator.mark_failed(run_id, "run_deadline_exceeded")
                self.state.context["orchestration_state"] = self.orchestrator.state_snapshot(run_id) or {}
        await self._emit_run_event("run_failed", reason_code="run_deadline_exceeded")
        self.state.error_message = "RunDeadlineExceeded"
        self._save_current_state()

    async def _emit_run_event(self, event_type, **metadata):
        if self.task_observability is None:
            return
        run_id = str(self.state.context.get("run_id") or "")
        if run_id:
            await self.task_observability.emit_run_event(
                run_id,
                self.state.context.get("session_id") or self.session_id or "",
                event_type,
                **metadata,
            )

    def task_status_snapshot(self):
        dag = self.state.context.get("task_dag")
        if not isinstance(dag, dict):
            return None
        tasks = []
        for task in dag.get("tasks", []):
            if not isinstance(task, dict):
                continue
            tasks.append({
                "task_id": task.get("task_id"),
                "agent_name": task.get("agent_name"),
                "status": task.get("status"),
                "dependencies": list(task.get("dependencies") or []),
                "priority": task.get("priority", 0),
                "retry_count": task.get("retry_count", 0),
                "started_at": task.get("started_at"),
                "finished_at": task.get("finished_at"),
                "error_code": redact_persisted_text(task.get("error") or "") or None,
                "side_effect_state": task.get("side_effect_state", "none"),
            })
        aggregation = self.state.context.get("task_aggregation") or {}
        terminal_statuses = {"succeeded", "failed", "cancelled", "skipped"}
        completed_count = sum(1 for task in tasks if task["status"] in terminal_statuses)
        total_count = len(tasks)
        return {
            "run_id": dag.get("run_id"),
            "session_id": self.state.context.get("session_id") or self.session_id or "",
            "run_status": self.state.status.value,
            "execution_mode": self.state.context.get("execution_mode") or self.orchestration_mode,
            "orchestration_phase": (self.state.context.get("orchestration_state") or {}).get("phase"),
            "plan_version": self.state.context.get("plan_version"),
            "total_task_count": total_count,
            "completed_task_count": completed_count,
            "progress": completed_count / total_count if total_count else 0.0,
            "tasks": tasks,
            "aggregation": {
                "status": aggregation.get("status"),
                "failures": {
                    key: redact_persisted_text(str(value))
                    for key, value in (aggregation.get("failures") or {}).items()
                },
                "optional_failures": {
                    key: redact_persisted_text(str(value))
                    for key, value in (aggregation.get("optional_failures") or {}).items()
                },
                "retryable_task_ids": list(aggregation.get("retryable_task_ids") or []),
            },
        }

    async def _run_orchestration(self, current_input, stream_callback=None):
        original_query = self.state.context.get("original_query") or current_input
        dispatch_started = False
        try:
            from application.runtime.multi_agent_orchestrator import OrchestrationRequest
            request = OrchestrationRequest(
                run_id=str(self.state.context.get("run_id") or ""),
                session_id=str(self.state.context.get("session_id") or self.session_id or ""),
                original_query=original_query,
                context_snapshot=self.state.context.get("context_snapshot"),
                available_agents=self.orchestrator.available_agents,
                execution_policy=self.state.context.get("planning_policy") or {},
                llm_budget=self.llm_budget,
                cancel_event=self._cancel_event,
            )
            planned = await self._run_with_deadline(
                self.orchestrator.create_plan(request, stream_callback)
            )
            if planned is None:
                return None
            planner_result = planned.planner_result
            if planner_result is not None:
                self.state.add_to_history("planning", planner_result)
                self._notify_trace_collector("planning", original_query, planner_result)

            if planner_result is not None and planner_result.status == AgentStatus.NEEDS_HUMAN:
                data = planner_result.data if isinstance(planner_result.data, dict) else {}
                question = str(
                    data.get("question")
                    or data.get("clarification_question")
                    or planner_result.message
                    or "Please provide the missing information."
                )[:2048]
                pending_id = str(data.get("pending_id") or uuid.uuid4())
                self.state.context["execution_mode"] = "clarification"
                self.state.context["pending_human_tool"] = {
                    "pending_id": pending_id,
                    "execution_id": pending_id,
                    "run_id": self.state.context.get("run_id"),
                    "session_id": self.state.context.get("session_id") or self.session_id,
                    "owner_id": self.state.context.get("owner_id") or "",
                    "client_id": self.state.context.get("client_id") or "",
                    "agent": "planning",
                    "agent_name": "planning",
                    "kind": "clarification_required",
                    "action": "clarification_required",
                    "task": "planning",
                    "description": question,
                    "question": question,
                    "arguments": {},
                    "status": "pending",
                    "expires_at": time.time() + 600,
                    "resume_strategy": "resume_planning_with_clarification",
                }
                self.state.status = RuntimeStatus.WAITING_HUMAN
                self.state.current_agent = "planning"
                self.state.context["orchestration_state"] = self.orchestrator.state_snapshot(
                    str(self.state.context.get("run_id") or "")
                ) or {}
                await self._emit_run_event(
                    "run_waiting_human",
                    reason_code="clarification_required",
                    execution_mode="clarification",
                )
                return None

            if planned.final_answer:
                self.state.context["execution_mode"] = "single_agent"
                self.state.status = RuntimeStatus.COMPLETED
                self.state.final_result = planned.final_answer
                self.state.context["orchestration_state"] = self.orchestrator.state_snapshot(
                    str(self.state.context.get("run_id") or "")
                ) or {}
                await self._emit_run_event("run_completed", execution_mode="single_agent")
                if self.trace_collector:
                    self.trace_collector.persist_workflow(planned.final_answer)
                self._save_current_state()
                return None

            if planner_result is None or planner_result.status != AgentStatus.SUCCESS or planned.dag is None:
                message = getattr(planner_result, "message", "") or "PlanningFailed"
                if self._can_fallback_from_orchestration(message) and await self._activate_single_agent_fallback(
                    original_query,
                    "planner_unavailable",
                ):
                    return original_query
                self.state.status = RuntimeStatus.FAILED
                run_id = str(self.state.context.get("run_id") or "")
                if run_id:
                    self.orchestrator.mark_failed(run_id, "planning_failed")
                self.state.context["orchestration_state"] = self.orchestrator.state_snapshot(
                    run_id
                ) or {}
                await self._emit_run_event("run_failed", reason_code="planning_failed")
                self.state.error_message = redact_persisted_text(message)
                return None

            delegation = self.orchestrator.delegation_decision(planned.dag)
            self.state.context["delegation_decision"] = dict(delegation)
            if delegation["execution_mode"] == "single_agent":
                self.state.context["execution_mode"] = "single_agent_fallback"
                self.orchestrator.mark_single_agent_fallback(
                    planned.dag.run_id,
                    int((self.state.context.get("current_plan") or {}).get("version", 1)),
                )
                self.state.context["orchestration_state"] = self.orchestrator.state_snapshot(planned.dag.run_id)
                await self._emit_run_event(
                    "plan_created",
                    plan_version=self.state.context["plan_version"],
                    task_count=len(planned.dag.tasks),
                    execution_mode="single_agent",
                    reason_code=delegation["reason_code"],
                )
                self.state.current_agent = planned.dag.tasks[0].agent_name
                return dict(planned.dag.tasks[0].input)

            self.state.context["execution_mode"] = "multi_agent"
            self.state.context["task_dag"] = self._serialize_task_dag(planned.dag)
            self.state.context["plan_version"] = int((self.state.context.get("current_plan") or {}).get("version", 1))
            await self._emit_run_event(
                "plan_created",
                plan_version=self.state.context["plan_version"],
                task_count=len(planned.dag.tasks),
                execution_mode="multi_agent",
                reason_code=delegation["reason_code"],
            )
            previous_replan_count = len(self.state.context.get("replan_history") or [])
            dispatch_started = True
            result = await self._run_with_deadline(
                self.orchestrator.execute(
                    planned.dag,
                    finalizer=lambda report: self._finalize_task_outputs(report, stream_callback),
                    plan_version=self.state.context["plan_version"],
                )
            )
            if result is None:
                return None
            self.state.context["task_dag"] = self._serialize_task_dag(result.execution.dag)
            self.state.context["orchestration_state"] = self.orchestrator.state_snapshot(
                str(self.state.context.get("run_id") or "")
            ) or {}
            self.state.context["plan_version"] = result.aggregation.plan_version
            self.state.context["replan_history"] = list(result.replan_history)
        self.state.context["replan_count"] = int(
            (self.state.context.get("orchestration_state") or {}).get("replan_count", 0)
        )
            self.state.context["replan_count"] = int(
                (self.state.context.get("orchestration_state") or {}).get("replan_count", 0)
            )
            for revision in result.replan_history[previous_replan_count:]:
                await self._emit_run_event(
                    "plan_revised",
                    plan_version=revision["to_plan_version"],
                    replan_count=len(result.replan_history),
                )
            self.state.context["task_aggregation"] = {
                "status": result.aggregation.status,
                "failures": dict(result.aggregation.failures),
                "optional_failures": dict(result.aggregation.optional_failures),
                "retryable_task_ids": list(result.aggregation.retryable_task_ids),
                "plan_version": result.aggregation.plan_version,
            }

            if result.final_result is not None:
                self.state.status = RuntimeStatus.COMPLETED
                self.state.final_result = result.final_result.final_answer
                self.state.context["orchestration_state"] = self.orchestrator.state_snapshot(
                    str(self.state.context.get("run_id") or "")
                ) or {}
                await self._emit_run_event("run_completed", execution_mode="multi_agent")
                self.state.add_to_history(
                    "task_aggregator",
                    AgentResult(AgentStatus.COMPLETE, result.final_result.final_answer, "Multi-agent task graph completed"),
                )
                if self.trace_collector:
                    self.trace_collector.persist_workflow(result.final_result.final_answer)
                return None

            if result.execution.waiting_task_ids:
                await self._emit_run_event(
                    "run_waiting",
                    pending_count=len(result.execution.waiting_task_ids),
                    execution_mode="multi_agent",
                )
                await self._project_task_pending()
                return None

            self.state.status = RuntimeStatus.FAILED
            await self._emit_run_event("run_failed", reason_code="task_aggregation_incomplete")
            self.state.error_message = redact_persisted_text(
                "; ".join(f"{task_id}:{reason}" for task_id, reason in result.aggregation.failures.items())
                or "MultiAgentExecutionIncomplete"
            )
            return None
        except asyncio.CancelledError:
            run_id = str(self.state.context.get("run_id") or "")
            if run_id:
                await self.orchestrator.cancel(run_id)
                self.state.context["orchestration_state"] = self.orchestrator.state_snapshot(run_id) or {}
            raise
        except Exception as error:
            if not dispatch_started and self._can_fallback_from_orchestration(str(error), error):
                if await self._activate_single_agent_fallback(
                    original_query,
                    "orchestration_initialization_failed",
                ):
                    return original_query
            self.state.status = RuntimeStatus.FAILED
            run_id = str(self.state.context.get("run_id") or "")
            if self.orchestrator is not None and run_id:
                try:
                    self.orchestrator.mark_failed(run_id, "orchestration_error")
                    self.state.context["orchestration_state"] = self.orchestrator.state_snapshot(run_id) or {}
                except ValueError:
                    pass
            await self._emit_run_event("run_failed", reason_code="orchestration_error")
            self.state.error_message = redact_persisted_text(f"MultiAgentOrchestrationError: {type(error).__name__}")
            self.logger.exception("Multi-agent orchestration failed")
            return None

    @staticmethod
    def _can_fallback_from_orchestration(reason, error=None):
        if os.getenv("AGENT_ORCHESTRATION_FALLBACK_ENABLED", "true").strip().lower() not in {
            "1", "true", "yes", "on"
        }:
            return False
        if isinstance(error, (PermissionError, ValueError, TypeError)):
            return False
        lowered = str(reason).lower()
        blocked = (
            "invalidplan",
            "planvalidation",
            "schema",
            "allowlist",
            "not allowed",
            "permission",
            "authorization",
            "capability",
            "dependency",
            "cycle",
            "outside the run delegation",
            "unregistered agent",
        )
        if any(value in lowered for value in blocked):
            return False
        return str(reason).startswith("PlanningError:") or error is not None

    async def _activate_single_agent_fallback(self, original_query, reason_code):
        run_id = str(self.state.context.get("run_id") or "")
        if self.orchestrator is None or not run_id or "qa" not in self.agents:
            return False
        self.state.status = RuntimeStatus.RUNNING
        self.state.current_agent = "qa"
        self.state.context["execution_mode"] = "single_agent_fallback"
        self.state.context["orchestration_fallback_reason"] = reason_code
        self.orchestrator.mark_single_agent_fallback(
            run_id,
            int(self.state.context.get("plan_version") or 1),
        )
        self.state.context["orchestration_state"] = self.orchestrator.state_snapshot(run_id) or {}
        await self._emit_run_event(
            "run_degraded",
            execution_mode="single_agent",
            reason_code=reason_code,
        )
        return True

    async def _finalize_task_outputs(self, report, stream_callback=None):
        agent = self.agents.get("task_llm")
        if agent is None:
            raise RuntimeError("final synthesis Agent is not registered")
        verification_agent = self.agents.get("verification")
        private_context = self.state.private_contexts.setdefault("task_llm", {})
        verification_private = self.state.private_contexts.setdefault("verification", {})
        feedback = None
        for attempt in range(2):
            task_input = {
                "description": "Synthesize the validated task outputs into one final answer",
                "task_results": dict(report.outputs),
                "optional_task_failures": dict(report.optional_failures),
            }
            context = {
                "run_id": self.state.context.get("run_id"),
                "session_id": self.state.context.get("session_id") or self.session_id,
                "original_query": self.state.context.get("original_query"),
                "current_task": task_input,
                "aggregated_task_outputs": dict(report.outputs),
                "optional_task_failures": dict(report.optional_failures),
                "conversation_history": self.state.context.get("conversation_history", []),
                "session_summary": self.state.context.get("session_summary"),
                "relevant_memories": self.state.context.get("relevant_memories", []),
                "context_snapshot": self.state.context.get("context_snapshot"),
                "_tool_call_budget": self.tool_call_budget,
            }
            if feedback:
                context["verification_feedback"] = feedback
            buffered_chunks = []

            async def buffer_chunk(chunk):
                buffered_chunks.append(chunk)

            async def forward_chunk(chunk):
                delivered = stream_callback(chunk)
                if inspect.isawaitable(delivered):
                    await delivered

            final_stream_callback = (
                buffer_chunk
                if verification_agent is not None and callable(stream_callback)
                else forward_chunk if callable(stream_callback) else None
            )
            from application.runtime.task_observability import TASK_TRACE_CONTEXT
            trace_token = TASK_TRACE_CONTEXT.set({
                "run_id": context.get("run_id"),
                "task_id": None,
                "session_id": context.get("session_id") or "",
                "agent_name": "task_llm",
            })
            try:
                result = await agent.execute(task_input, context, private_context, final_stream_callback)
            finally:
                TASK_TRACE_CONTEXT.reset(trace_token)
            if result.private_data:
                private_context.update(result.private_data)
            if result.status not in {AgentStatus.SUCCESS, AgentStatus.COMPLETE}:
                feedback = result.message or "final_synthesis_failed"
                continue
            if not isinstance(result.data, str) or not result.data.strip():
                feedback = "final_synthesis_returned_empty_answer"
                continue
            if verification_agent is not None and self.orchestrator is not None:
                self.orchestrator.mark_verifying(str(self.state.context.get("run_id") or ""))
                self.state.context["orchestration_state"] = self.orchestrator.state_snapshot(
                    str(self.state.context.get("run_id") or "")
                ) or {}
            if verification_agent is None:
                self.state.private_contexts["task_llm"] = private_context
                self.state.add_to_history("task_llm", result)
                self._notify_trace_collector("task_llm", task_input, result)
                return result.data

            verification_context = {
                "run_id": context["run_id"],
                "session_id": context["session_id"],
                "original_query": context["original_query"],
                "current_task": {
                    "description": "Verify the synthesized answer against the required task outputs",
                    "task_results": dict(report.outputs),
                },
                "aggregated_task_outputs": dict(report.outputs),
                "optional_task_failures": dict(report.optional_failures),
                "_tool_call_budget": self.tool_call_budget,
            }
            verification_token = TASK_TRACE_CONTEXT.set({
                "run_id": context.get("run_id"),
                "task_id": None,
                "session_id": context.get("session_id") or "",
                "agent_name": "verification",
            })
            try:
                verification = await verification_agent.execute(
                    result.data,
                    verification_context,
                    verification_private,
                    None,
                )
            finally:
                TASK_TRACE_CONTEXT.reset(verification_token)
            if verification.private_data:
                verification_private.update(verification.private_data)
            if verification.status == AgentStatus.SUCCESS and verification.message == "Verified":
                checks = verification_context.get("verifications") or []
                self.state.context["task_verification"] = dict(checks[-1]) if checks else {"is_valid": True}
                self.state.private_contexts["task_llm"] = private_context
                self.state.private_contexts["verification"] = verification_private
                self.state.add_to_history("task_llm", result)
                self._notify_trace_collector("task_llm", task_input, result)
                self._notify_trace_collector("verification", verification_context["current_task"], verification)
                if verification_agent is not None and callable(stream_callback):
                    for chunk in buffered_chunks:
                        delivered = stream_callback(chunk)
                        if inspect.isawaitable(delivered):
                            await delivered
                self.state.final_result = result.data
                self._save_current_state()
                return result.data
            feedback = verification.message or "final_answer_verification_failed"
        raise RuntimeError("final answer verification failed after the allowed retry")

    @staticmethod
    def _serialize_task_dag(dag):
        return {
            "run_id": dag.run_id,
            "tasks": [
                {
                    "task_id": task.task_id,
                    "run_id": task.run_id,
                    "agent_name": task.agent_name,
                    "input": dict(task.input),
                    "dependencies": list(task.dependencies),
                    "status": task.status.value,
                    "result_ref": task.result_ref,
                    "error": task.error,
                    "retry_count": task.retry_count,
                    "priority": task.priority,
                    "timeout_seconds": task.timeout_seconds,
                    "retry_policy": {
                        "max_attempts": task.retry_policy.max_attempts,
                        "backoff_seconds": task.retry_policy.backoff_seconds,
                        "max_backoff_seconds": task.retry_policy.max_backoff_seconds,
                    },
                    "resource_tags": list(task.resource_tags),
                    "input_schema": dict(task.input_schema),
                    "output_schema": dict(task.output_schema),
                    "model_id": task.model_id,
                    "pending_id": task.pending_id,
                    "execution_subject": task.execution_subject,
                    "pending_kind": task.pending_kind,
                    "pending_payload": dict(task.pending_payload) if task.pending_payload is not None else None,
                    "expires_at": task.expires_at,
                    "side_effect_state": task.side_effect_state,
                    "created_at": task.created_at.isoformat(),
                    "started_at": task.started_at.isoformat() if task.started_at else None,
                    "finished_at": task.finished_at.isoformat() if task.finished_at else None,
                    "required": task.required,
                }
                for task in dag.tasks
            ],
        }

    async def _step_agent(self, agent, current_input, stream_callback) -> AgentResult:
        private = self.state.private_contexts.get(agent.name, {})
        context = self.state.context
        had_budget = "_tool_call_budget" in context
        previous_budget = context.get("_tool_call_budget")
        if self.tool_call_budget is not None:
            context["_tool_call_budget"] = self.tool_call_budget
        try:
            result = await agent.execute(
                current_input, context, private, stream_callback
            )
        finally:
            if self.tool_call_budget is not None:
                if had_budget:
                    context["_tool_call_budget"] = previous_budget
                else:
                    context.pop("_tool_call_budget", None)

        if result.private_data:
            self.state.private_contexts.setdefault(agent.name, {}).update(result.private_data)

        if result.status == AgentStatus.NEEDS_HUMAN:
            self.state.context["pending_human_tool"] = self._pending_payload(agent.name, result)
        if result.status == AgentStatus.NEEDS_CLIENT_EXECUTION:
            self.state.context["pending_client_execution"] = self._client_pending_payload(agent.name, result)
        self.state.add_to_history(agent.name, result)
        self._notify_trace_collector(agent.name, current_input, result)
        return result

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
        for key in ("action", "provider", "resource_metadata", "safety", "scope", "scopes", "authorize_url", "state", "redirect_uri", "effect", "operation", "arguments_fingerprint", "tool_schema_version", "tool_identity_fingerprint", "expires_at", "request_correlation_id"):
            if key in data and data.get(key) not in (None, ""):
                payload[key] = data[key]
        agent = self.agents.get(name)
        registered_tools = getattr(agent, "tools", {})
        tool_info = registered_tools.get(payload["tool"]) if isinstance(registered_tools, dict) else None
        identity_builder = getattr(agent, "_tool_identity_fingerprint", None)
        if isinstance(tool_info, dict) and callable(identity_builder):
            payload["tool_identity_fingerprint"] = identity_builder(tool_info)
            payload.setdefault("tool_schema_version", str(tool_info.get("schema_version") or "1"))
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

    def _resume_single_agent_fallback_phase(self):
        if self.state.context.get("execution_mode") != "single_agent_fallback" or self.orchestrator is None:
            return
        run_id = str(self.state.context.get("run_id") or "")
        if run_id:
            self.orchestrator.resume_single_agent_fallback(run_id)
            self.state.context["orchestration_state"] = self.orchestrator.state_snapshot(run_id) or {}

    async def _process_result(self, result: AgentResult) -> Any:
        if self.state.context.get("execution_mode") == "single_agent_fallback" and self.orchestrator is not None:
            run_id = str(self.state.context.get("run_id") or "")
            if run_id:
                if result.status == AgentStatus.COMPLETE:
                    self.orchestrator.complete_single_agent_fallback(run_id)
                elif result.status in {AgentStatus.NEEDS_HUMAN, AgentStatus.NEEDS_CLIENT_EXECUTION}:
                    self.orchestrator.mark_single_agent_waiting(run_id)
                elif result.status == AgentStatus.FAILURE:
                    self.orchestrator.fail_single_agent_fallback(run_id)
                self.state.context["orchestration_state"] = self.orchestrator.state_snapshot(run_id) or {}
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
        if self.state.context.get("execution_mode") == "single_agent_fallback":
            self.state.current_agent = result.next_agent or self.state.current_agent
        else:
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
        if self.state.context.get("execution_mode") == "single_agent_fallback" and self.orchestrator is not None:
            run_id = str(self.state.context.get("run_id") or "")
            if run_id:
                self.orchestrator.fail_single_agent_fallback(run_id, "iteration_limit_reached")
                self.state.context["orchestration_state"] = self.orchestrator.state_snapshot(run_id) or {}

    def _handle_missing_agent(self, name):
        self.state.status = RuntimeStatus.FAILED
        self.state.error_message = f"AgentNotFound: {name}"
        if self.state.context.get("execution_mode") == "single_agent_fallback" and self.orchestrator is not None:
            run_id = str(self.state.context.get("run_id") or "")
            if run_id:
                self.orchestrator.fail_single_agent_fallback(run_id, "agent_not_registered")
                self.state.context["orchestration_state"] = self.orchestrator.state_snapshot(run_id) or {}

    def _save_current_state(self):
        if not self.context_storage:
            if callable(self._persist_callback):
                return self._persist_callback() is not False
            return False
        run_id = str(self.state.context.get("run_id") or "")
        if not run_id:
            return False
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
            saved = bool(self.context_storage.save(run_id, data))
            if saved and callable(self._persist_callback):
                persisted = self._persist_callback()
                if persisted is False:
                    return False
            return saved
        except Exception:
            self.logger.error("Failed to save runtime state")
            return False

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

    ALLOWED_DECISIONS = {"approve", "reject", "authorization_completed", "cancel", "mark_completed", "confirm_retry", "answer", "clarify"}
    PENDING_DECISIONS = {
        "mcp_auth_required": {"authorization_completed", "reject", "cancel"},
        "operation_approval": {"approve", "reject", "cancel"},
        "tool_approval": {"approve", "reject", "cancel"},
        "write_outcome_confirmation": {"mark_completed", "confirm_retry", "cancel"},
        "clarification_required": {"answer", "clarify", "approve", "reject", "cancel"},
    }

    async def handle_decision(
        self, approved: bool = False, feedback: str = "", data: Any = None,
        decision: str = "", pending_id: str = "", decision_id: str = "",
    ) -> RuntimeState:
        self._restore_run_budgets()
        pending = self.state.context.get("pending_human_tool", {})
        action = self._normalize_decision(decision, approved)
        if self.state.context.get("task_dag"):
            if self.orchestrator is None:
                raise RuntimeError("orchestration recovery is unavailable for this Run")
            await self._restore_task_pending_registry()
            from application.runtime.task_pending import TaskPendingNotFoundError
            if self.state.status in {RuntimeStatus.FAILED, RuntimeStatus.COMPLETED, RuntimeStatus.CANCELLED}:
                self._save_current_state()
                return self.state
            if not pending_id:
                candidates = [
                    item for item in self.state.context.get("pending_tasks", [])
                    if isinstance(item, dict) and item.get("kind") != "client_execution_required"
                ]
                if len(candidates) == 1:
                    pending_id = str(candidates[0].get("pending_id") or "")
                elif not candidates and self.state.context.get("pending_human_tool"):
                    pending_id = str(self.state.context["pending_human_tool"].get("pending_id") or "")
                else:
                    raise ValueError("pending_id is required when multiple tasks are waiting")
            try:
                task_pending = await self.task_pending_registry.get(pending_id)
            except TaskPendingNotFoundError as error:
                self.state.status = RuntimeStatus.FAILED
                self.state.error_message = "TaskPendingRecordUnavailable"
                self._save_current_state()
                raise ValueError("task pending record is unavailable; refusing legacy replay") from error
            if task_pending.kind == "client_execution_required":
                raise ValueError("client execution pending requires a client result")
            return await self._handle_orchestrated_decision(
                task_pending, action, feedback, data, decision_id
            )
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
        if pending.get("kind") == "clarification_required":
            if self.orchestrator is None:
                raise RuntimeError("Planner is unavailable for clarification resume")
            run_id = str(self.state.context.get("run_id") or "")
            self.orchestrator.restore_state(self.state.context.get("orchestration_state"))
            if action in {"reject", "cancel"}:
                self._record_decision(pending, action, feedback, data)
                self.state.context.pop("pending_human_tool", None)
                await self.orchestrator.cancel(run_id)
                self.state.context["orchestration_state"] = self.orchestrator.state_snapshot(run_id) or {}
                self.state.status = RuntimeStatus.CANCELLED
                await self._emit_run_event("run_cancelled", reason_code="clarification_declined")
                self._save_current_state()
                return self.state
            answer = feedback
            if isinstance(data, dict):
                answer = answer or data.get("answer") or data.get("response") or data.get("clarification")
            elif isinstance(data, str):
                answer = answer or data
            answer = str(answer or "").strip()
            if not answer:
                raise ValueError("a clarification answer is required")
            self._record_decision(pending, action, feedback, data)
            self.state.context.pop("pending_human_tool", None)
            original_query = str(self.state.context.get("original_query") or "")
            self.state.context["original_query"] = f"{original_query}\n\nUser clarification: {answer}"
            self.state.status = RuntimeStatus.RUNNING
            self.state.context["orchestration_attempted"] = False
            await self._run_loop(self.state.context["original_query"])
            self._save_current_state()
            return self.state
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
        if self.orchestrator is not None and self.state.context.get("execution_mode") == "single_agent_fallback":
            current_input = await self._run_with_deadline(
                self._resolve_decision(action, pending, feedback, data)
            )
            if self.state.status == RuntimeStatus.FAILED:
                return self.state
        else:
            current_input = await self._resolve_decision(action, pending, feedback, data)
        if self.state.status not in {RuntimeStatus.FAILED, RuntimeStatus.WAITING_HUMAN}:
            self.state.status = RuntimeStatus.RUNNING
        if self.state.status == RuntimeStatus.RUNNING:
            self._resume_single_agent_fallback_phase()
            result = await self._run_loop(current_input)
        else:
            result = self.state
        self._save_current_state()
        return result

    async def _resume_task_pending(self, task, pending, decision, result):
        payload = dict(pending.payload)
        self.state.context["pending_human_tool"] = payload
        if decision == "confirm_retry":
            retry_pending = dict(payload)
            retry_pending["pending_id"] = str(uuid.uuid4())
            retry_pending["kind"] = "operation_approval"
            retry_pending["action"] = "operation_approval"
            retry_pending["status"] = "pending"
            approval = self._create_operation_approval(retry_pending)
            return self.task_dispatcher._pending_outcome(
                task,
                AgentResult(AgentStatus.NEEDS_HUMAN, approval, "Operation retry requires approval"),
                False,
            )
        if decision == "mark_completed":
            result_value = "The user confirmed that the operation completed."
            return self.task_dispatcher._outcome(
                task,
                AgentResult(AgentStatus.SUCCESS, result_value, "Operation completion confirmed"),
            )
        approval_required = decision in {"approve"}
        resumed = await self._execute_pending(payload, result, approval_required=approval_required)
        next_pending = self.state.context.get("pending_human_tool")
        if isinstance(next_pending, dict) and next_pending.get("pending_id") != payload.get("pending_id"):
            return self.task_dispatcher._pending_outcome(
                task,
                AgentResult(AgentStatus.NEEDS_HUMAN, next_pending, "Additional approval is required"),
                False,
            )
        if isinstance(resumed, dict) and resumed.get("kind"):
            return self.task_dispatcher._pending_outcome(
                task,
                AgentResult(AgentStatus.NEEDS_HUMAN, resumed, "Additional approval is required"),
                False,
            )
        if isinstance(resumed, AgentResult):
            if resumed.status == AgentStatus.NEEDS_HUMAN:
                return self.task_dispatcher._outcome(task, resumed)
            return self.task_dispatcher._outcome(task, resumed)
        if self.state.status == RuntimeStatus.FAILED:
            return self.task_dispatcher._outcome(
                task,
                AgentResult(AgentStatus.FAILURE, None, self.state.error_message or "Pending task execution failed"),
            )
        return self.task_dispatcher._outcome(
            task,
            AgentResult(AgentStatus.SUCCESS, resumed, "Pending task resumed"),
        )

    async def _handle_orchestrated_decision(self, record, action, feedback, data, decision_id):
        if action not in self.ALLOWED_DECISIONS:
            raise ValueError(f"invalid decision: {action}")
        pending = self._task_pending_payload(record)
        self._validate_pending_identity(pending)
        if record.expires_at <= time.time():
            raise ValueError("pending has expired")
        self._validate_pending_decision(pending, action)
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
        dag = self.orchestrator.restore_dag(self.state.context["task_dag"])
        result = await self._run_with_deadline(
            self.orchestrator.resume_pending(
                dag,
                record.pending_id,
                record.execution_subject,
                action,
                decision_id or f"{record.pending_id}:{action}",
                {"feedback": feedback, "data": data},
                finalizer=lambda report: self._finalize_task_outputs(report),
                plan_version=int(self.state.context.get("plan_version") or 1),
                replan_count=int(
                    self.state.context.get("replan_count")
                    or (self.state.context.get("orchestration_state") or {}).get("replan_count", 0)
                ),
            )
        )
        if result is None:
            return self.state
        await self._apply_orchestration_result(result)
        self._save_current_state()
        return self.state

    async def _handle_orchestrated_client_result(self, record, result_data, success, error, session_id):
        pending = self._task_pending_payload(record)
        self._validate_pending_identity(pending)
        self._assert_client_execution(record.execution_id, session_id, pending)
        self._validate_client_result(pending, success, result_data, error)
        dag = self.orchestrator.restore_dag(self.state.context["task_dag"])
        result = await self._run_with_deadline(
            self.orchestrator.resume_pending(
                dag,
                record.pending_id,
                record.execution_subject,
                "client_result",
                f"{record.execution_id}:client_result",
                {"success": success, "data": result_data, "error": error},
                finalizer=lambda report: self._finalize_task_outputs(report),
                plan_version=int(self.state.context.get("plan_version") or 1),
            )
        )
        if result is None:
            return self.state
        self._apply_client_result_record(record.execution_id, success, result_data, error)
        await self._apply_orchestration_result(result)
        self._save_current_state()
        return self.state

    def _apply_client_result_record(self, execution_id, success, result_data, error):
        decided = self.state.context.setdefault("decided_client_execution_ids", {})
        decided[execution_id] = {
            "success": success,
            "at": time.time(),
            "fingerprint": self._client_result_fingerprint(success, result_data, error),
        }

    async def _apply_orchestration_result(self, result):
        previous_replan_count = len(self.state.context.get("replan_history") or [])
        self.state.context["task_dag"] = self._serialize_task_dag(result.execution.dag)
        self.state.context["plan_version"] = result.aggregation.plan_version
        self.state.context["replan_history"] = list(result.replan_history)
        self.state.context["orchestration_state"] = self.orchestrator.state_snapshot(
            str(self.state.context.get("run_id") or "")
        ) or {}
        for revision in result.replan_history[previous_replan_count:]:
            await self._emit_run_event(
                "plan_revised",
                plan_version=revision["to_plan_version"],
                replan_count=len(result.replan_history),
            )
        self.state.context["task_aggregation"] = {
            "status": result.aggregation.status,
            "failures": dict(result.aggregation.failures),
            "optional_failures": dict(result.aggregation.optional_failures),
            "retryable_task_ids": list(result.aggregation.retryable_task_ids),
            "plan_version": result.aggregation.plan_version,
        }
        if result.final_result is not None:
            self.state.status = RuntimeStatus.COMPLETED
            self.state.final_result = result.final_result.final_answer
            self.state.context.pop("pending_human_tool", None)
            self.state.context.pop("pending_client_execution", None)
            self.state.context.pop("pending_tasks", None)
            self.state.add_to_history(
                "task_aggregator",
                AgentResult(AgentStatus.COMPLETE, result.final_result.final_answer, "Multi-agent task graph completed"),
            )
            if self.trace_collector:
                self.trace_collector.persist_workflow(result.final_result.final_answer)
            await self._emit_run_event("run_completed", execution_mode="multi_agent")
            return
        if result.execution.waiting_task_ids:
            await self._project_task_pending()
            await self._emit_run_event(
                "run_waiting",
                pending_count=len(result.execution.waiting_task_ids),
                execution_mode="multi_agent",
            )
            return
        self.state.status = RuntimeStatus.FAILED
        await self._emit_run_event("run_failed", reason_code="task_aggregation_incomplete")
        self.state.error_message = redact_persisted_text(
            "; ".join(f"{task_id}:{reason}" for task_id, reason in result.aggregation.failures.items())
            or "MultiAgentExecutionIncomplete"
        )

    async def _persist_task_dag(self, dag):
        self.state.context["task_dag"] = self._serialize_task_dag(dag)
        run_id = str(self.state.context.get("run_id") or "")
        if run_id:
            self.state.context["task_pending_records"] = await self.task_pending_registry.snapshot_run(run_id)
        orchestration_state = self.orchestrator.state_snapshot(run_id) if self.orchestrator and run_id else None
        if orchestration_state is not None:
            self.state.context["orchestration_state"] = orchestration_state
        await self._project_task_pending()
        if (self.context_storage is not None or callable(self._persist_callback)) and not self._save_current_state():
            raise RuntimeError("failed to persist orchestration checkpoint")

    async def _persist_task_pending_records(self, run_id):
        if not isinstance(run_id, str) or not run_id:
            return False
        self.state.context["task_pending_records"] = await self.task_pending_registry.snapshot_run(run_id)
        if self.context_storage is None and self._persist_callback is None:
            return True
        return self._save_current_state()

    async def _restore_task_pending_registry(self):
        run_id = str(self.state.context.get("run_id") or "")
        if not run_id or self._task_pending_restored_run_id == run_id:
            return
        snapshot = self.state.context.get("task_pending_records") or []
        records = await self.task_pending_registry.restore_run(run_id, snapshot)
        self._task_pending_restored_run_id = run_id
        serialized = self.state.context.get("task_dag")
        if not isinstance(serialized, dict) or self.orchestrator is None:
            if any(record.status in {"pending", "expired", "claimed"} for record in records):
                await self.task_pending_registry.cancel_run(run_id)
                self.state.context.pop("pending_human_tool", None)
                self.state.context.pop("pending_client_execution", None)
                self.state.context.pop("pending_tasks", None)
                self.state.context["task_pending_records"] = await self.task_pending_registry.snapshot_run(run_id)
                self.state.status = RuntimeStatus.FAILED
                self.state.error_message = "TaskDagRecoveryUnavailable"
                await self._emit_run_event("run_failed", reason_code="task_dag_recovery_unavailable")
                self._save_current_state()
            return
        self.orchestrator.restore_state(self.state.context.get("orchestration_state"))
        self.orchestrator.bind_cancel_event(run_id, self._cancel_event)
        from dataclasses import replace
        from domain.runtime.task_dag import AgentTaskDAG, AgentTaskStatus

        dag = self.orchestrator.restore_dag(serialized)
        states = dict(dag.task_map)
        records_by_id = {record.pending_id: record for record in records}
        active_records_by_task = {}
        latest_records_by_task = {}
        inconsistent = False
        for record in records:
            previous = latest_records_by_task.get(record.task_id)
            if previous is None or record.created_at >= previous.created_at:
                latest_records_by_task[record.task_id] = record
            if record.status in {"pending", "claimed"}:
                if record.task_id in active_records_by_task:
                    inconsistent = True
                    break
                active_records_by_task[record.task_id] = record
        now = datetime.now(timezone.utc)
        action_pending_kinds = {
            "operation_approval",
            "tool_approval",
            "client_execution_required",
            "mcp_auth_required",
            "write_outcome_confirmation",
        }
        for task in dag.tasks:
            waiting = task.status in {AgentTaskStatus.WAITING_HUMAN, AgentTaskStatus.WAITING_CLIENT}
            record = records_by_id.get(task.pending_id) if task.pending_id else (
                active_records_by_task.get(task.task_id) or latest_records_by_task.get(task.task_id)
            )
            if record is None:
                if waiting or task.status == AgentTaskStatus.RUNNING:
                    effect = task.input.get("effect")
                    uncertain = (
                        task.pending_kind == "write_outcome_confirmation"
                        or task.side_effect_state in {"committed", "uncertain"}
                        or effect in {"write", "idempotent_write", "non_idempotent_write"}
                    )
                    states[task.task_id] = replace(
                        task,
                        status=AgentTaskStatus.FAILED,
                        error="pending_record_missing_after_restart" if waiting else "task_interrupted_after_restart",
                        pending_id=None,
                        execution_subject=None,
                        pending_kind=None,
                        pending_payload=None,
                        expires_at=None,
                        side_effect_state="uncertain" if uncertain else task.side_effect_state,
                        started_at=task.started_at or task.created_at,
                        finished_at=now,
                    )
                continue
            if record.task_id != task.task_id or record.agent_name != task.agent_name:
                inconsistent = True
                break
            expected_session = str(self.state.context.get("session_id") or self.session_id or "")
            expected_client = str(self.state.context.get("client_id") or "")
            expected_owner = str(self.state.context.get("owner_id") or "")
            expected_subject = expected_client or expected_owner
            if (
                (expected_subject and record.subject != expected_subject)
                or (expected_session and str(record.payload.get("session_id") or "") != expected_session)
                or (expected_client and str(record.payload.get("client_id") or "") != expected_client)
                or (expected_owner and str(record.payload.get("owner_id") or "") != expected_owner)
            ):
                inconsistent = True
                break
            if record.status == "pending":
                if record.kind not in action_pending_kinds:
                    inconsistent = True
                    break
                if not waiting:
                    if task.status not in {AgentTaskStatus.PENDING, AgentTaskStatus.READY, AgentTaskStatus.RUNNING}:
                        inconsistent = True
                        break
                    waiting_status = (
                        AgentTaskStatus.WAITING_CLIENT
                        if record.kind == "client_execution_required"
                        else AgentTaskStatus.WAITING_HUMAN
                    )
                    effect = task.input.get("effect")
                    side_effect_state = task.side_effect_state
                    if record.kind == "write_outcome_confirmation":
                        side_effect_state = "committed" if effect not in {None, "", "read", "none"} else "uncertain"
                    states[task.task_id] = replace(
                        task,
                        status=waiting_status,
                        error=None,
                        pending_id=record.pending_id,
                        execution_subject=record.subject,
                        pending_kind=record.kind,
                        pending_payload=dict(record.payload),
                        expires_at=record.expires_at,
                        side_effect_state=side_effect_state,
                        started_at=task.started_at or now,
                        finished_at=None,
                    )
                elif task.pending_id != record.pending_id:
                    inconsistent = True
                    break
            elif record.status == "completed":
                if record.task_outcome is None:
                    inconsistent = True
                    break
                if task.status in {
                    AgentTaskStatus.PENDING,
                    AgentTaskStatus.READY,
                    AgentTaskStatus.RUNNING,
                    AgentTaskStatus.WAITING_HUMAN,
                    AgentTaskStatus.WAITING_CLIENT,
                }:
                    states[task.task_id] = self.orchestrator.scheduler.restore_task_outcome(
                        task,
                        record.task_outcome,
                    )
            elif record.status == "cancelled":
                if task.status in {
                    AgentTaskStatus.PENDING,
                    AgentTaskStatus.READY,
                    AgentTaskStatus.RUNNING,
                    AgentTaskStatus.WAITING_HUMAN,
                    AgentTaskStatus.WAITING_CLIENT,
                }:
                    states[task.task_id] = replace(
                        task,
                        status=AgentTaskStatus.CANCELLED,
                        error=None,
                        pending_id=None,
                        execution_subject=None,
                        pending_kind=None,
                        pending_payload=None,
                        expires_at=None,
                        finished_at=now,
                    )
            elif record.status == "expired":
                if task.status in {
                    AgentTaskStatus.PENDING,
                    AgentTaskStatus.READY,
                    AgentTaskStatus.RUNNING,
                    AgentTaskStatus.WAITING_HUMAN,
                    AgentTaskStatus.WAITING_CLIENT,
                }:
                    interrupted = (
                        record.task_outcome is not None
                        and record.task_outcome.get("error_code") == "claimed_action_interrupted"
                    )
                    states[task.task_id] = replace(
                        task,
                        status=AgentTaskStatus.FAILED,
                        error="pending_expired_after_restart",
                        pending_id=None,
                        execution_subject=None,
                        pending_kind=None,
                        pending_payload=None,
                        expires_at=None,
                        side_effect_state="uncertain" if interrupted else task.side_effect_state,
                        started_at=task.started_at or task.created_at,
                        finished_at=now,
                    )
            else:
                inconsistent = True
                break
        restored_dag = AgentTaskDAG(dag.run_id, tuple(states.values()))
        pending_records = await self.task_pending_registry.list_pending(run_id)
        pending_ids = {record.pending_id for record in pending_records}
        for task in restored_dag.tasks:
            if task.status not in {AgentTaskStatus.WAITING_HUMAN, AgentTaskStatus.WAITING_CLIENT}:
                continue
            record = records_by_id.get(task.pending_id)
            if task.pending_id not in pending_ids or record is None or record.status != "pending":
                inconsistent = True
                break
        if inconsistent:
            self.state.context["task_dag"] = self._serialize_task_dag(restored_dag)
            await self.task_pending_registry.cancel_run(run_id)
            self.state.context.pop("pending_human_tool", None)
            self.state.context.pop("pending_client_execution", None)
            self.state.context.pop("pending_tasks", None)
            self.state.status = RuntimeStatus.FAILED
            self.state.error_message = "TaskPendingRecoveryInconsistent"
            self.state.context["task_pending_records"] = await self.task_pending_registry.snapshot_run(run_id)
            await self._emit_run_event("run_failed", reason_code="task_pending_recovery_inconsistent")
            self._save_current_state()
            return
        self.state.context["task_dag"] = self._serialize_task_dag(restored_dag)
        self.state.context["task_pending_records"] = await self.task_pending_registry.snapshot_run(run_id)
        if pending_records:
            await self._project_task_pending()
            self.state.context["orchestration_state"] = self.orchestrator.state_snapshot(run_id) or {}
            self._save_current_state()
            return
        self.state.status = RuntimeStatus.RUNNING
        try:
            result = await self.orchestrator.execute(
                restored_dag,
                self._finalize_task_outputs,
                plan_version=int(self.state.context.get("plan_version") or 1),
                replan_count=int(self.state.context.get("replan_count") or 0),
            )
            await self._apply_orchestration_result(result)
        except asyncio.CancelledError:
            raise
        except Exception:
            self.state.status = RuntimeStatus.FAILED
            self.state.error_message = "TaskDagRecoveryFailed"
            self.orchestrator.mark_failed(run_id, "task_dag_recovery_failed")
            self.state.context["orchestration_state"] = self.orchestrator.state_snapshot(run_id) or {}
            await self._emit_run_event("run_failed", reason_code="task_dag_recovery_failed")
        self._save_current_state()

    @staticmethod
    def _task_pending_payload(record):
        from application.runtime.task_pending import _thaw_payload

        return _thaw_payload(record.payload)

    async def _project_task_pending(self):
        run_id = str(self.state.context.get("run_id") or "")
        records = await self.task_pending_registry.list_pending(run_id)
        if not records:
            self.state.context.pop("pending_human_tool", None)
            self.state.context.pop("pending_client_execution", None)
            self.state.context.pop("pending_tasks", None)
            if self.state.status in {RuntimeStatus.WAITING_HUMAN, RuntimeStatus.WAITING_CLIENT}:
                self.state.status = RuntimeStatus.RUNNING
            return
        human_pending = None
        client_pending = None
        pending_tasks = []
        for record in records:
            payload = self._task_pending_payload(record)
            pending_tasks.append({
                "pending_id": record.pending_id,
                "execution_id": record.execution_id,
                "task_id": record.task_id,
                "agent_name": record.agent_name,
                "client_id": payload.get("client_id"),
                "kind": record.kind,
                "tool": payload.get("tool"),
                "action": payload.get("action"),
                "description": payload.get("description") or payload.get("task"),
                "required_capability": payload.get("required_capability"),
                "effect": payload.get("effect"),
                "expires_at": record.expires_at,
            })
            if record.kind == "client_execution_required" and client_pending is None:
                client_pending = payload
            elif record.kind != "client_execution_required" and human_pending is None:
                human_pending = payload
        if human_pending:
            self.state.context["pending_human_tool"] = human_pending
        else:
            self.state.context.pop("pending_human_tool", None)
        if client_pending:
            self.state.context["pending_client_execution"] = client_pending
        else:
            self.state.context.pop("pending_client_execution", None)
        self.state.context["pending_tasks"] = pending_tasks
        dag = self.state.context.get("task_dag")
        tasks = dag.get("tasks") if isinstance(dag, dict) else None
        active_task_exists = False
        if isinstance(tasks, list):
            by_id = {
                item.get("task_id"): item
                for item in tasks
                if isinstance(item, dict) and isinstance(item.get("task_id"), str)
            }
            for item in by_id.values():
                status = item.get("status")
                if status in {"ready", "running"}:
                    active_task_exists = True
                    break
                if status == "pending":
                    dependencies = item.get("dependencies") or []
                    if all(
                        isinstance(by_id.get(dependency), dict)
                        and by_id[dependency].get("status") == "succeeded"
                        for dependency in dependencies
                    ):
                        active_task_exists = True
                        break
        if active_task_exists:
            self.state.status = RuntimeStatus.RUNNING
        else:
            self.state.status = (
                RuntimeStatus.WAITING_CLIENT
                if client_pending and not human_pending
                else RuntimeStatus.WAITING_HUMAN
            )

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
            self.state.context.setdefault("write_outcome_results", {})[pending["pending_id"]] = {
                "status": "confirmed_success",
                "at": time.time(),
            }
            return feedback or "The write operation was marked completed by the user."
        if action == "confirm_retry":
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
                "agent": getattr(agent, "name", agent_name),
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
        context["_tool_call_budget"] = self.tool_call_budget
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
        result = await execute(task, context, self.state.private_contexts.get(agent_name, {}), None)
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
        self._restore_run_budgets()
        pending = self.state.context.get("pending_client_execution", {})
        exec_id = str(execution_id or "")
        if self.state.context.get("task_dag"):
            if self.orchestrator is None:
                raise RuntimeError("orchestration recovery is unavailable for this Run")
            if not exec_id:
                raise ValueError("execution_id is required for client task results")
            await self._restore_task_pending_registry()
            from application.runtime.task_pending import TaskPendingNotFoundError
            if self.state.status in {RuntimeStatus.FAILED, RuntimeStatus.COMPLETED, RuntimeStatus.CANCELLED}:
                self._save_current_state()
                return self.state
            try:
                task_pending = await self.task_pending_registry.get(exec_id)
            except TaskPendingNotFoundError as error:
                self.state.status = RuntimeStatus.FAILED
                self.state.error_message = "TaskPendingRecordUnavailable"
                self._save_current_state()
                raise ValueError("client task pending record is unavailable; refusing legacy replay") from error
            if task_pending.kind != "client_execution_required":
                raise ValueError("execution_id does not identify a client task pending")
            return await self._handle_orchestrated_client_result(
                task_pending, result_data, success, error, session_id
            )
        if not exec_id:
            raise ValueError("execution_id is required")
        self._assert_client_session(session_id)
        if self._is_duplicate_client_result(exec_id, pending, success, result_data, error):
            return self.state
        self._validate_pending_identity(pending)
        self._assert_client_execution(exec_id, session_id, pending)
        if self.state.status != RuntimeStatus.WAITING_CLIENT:
            raise Exception("Agent is not waiting for client execution result")
        self._validate_client_result(pending, success, result_data, error)
        self._store_client_result(exec_id, result_data, success, error)
        from clients.agents.untrusted_context import UntrustedContextFormatter
        formatter = UntrustedContextFormatter()
        current_input = (
            formatter.format_data("client_execution", result_data)
            if success
            else formatter.format_data("client_execution_error", error)
        )
        self.state.status = RuntimeStatus.RUNNING
        self._resume_single_agent_fallback_phase()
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
