import asyncio
import inspect
import logging
import os
import time
import uuid
from collections.abc import Mapping
from typing import Any, Dict, Optional

from clients.agents.agent_base import AgentResult, AgentStatus, BaseAgent
from domain.sensitive_data import redact_persisted_text
from clients.agents.operation_fingerprint import arguments_fingerprint
from domain.runtime.recovery_schema import CURRENT_TOOL_CHECKPOINT_SCHEMA_VERSION, CURRENT_TOOL_IDENTITY_SCHEMA_VERSION, WRITE_EFFECTS, migrate_tool_checkpoint
from clients.agents.tool_registry import CallableToolRegistry
from schemas.evolution_trace import ToolCallTrace
from schemas.permission import PermissionNames


logger = logging.getLogger(__name__)


class CallableToolAgent(BaseAgent):
    def __init__(self, llm_model=None, name: str = None):
        super().__init__(llm_model, name)
        self.tools = CallableToolRegistry()
        self.permission_manager = None
        self.require_run_identity = False
        self.resource_lock_manager = None

    def register_tool(
        self,
        tool_name: str,
        tool_callable,
        permission_name: str = None,
        safety_level: str = None,
        effect: str = "unknown",
        transport: str = "callable",
        provider: str = "",
        operation_builder=None,
        schema_version: str = "1",
        approval_kind: str = "tool_approval",
        skill_version: str = "",
        skill_source: str = "",
        provider_fencing: str = "",
    ):
        self.tools.register(
            tool_name,
            {
                "callable": tool_callable,
                "permission": permission_name or PermissionNames.from_tool_name(tool_name),
                "safety_level": str(safety_level).upper() if safety_level else None,
                "effect": effect,
                "transport": transport,
                "provider": provider,
                "operation_builder": operation_builder,
                "schema_version": schema_version,
                "approval_kind": approval_kind,
                "skill_version": skill_version,
                "skill_source": skill_source,
                "provider_fencing": self._normalize_provider_fencing(provider_fencing),
            },
        )

    @staticmethod
    def _normalize_provider_fencing(value: str) -> str:
        normalized = str(value or "").strip().lower()
        if normalized not in {"", "atomic"}:
            raise ValueError("provider_fencing must be empty or atomic")
        return normalized

    def get_available_tools(self) -> list:
        return list(self.tools.keys())

    @staticmethod
    def _tool_identity_fingerprint(tool_info: Dict[str, Any]) -> str:
        identity = {
            "permission": tool_info.get("permission", ""),
            "capability_aliases": sorted(tool_info.get("capability_aliases") or []),
            "safety_level": tool_info.get("safety_level"),
            "effect": tool_info.get("effect", "unknown"),
            "transport": tool_info.get("transport", "callable"),
            "provider": tool_info.get("provider", ""),
            "auth_provider": tool_info.get("auth_provider"),
            "schema_version": tool_info.get("schema_version", "1"),
            "skill_version": tool_info.get("skill_version", ""),
            "skill_source": tool_info.get("skill_source", ""),
            "approval_kind": tool_info.get("approval_kind", "tool_approval"),
            "input_schema": tool_info.get("input_schema"),
            "provider_fencing": tool_info.get("provider_fencing", ""),
        }
        return arguments_fingerprint(identity)

    async def execute_approved(self, tool_name: str, task: str, context: Dict[str, Any]) -> AgentResult:
        return await self.execute(
            {"tool_name": tool_name, "description": task, "arguments": context.get("tool_arguments") or {}},
            context,
        )

    async def execute(
        self,
        input_data: Any,
        context: Dict[str, Any],
        private_context: Optional[Dict[str, Any]] = None,
        stream_callback=None,
    ) -> AgentResult:
        task = input_data if isinstance(input_data, dict) else {}
        name = task.get("tool_name", "")
        desc = task.get("description", "")
        if not name:
            return AgentResult(AgentStatus.FAILURE, None, "No tool name specified")
        if name not in self.tools:
            return self._handle_missing_tool(name, desc, context, task)
        try:
            self._apply_tool_arguments(task, context, desc)
        except (TypeError, ValueError) as error:
            return AgentResult(AgentStatus.FAILURE, None, redact_persisted_text(f"Invalid tool arguments: {error}"))
        input_schema = self.tools[name].get("input_schema")
        if input_schema:
            try:
                from application.runtime.skill_execution import SkillExecutionService
                SkillExecutionService._validate_schema(context.get("tool_arguments") or {}, input_schema)
            except Exception as error:
                return AgentResult(AgentStatus.FAILURE, None, f"Invalid tool arguments: {error}")
        permission_error = self._check_permissions(name, desc, context)
        if permission_error:
            return permission_error
        private = private_context or {}
        checkpoint = private.get("_agent_task_checkpoint")
        resume_checkpoint = private.get("_agent_task_resume_checkpoint")
        if (
            isinstance(resume_checkpoint, Mapping)
            and resume_checkpoint.get("phase") in {"tool_execution_started", "tool_execution_completed"}
        ):
            resume_checkpoint = migrate_tool_checkpoint(resume_checkpoint)
        tool = self.tools[name]
        effect = str(tool.get("effect") or "unknown")
        if context.get("single_agent_cross_worker_fencing") and effect != "read":
            if effect not in WRITE_EFFECTS:
                return AgentResult(
                    AgentStatus.FAILURE,
                    None,
                    "single_agent_tool_effect_unknown",
                    metadata={"effect": effect, "side_effect_state": "none"},
                )
            from application.runtime.resource_lock import RedisLeaseResourceLockManager
            if (
                not isinstance(self.resource_lock_manager, RedisLeaseResourceLockManager)
                or tool.get("provider_fencing") != "atomic"
            ):
                return AgentResult(
                    AgentStatus.FAILURE,
                    None,
                    "single_agent_write_requires_atomic_provider_fencing",
                    metadata={"effect": effect, "side_effect_state": "none"},
                )
        arguments = context.get("tool_arguments") or {}
        fingerprint = arguments_fingerprint(arguments)
        provider = str(tool.get("provider") or "")
        transport = str(tool.get("transport") or "callable")
        schema_version = str(tool.get("schema_version") or "1")
        identity_fingerprint = self._tool_identity_fingerprint(tool)
        operation = self._build_operation(name, arguments)
        operation_id = str(
            context.get("operation_id")
            or context.get("request_correlation_id")
            or (
                resume_checkpoint.get("operation_id")
                if isinstance(resume_checkpoint, dict)
                else None
            )
            or arguments_fingerprint({
                "run_id": str(context.get("run_id") or ""),
                "task_id": str(context.get("task_id") or ""),
                "tool_name": name,
                "arguments_fingerprint": fingerprint,
            })
        )
        checkpoint_task_id = resume_checkpoint.get("task_id") if isinstance(resume_checkpoint, dict) else None
        checkpoint_task_epoch = resume_checkpoint.get("task_epoch") if isinstance(resume_checkpoint, dict) else None
        checkpoint_owner_epoch = resume_checkpoint.get("run_owner_epoch") if isinstance(resume_checkpoint, dict) else None
        fencing = context.get("agent_fencing") if isinstance(context.get("agent_fencing"), Mapping) else {}
        expected_task_id = context.get("task_id") or fencing.get("task_id")
        expected_task_epoch = context.get("task_epoch") or fencing.get("epoch")
        expected_owner_epoch = context.get("run_owner_epoch") or fencing.get("run_owner_epoch")
        fencing_identity_matches = (
            (expected_task_id is None or checkpoint_task_id == expected_task_id)
            and (expected_task_epoch is None or checkpoint_task_epoch == expected_task_epoch)
            and (
                expected_owner_epoch is None
                or checkpoint_owner_epoch is not None and checkpoint_owner_epoch <= expected_owner_epoch
            )
        )
        if context.get("single_agent_run") and effect in WRITE_EFFECTS:
            fencing_identity_matches = fencing_identity_matches and all(
                value is not None
                for value in (checkpoint_task_id, checkpoint_task_epoch, checkpoint_owner_epoch)
            )
        resume_matches = (
            isinstance(resume_checkpoint, dict)
            and fencing_identity_matches
            and resume_checkpoint.get("phase") == "tool_execution_completed"
            and resume_checkpoint.get("tool_name") == name
            and resume_checkpoint.get("effect") == effect
            and resume_checkpoint.get("provider") == provider
            and resume_checkpoint.get("transport") == transport
            and resume_checkpoint.get("tool_checkpoint_schema_version") == CURRENT_TOOL_CHECKPOINT_SCHEMA_VERSION
            and resume_checkpoint.get("tool_identity_schema_version") == CURRENT_TOOL_IDENTITY_SCHEMA_VERSION
            and resume_checkpoint.get("tool_schema_version") == schema_version
            and resume_checkpoint.get("tool_identity_fingerprint") == identity_fingerprint
            and resume_checkpoint.get("arguments_fingerprint") == fingerprint
            and resume_checkpoint.get("operation_id") == operation_id
            and "observation" in resume_checkpoint
            and resume_checkpoint.get("side_effect_state") in {"none", "committed"}
        )
        if (
            isinstance(resume_checkpoint, dict)
            and resume_checkpoint.get("phase") == "tool_execution_started"
            and resume_checkpoint.get("effect") in WRITE_EFFECTS
        ):
            if context.get("single_agent_run"):
                payload = {
                    "kind": "write_outcome_confirmation",
                    "action": "write_outcome_confirmation",
                    "tool": name,
                    "task": desc,
                    "arguments": arguments,
                    "effect": effect,
                    "provider": provider,
                    "transport": transport,
                    "operation": operation or {"effect": effect, "arguments_fingerprint": fingerprint, "tool_schema_version": schema_version},
                    "operation_id": operation_id,
                    "arguments_fingerprint": fingerprint,
                    "tool_schema_version": schema_version,
                    "tool_identity_fingerprint": identity_fingerprint,
                    "tool_identity_schema_version": CURRENT_TOOL_IDENTITY_SCHEMA_VERSION,
                    "request_correlation_id": str(context.get("request_correlation_id") or uuid.uuid4()),
                    "task_id": expected_task_id,
                    "task_epoch": expected_task_epoch,
                    "run_owner_epoch": expected_owner_epoch,
                    "side_effect_state": "uncertain",
                    "expires_at": time.time() + 600,
                }
                return AgentResult(
                    AgentStatus.NEEDS_HUMAN,
                    payload,
                    "Interrupted write requires explicit outcome reconciliation",
                    next_agent="planning",
                )
            return AgentResult(
                AgentStatus.FAILURE,
                None,
                "tool_checkpoint_interrupted_write_requires_reconciliation",
                metadata={"side_effect_state": "uncertain"},
            )
        if (
            isinstance(resume_checkpoint, dict)
            and resume_checkpoint.get("phase") == "tool_execution_completed"
            and resume_checkpoint.get("effect") in WRITE_EFFECTS
            and resume_checkpoint.get("side_effect_state") == "committed"
            and not resume_matches
        ):
            return AgentResult(
                AgentStatus.FAILURE,
                None,
                "tool_checkpoint_identity_mismatch",
                metadata={"side_effect_state": "uncertain"},
            )
        if resume_matches:
            result = AgentResult(
                AgentStatus.SUCCESS,
                resume_checkpoint["observation"],
                f"Tool {name} result restored from checkpoint",
                metadata={"effect": effect, "side_effect_state": resume_checkpoint["side_effect_state"]},
            )
        else:
            if not self._reserve_tool_call(context):
                return AgentResult(AgentStatus.FAILURE, None, "tool_call_budget_exhausted")
            checkpoint_payload = {
                "tool_checkpoint_schema_version": CURRENT_TOOL_CHECKPOINT_SCHEMA_VERSION,
                "tool_identity_schema_version": CURRENT_TOOL_IDENTITY_SCHEMA_VERSION,
                "phase": "tool_execution_started",
                "tool_name": name,
                "effect": effect,
                "provider": provider,
                "transport": transport,
                "tool_schema_version": schema_version,
                "tool_identity_fingerprint": identity_fingerprint,
                "arguments_fingerprint": fingerprint,
                "operation_id": operation_id,
            }
            if operation is not None:
                checkpoint_payload["operation"] = operation
            elif effect in WRITE_EFFECTS:
                checkpoint_payload["operation"] = {
                    "effect": effect,
                    "arguments_fingerprint": fingerprint,
                    "tool_schema_version": schema_version,
                }
            checkpoint_fencing = context.get("agent_fencing") if isinstance(context.get("agent_fencing"), Mapping) else {}
            checkpoint_identity = {
                "task_id": context.get("task_id") or checkpoint_fencing.get("task_id"),
                "task_epoch": context.get("task_epoch") or checkpoint_fencing.get("epoch"),
                "run_owner_epoch": context.get("run_owner_epoch") or checkpoint_fencing.get("run_owner_epoch"),
            }
            for field, value in checkpoint_identity.items():
                if value is not None:
                    checkpoint_payload[field] = value
            if callable(checkpoint):
                await checkpoint(checkpoint_payload)
            previous_operation_id = context.get("operation_id")
            context["operation_id"] = operation_id
            try:
                result = await self._invoke_tool(name, desc, context)
            finally:
                if previous_operation_id is None:
                    context.pop("operation_id", None)
                else:
                    context["operation_id"] = previous_operation_id
            if callable(checkpoint) and result.status in {AgentStatus.SUCCESS, AgentStatus.CONTINUE, AgentStatus.COMPLETE}:
                side_effect_state = str(
                    (result.metadata or {}).get("side_effect_state")
                    or ("committed" if effect in WRITE_EFFECTS else "none")
                )
                checkpoint_payload = {
                    "tool_checkpoint_schema_version": CURRENT_TOOL_CHECKPOINT_SCHEMA_VERSION,
                    "tool_identity_schema_version": CURRENT_TOOL_IDENTITY_SCHEMA_VERSION,
                    "phase": "tool_execution_completed",
                    "tool_name": name,
                    "effect": effect,
                    "provider": provider,
                    "transport": transport,
                    "tool_schema_version": schema_version,
                    "tool_identity_fingerprint": identity_fingerprint,
                    "arguments_fingerprint": fingerprint,
                    "operation_id": operation_id,
                    "side_effect_state": side_effect_state,
                    "task_result_terminal": True,
                    "quality_score": (result.metadata or {}).get("quality_score", 1.0),
                    "observation": result.data,
                }
                if operation is not None:
                    checkpoint_payload["operation"] = operation
                elif effect in WRITE_EFFECTS:
                    checkpoint_payload["operation"] = {
                        "effect": effect,
                        "arguments_fingerprint": fingerprint,
                        "tool_schema_version": schema_version,
                    }
                checkpoint_fencing = context.get("agent_fencing") if isinstance(context.get("agent_fencing"), Mapping) else {}
                checkpoint_identity = {
                    "task_id": context.get("task_id") or checkpoint_fencing.get("task_id"),
                    "task_epoch": context.get("task_epoch") or checkpoint_fencing.get("epoch"),
                    "run_owner_epoch": context.get("run_owner_epoch") or checkpoint_fencing.get("run_owner_epoch"),
                }
                for field, value in checkpoint_identity.items():
                    if value is not None:
                        checkpoint_payload[field] = value
                await checkpoint(checkpoint_payload)
        return result

    def _reserve_tool_call(self, context):
        budget = getattr(self, "tool_call_budget", None) or context.get("tool_call_budget")
        reserve = getattr(budget, "reserve", None)
        if callable(reserve):
            return bool(reserve())
        try:
            limit = int(os.getenv("MAX_TOOL_CALLS_PER_RUN", "100"))
        except (TypeError, ValueError):
            limit = 100
        limit = min(max(limit, 1), 10000)
        used = context.get("tool_call_count", 0)
        if isinstance(used, bool) or not isinstance(used, int) or used < 0:
            raise ValueError("tool call counter is invalid")
        if used >= limit:
            return False
        context["tool_call_count"] = used + 1
        return True

    def _handle_missing_tool(self, name, desc, context, task=None) -> AgentResult:
        return AgentResult(AgentStatus.FAILURE, None, f"Unknown callable tool: {name}")

    @staticmethod
    def _apply_tool_arguments(task: Dict[str, Any], context: Dict[str, Any], desc: str) -> None:
        arguments = task.get("arguments")
        if isinstance(arguments, dict):
            context["tool_arguments"] = arguments
            return
        context.setdefault("tool_arguments", {"description": desc})

    def _check_permissions(self, name, desc, context) -> Optional[AgentResult]:
        tool = self.tools[name]
        effect = str(tool.get("effect") or "unknown")
        if effect not in {"read", "idempotent_write", "non_idempotent_write"}:
            return AgentResult(AgentStatus.FAILURE, None, "Tool effect is missing or unknown")
        identity_error = self._validate_run_identity(context)
        if identity_error:
            return identity_error
        capability_error = self._validate_authorized_capability(name, tool, context)
        if capability_error:
            return capability_error
        is_write = effect in WRITE_EFFECTS
        approval_id = str(context.get("_active_operation_approval") or "")
        if not self.permission_manager:
            if is_write or effect == "unknown":
                return AgentResult(AgentStatus.FAILURE, None, "PermissionManager is required for write or unclassified tools")
            return self._consume_approval(name, context, approval_id) if approval_id else None

        permission_name = tool["permission"]
        result = self.permission_manager.check_permission(permission_name, {"tool": name, "task": desc})
        if not result["allowed"]:
            return AgentResult(AgentStatus.FAILURE, None, f"Denied: {result['reason']}")
        if approval_id:
            return self._consume_approval(name, context, approval_id)
        if result["needs_human"]:
            return self._human_required(name, desc, context, result)
        return None

    def _validate_run_identity(self, context):
        if not self.require_run_identity:
            return None
        required = ("run_id", "session_id", "owner_id", "client_id")
        if any(not isinstance(context.get(key), str) or not context[key].strip() for key in required):
            return AgentResult(AgentStatus.FAILURE, None, "Authenticated Run identity is incomplete")
        if context["owner_id"] != context["client_id"] and context.get("client_role") != "admin":
            return AgentResult(AgentStatus.FAILURE, None, "Run owner does not match client identity")
        return None

    def _validate_authorized_capability(self, name, tool, context):
        if not self.require_run_identity:
            return None
        authorized = context.get("authorized_capabilities")
        transport = str(tool.get("transport") or "callable")
        candidates = {name, tool.get("permission"), f"{transport}.{name}"}
        candidates.update(tool.get("capability_aliases") or [])
        if isinstance(authorized, list) and ("*" in authorized or candidates.intersection(authorized)):
            return None
        return AgentResult(AgentStatus.FAILURE, None, "Tool capability is not authorized for this client")

    def _consume_approval(self, name, context, approval_id) -> Optional[AgentResult]:
        approvals = context.get("operation_approvals") or {}
        approval = approvals.get(approval_id)
        arguments = context.get("tool_arguments") or {}
        valid = bool(
            approval
            and approval.get("run_id") == context.get("run_id", "")
            and approval.get("session_id") == context.get("session_id", "")
            and approval.get("owner_id") == context.get("owner_id", "")
            and approval.get("client_id") == context.get("client_id", "")
            and approval.get("agent") == self.name
            and approval.get("pending_id") == approval_id
            and approval.get("tool") == name
            and approval.get("tool_identity_schema_version", 1) == 1
            and approval.get("tool_identity_fingerprint") == self._tool_identity_fingerprint(self.tools[name])
            and approval.get("arguments_fingerprint") == arguments_fingerprint(arguments)
            and approval.get("consumed_at") is not None
            and approval.get("consumed_for_execution") is True
            and float(approval.get("issued_at") or 0) <= time.time()
            and float(approval.get("expires_at") or 0) > time.time()
        )
        if not valid:
            return AgentResult(AgentStatus.FAILURE, None, "Operation approval is invalid, expired, or already consumed")
        approval.pop("consumed_for_execution", None)
        context.pop("_active_operation_approval", None)
        context["_approved_tool_execution"] = True
        return None

    @staticmethod
    def _arguments_fingerprint(arguments: Any) -> str:
        return arguments_fingerprint(arguments)

    def _build_operation(self, name: str, arguments: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        tool = self.tools[name]
        builder = tool.get("operation_builder")
        if not callable(builder):
            if tool.get("transport") == "mcp":
                return {
                    "effect": tool.get("effect", "unknown"),
                    "tool_schema_version": tool.get("schema_version", "1"),
                    "arguments_fingerprint": arguments_fingerprint(arguments),
                }
            return None
        operation = builder(arguments)
        if not isinstance(operation, dict):
            raise ValueError("operation builder must return an object")
        operation = dict(operation)
        operation["effect"] = tool.get("effect", "unknown")
        operation["tool_schema_version"] = tool.get("schema_version", "1")
        operation["arguments_fingerprint"] = arguments_fingerprint(arguments)
        return operation

    def _human_required(self, name, desc, context, result) -> AgentResult:
        arguments = context.get("tool_arguments")
        if arguments is None:
            arguments = {"description": desc}
        tool = self.tools[name]
        operation = self._build_operation(name, arguments)
        approval_kind = str(tool.get("approval_kind") or "tool_approval")
        payload = {
            "kind": approval_kind,
            "action": approval_kind,
            "tool": name,
            "task": desc,
            "arguments": arguments,
            "safety": result["safety_level"],
            "effect": tool.get("effect", "unknown"),
            "arguments_fingerprint": arguments_fingerprint(arguments),
            "tool_schema_version": tool.get("schema_version", "1"),
            "tool_identity_schema_version": CURRENT_TOOL_IDENTITY_SCHEMA_VERSION,
            "tool_identity_fingerprint": self._tool_identity_fingerprint(tool),
            "expires_at": time.time() + 600,
        }
        if operation:
            payload["operation"] = operation
        return AgentResult(
            AgentStatus.NEEDS_HUMAN,
            payload,
            message="Approval required",
            next_agent="planning",
        )

    async def _invoke_tool(self, name, desc, context) -> AgentResult:
        tool = self.tools[name]
        started = time.time()
        try:
            observation = await self._call_tool_with_lock(tool, name, desc, context)
            latency = (time.time() - started) * 1000
            arguments = context.get("tool_arguments") or {}
            trace = ToolCallTrace(tool_name=name, arguments=arguments, raw_observation=observation, latency_ms=latency)
            transport = str(tool.get("transport") or "callable")
            logger.info(
                "agent_tool_call_completed",
                extra={
                    "run_id": str(context.get("run_id") or ""),
                    "tool_name": name,
                    "transport": transport,
                    "effect": tool.get("effect"),
                    "latency_ms": latency,
                },
            )
            context["last_agent_type"] = transport
            context.setdefault("skills_used", []).append(f"{transport}:{name}")
            effect = str(tool.get("effect") or "unknown")
            side_effect_state = "committed" if effect in WRITE_EFFECTS else "none"
            return AgentResult(
                AgentStatus.SUCCESS,
                observation,
                f"Tool {name} executed",
                next_agent="verification",
                tool_calls=[trace],
                metadata={"side_effect_state": side_effect_state},
            )
        except Exception as error:
            logger.warning(
                "agent_tool_call_failed",
                extra={
                    "run_id": str(context.get("run_id") or ""),
                    "tool_name": name,
                    "transport": str(tool.get("transport") or "callable"),
                    "error_type": type(error).__name__,
                    "latency_ms": (time.time() - started) * 1000,
                },
            )
            return AgentResult(AgentStatus.FAILURE, None, redact_persisted_text(f"Execution error: {error}"))

    async def _call_tool_with_lock(self, tool, name, desc, context):
        if not self.resource_lock_manager or tool.get("effect") == "read":
            return await self._call_tool_callable(tool["callable"], name, desc, context)
        key = self._resource_lock_key(name, tool, context)
        async with self.resource_lock_manager.acquire(key) as fencing_token:
            previous_token = context.get("_resource_fencing_token")
            previous_key = context.get("_resource_fencing_key")
            try:
                if fencing_token is None:
                    return await self._call_tool_callable(tool["callable"], name, desc, context)
                validator = getattr(self.resource_lock_manager, "validate_fencing_token", None)
                if not callable(validator) or not await asyncio.to_thread(validator, key, fencing_token):
                    raise RuntimeError("Provider resource fencing token is stale or unsupported")
                if tool.get("provider_fencing") != "atomic":
                    raise RuntimeError("Provider does not declare atomic fencing support")
                fenced_executor = getattr(tool["callable"], "execute_fenced", None)
                if not callable(fenced_executor):
                    raise RuntimeError("Provider does not implement atomic fenced execution")
                context["_resource_fencing_token"] = fencing_token
                context["_resource_fencing_key"] = key
                query = context.get("original_query", "")
                task_fencing = context.get("agent_fencing")
                if task_fencing is not None:
                    if not isinstance(task_fencing, dict):
                        raise RuntimeError("Run/Task fencing metadata is invalid")
                    run_id = str(task_fencing.get("run_id") or "")
                    task_id = str(task_fencing.get("task_id") or "")
                    run_owner_epoch = task_fencing.get("run_owner_epoch")
                    task_epoch = task_fencing.get("epoch")
                    if (
                        not run_id
                        or not task_id
                        or isinstance(run_owner_epoch, bool)
                        or not isinstance(run_owner_epoch, int)
                        or run_owner_epoch < 1
                        or isinstance(task_epoch, bool)
                        or not isinstance(task_epoch, int)
                        or task_epoch < 1
                    ):
                        raise RuntimeError("Run/Task fencing epochs are invalid")
                else:
                    run_id = ""
                    task_id = ""
                    run_owner_epoch = None
                    task_epoch = None
                kwargs = {
                    "query": query,
                    "task": desc,
                    "context": context,
                    "resource_key": key,
                    "fencing_token": fencing_token,
                    "operation_id": str(context.get("operation_id") or context.get("request_correlation_id") or ""),
                }
                if task_fencing is not None:
                    kwargs.update({
                        "run_id": run_id,
                        "task_id": task_id,
                        "run_owner_epoch": run_owner_epoch,
                        "task_epoch": task_epoch,
                    })
                if inspect.iscoroutinefunction(fenced_executor):
                    return await fenced_executor(**kwargs)
                result = await asyncio.to_thread(fenced_executor, **kwargs)
                if inspect.isawaitable(result):
                    return await result
                return result
            finally:
                if previous_token is None:
                    context.pop("_resource_fencing_token", None)
                else:
                    context["_resource_fencing_token"] = previous_token
                if previous_key is None:
                    context.pop("_resource_fencing_key", None)
                else:
                    context["_resource_fencing_key"] = previous_key

    async def reconcile_tool_operation(self, name, checkpoint, context):
        tool = self.tools.get(name)
        if not isinstance(tool, dict) or tool.get("provider_fencing") != "atomic":
            return None
        reconciler = getattr(tool.get("callable"), "reconcile_fenced", None)
        if not callable(reconciler):
            return None
        if not isinstance(checkpoint, dict) or not isinstance(context, dict):
            raise ValueError("provider reconciliation context is invalid")
        arguments = context.get("tool_arguments") or {}
        if (
            checkpoint.get("tool_checkpoint_schema_version") != 1
            or checkpoint.get("tool_identity_schema_version") != 1
            or checkpoint.get("tool_name") != name
            or checkpoint.get("provider") != str(tool.get("provider") or "")
            or checkpoint.get("tool_schema_version") != str(tool.get("schema_version") or "1")
            or checkpoint.get("tool_identity_fingerprint") != self._tool_identity_fingerprint(tool)
            or checkpoint.get("arguments_fingerprint") != arguments_fingerprint(arguments)
        ):
            raise ValueError("provider reconciliation tool identity changed")
        operation_id = str(checkpoint.get("operation_id") or "")
        if not operation_id:
            raise ValueError("provider reconciliation operation_id is missing")
        task_fencing = context.get("agent_fencing")
        if not isinstance(task_fencing, dict):
            raise ValueError("provider reconciliation Run/Task fencing metadata is missing")
        run_id = str(task_fencing.get("run_id") or "")
        task_id = str(task_fencing.get("task_id") or "")
        run_owner_epoch = task_fencing.get("run_owner_epoch")
        task_epoch = task_fencing.get("epoch")
        if (
            not run_id
            or not task_id
            or isinstance(run_owner_epoch, bool)
            or not isinstance(run_owner_epoch, int)
            or run_owner_epoch < 1
            or isinstance(task_epoch, bool)
            or not isinstance(task_epoch, int)
            or task_epoch < 1
        ):
            raise ValueError("provider reconciliation Run/Task epochs are invalid")
        resource_key = self._resource_lock_key(name, tool, context)
        kwargs = {
            "operation_id": operation_id,
            "resource_key": resource_key,
            "run_id": run_id,
            "task_id": task_id,
            "run_owner_epoch": run_owner_epoch,
            "task_epoch": task_epoch,
            "context": context,
            "operation": checkpoint.get("operation") or {},
        }
        if inspect.iscoroutinefunction(reconciler):
            result = await reconciler(**kwargs)
        else:
            result = await asyncio.to_thread(reconciler, **kwargs)
            if inspect.isawaitable(result):
                result = await result
        if not isinstance(result, dict):
            raise RuntimeError("provider reconciliation returned an invalid response")
        outcome = result.get("outcome")
        if outcome not in {"completed", "not_applied", "unknown"}:
            raise RuntimeError("provider reconciliation outcome is invalid")
        if outcome != "unknown":
            evidence_ref = result.get("evidence_ref")
            if not isinstance(evidence_ref, str) or not evidence_ref.strip():
                raise RuntimeError("provider reconciliation evidence_ref is missing")
        if outcome == "completed" and "result" not in result:
            return {"outcome": "unknown"}
        return result

    def _resource_lock_key(self, name, tool, context):
        arguments = context.get("tool_arguments") or {}
        builder = tool.get("operation_builder")
        operation = builder(arguments) if callable(builder) else {}
        if not isinstance(operation, dict):
            raise ValueError("operation builder must return an object")
        resource = operation.get("resource") or operation.get("resource_id") or operation.get("resource_key") or "global"
        transport = tool.get("transport") or ("callable" if callable(tool.get("callable")) else "unknown")
        provider = tool.get("provider") or name
        return f"{transport}:{provider}:{resource}"

    async def _call_tool_callable(self, callable_obj, name, desc, context) -> Any:
        query = context.get("original_query", "")
        if asyncio.iscoroutinefunction(callable_obj):
            return await callable_obj(query=query, task=desc, context=context)
        return await asyncio.to_thread(callable_obj, query=query, task=desc, context=context)

    def _open_auth_flow(self, flow: Dict[str, Any], scopes: list) -> Dict[str, Any]:
        url = str(flow.get("authorize_url") or "")
        if url and self._should_open_browser():
            import webbrowser

            webbrowser.open(url)
        return {"authorize_url": url, "state": flow.get("state", ""), "scopes": scopes}

    @staticmethod
    def _should_open_browser() -> bool:
        value = os.getenv("LLP_AUTH_OPEN_BROWSER", "false").strip().lower()
        return value in {"1", "true", "yes", "on"}
