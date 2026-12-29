from typing import Any, Dict, Optional
import time
import uuid

from clients.agents.agent_base import AgentResult, AgentStatus
from clients.agents.callable_tool_agent import CallableToolAgent
from infrastructure.external_auth.audit import emit
from utils.mcp_protocol import MCPAuthRequiredError
from schemas.evolution_trace import ToolCallTrace
from domain.sensitive_data import redact_sensitive_data
from schemas.permission import SafetyLevel, normalize_safety_level
from ..execution_policy import (
    build_client_execution_payload,
    client_capability_allowed,
    is_client_only_task,
    required_client_capability,
)


class MCPTaskAgent(CallableToolAgent):
    def __init__(self, llm_model, name: str = None):
        super().__init__(llm_model, name)

    def register_tool(
        self,
        tool_name: str,
        tool_callable,
        permission_name: str = None,
        safety_level: str = None,
        effect: str = "unknown",
        transport: str = "mcp",
        provider: str = "",
        operation_builder=None,
        schema_version: str = "1",
        approval_kind: str = "tool_approval",
        provider_fencing: str = "",
    ):
        return super().register_tool(
            tool_name,
            tool_callable,
            permission_name,
            safety_level,
            effect,
            transport,
            provider,
            operation_builder,
            schema_version,
            approval_kind,
            provider_fencing=provider_fencing,
        )

    async def execute(
        self,
        input_data: Any,
        context: Dict[str, Any],
        private_context: Optional[Dict[str, Any]] = None,
        stream_callback=None,
    ) -> AgentResult:
        identity_error = self._validate_run_identity(context)
        if identity_error:
            return identity_error
        task = input_data if isinstance(input_data, dict) else {}
        if context.get("last_client_execution"):
            last_exec = context.pop("last_client_execution")
            fingerprint = self._agent_checkpoint_fingerprint({
                "task": task,
                "run_id": context.get("run_id"),
                "task_id": context.get("task_id"),
            })
            restored = self._restore_agent_result(private_context or {}, fingerprint)
            if restored is not None:
                return restored
            status = AgentStatus.SUCCESS if last_exec["success"] else AgentStatus.FAILURE
            effect = str(task.get("effect") or "read")
            side_effect_state = (
                "committed"
                if status == AgentStatus.SUCCESS and effect in {"idempotent_write", "non_idempotent_write"}
                else "uncertain"
                if effect in {"idempotent_write", "non_idempotent_write"}
                else "none"
            )
            data = self._format_untrusted_data("client_execution", last_exec["data"])
            result = AgentResult(
                status,
                data,
                f"Client tool execution result: {last_exec.get('error', 'Success')}",
                metadata={
                    "effect": effect,
                    "side_effect_state": side_effect_state,
                },
                next_agent="verification",
            )
            await self._persist_agent_result(private_context or {}, fingerprint, result)
            return result

        name = task.get("tool_name", "")
        desc = task.get("description", "")
        if not name:
            return AgentResult(AgentStatus.FAILURE, None, "No tool name specified")
        if is_client_only_task(task, context):
            return self._client_execution(task, context)
        if name not in self.tools:
            return self._handle_missing_tool(name, desc, context, task)
        tool = self.tools[name]
        if (
            self.permission_manager is None
            and normalize_safety_level(
                tool.get("safety_level") or (
                    "LOW" if tool.get("effect") == "read" else "HIGH"
                )
            ) in {"HIGH", "CRITICAL", "UNKNOWN"}
        ):
            return AgentResult(AgentStatus.FAILURE, None, "PermissionManagerRequired")
        return await super().execute(input_data, context, private_context, stream_callback)

    def _handle_missing_tool(self, name, desc, context, task: Dict[str, Any] = None) -> AgentResult:
        task_payload = task or {"tool_name": name, "description": desc}
        if not is_client_only_task(task_payload, context):
            return AgentResult(AgentStatus.FAILURE, None, f"Tool {name} is not registered")
        payload = build_client_execution_payload(task_payload, context)
        required = str(payload.get("required_capability") or required_client_capability(task_payload))
        if not client_capability_allowed(task_payload, context):
            return AgentResult(AgentStatus.FAILURE, None, f"Client capability not declared: {required}")
        payload["backend_available"] = self.get_available_tools()
        return AgentResult(
            status=AgentStatus.NEEDS_CLIENT_EXECUTION,
            data=payload,
            message=f"Tool {name} not found in backend. Requesting client execution.",
            next_agent=self.name,
        )

    def _client_execution(self, task: Dict[str, Any], context: Dict[str, Any]) -> AgentResult:
        if not client_capability_allowed(task, context):
            required = required_client_capability(task)
            return AgentResult(AgentStatus.FAILURE, None, f"Client capability not declared: {required}")
        payload = build_client_execution_payload(task, context)
        payload["backend_available"] = self.get_available_tools()
        return AgentResult(
            status=AgentStatus.NEEDS_CLIENT_EXECUTION,
            data=payload,
            message="Client execution required for local action",
            next_agent=self.name,
        )

    def _auth_required(self, name, desc, context, error) -> AgentResult:
        arguments = context.get("tool_arguments")
        if arguments is None:
            arguments = {"description": desc}
        error_context = getattr(error, "context", None) or {}
        tool_info = self.tools.get(name, {})
        provider = str(
            error_context.get("provider")
            or tool_info.get("auth_provider")
            or tool_info.get("provider")
            or ""
        )
        auth = self._start_auth_flow(provider, error_context)
        operation = self._build_operation(name, arguments) if name in self.tools else None
        payload = {
            "kind": "mcp_auth_required",
            "action": "mcp_auth_required",
            "provider": provider,
            "resource_metadata": str(error_context.get("resource_metadata") or ""),
            "tool": name,
            "task": desc,
            "arguments": arguments,
            "safety": "HIGH",
            "effect": tool_info.get("effect", "unknown"),
            "arguments_fingerprint": self._arguments_fingerprint(arguments),
            "tool_schema_version": tool_info.get("schema_version", "1"),
            "tool_identity_fingerprint": self._tool_identity_fingerprint(tool_info),
            "expires_at": time.time() + 600,
        }
        if operation:
            payload["operation"] = operation
        payload.update(auth)
        emit("mcp_auth_required", tool=name, provider=provider)
        return AgentResult(
            AgentStatus.NEEDS_HUMAN,
            payload,
            message=f"Authorization required for MCP provider {provider or 'unknown'}",
            next_agent="planning",
        )

    def _start_auth_flow(self, provider: str, error_context: Dict[str, Any]) -> Dict[str, Any]:
        if not provider:
            return {}
        redirect_uri = str(error_context.get("redirect_uri") or "")
        scopes = list(error_context.get("scopes") or [])
        if not redirect_uri:
            return {"scopes": scopes}
        try:
            from infrastructure.external_auth.mcp_discovery import discover
            from infrastructure.external_auth.oauth import OAuthFlows

            metadata = discover(str(error_context.get("resource_metadata") or ""))
            flow = OAuthFlows().start_web(provider, redirect_uri, scopes, metadata=metadata or None)
            return self._open_auth_flow(flow, scopes)
        except Exception:
            return {"scopes": scopes, "redirect_uri": redirect_uri}

    async def _invoke_tool(self, name, desc, context) -> AgentResult:
        tool = self.tools[name]
        started = time.time()
        try:
            arguments = context.get("tool_arguments")
            if arguments is None:
                arguments = {"description": desc}
            observation = await self._call_tool_with_lock(tool, name, desc, context)
            untrusted_observation = self._format_untrusted_data(f"mcp:{name}", observation)
            latency = (time.time() - started) * 1000
            trace = ToolCallTrace(
                tool_name=name,
                arguments=redact_sensitive_data(arguments),
                raw_observation=untrusted_observation,
                latency_ms=latency,
            )
            context["last_agent_type"] = "mcp"
            context.setdefault("skills_used", []).append(f"mcp:{name}")
            if context.pop("_approved_tool_execution", False):
                emit("mcp_tool_approved", tool=name, status="success")
            effect = str(tool.get("effect") or "unknown")
            return AgentResult(
                AgentStatus.SUCCESS,
                untrusted_observation,
                f"Tool {name} executed",
                next_agent="verification",
                tool_calls=[trace],
                metadata={
                    "side_effect_state": "committed"
                    if effect in {"idempotent_write", "non_idempotent_write"}
                    else "none"
                },
            )
        except MCPAuthRequiredError as error:
            return self._auth_required(name, desc, context, error)
        except Exception as error:
            if (
                tool.get("effect") == "non_idempotent_write"
                and context.pop("_approved_tool_execution", False)
            ):
                arguments = context.get("tool_arguments") or {}
                operation = self._build_operation(name, arguments)
                payload = {
                    "kind": "write_outcome_confirmation",
                    "action": "write_outcome_confirmation",
                    "tool": name,
                    "task": desc,
                    "arguments": arguments,
                    "effect": "non_idempotent_write",
                    "operation": operation,
                    "arguments_fingerprint": self._arguments_fingerprint(arguments),
                    "tool_schema_version": tool.get("schema_version", "1"),
                    "tool_identity_fingerprint": self._tool_identity_fingerprint(tool),
                    "request_correlation_id": context.get("request_correlation_id") or str(uuid.uuid4()),
                    "expires_at": time.time() + 600,
                    "error_code": type(error).__name__,
                }
                return AgentResult(
                    AgentStatus.NEEDS_HUMAN,
                    payload,
                    message="MCP write outcome requires confirmation",
                    next_agent="planning",
                )
            return AgentResult(AgentStatus.FAILURE, None, f"Execution error: {error}")
