from typing import Any, Dict, List, Optional
import asyncio
import time
from ..agent_base import BaseAgent, AgentResult, AgentStatus
from infrastructure.external_auth.audit import emit
from utils.mcp_protocol import MCPAuthRequiredError
from schemas.evolution_trace import ToolCallTrace
from schemas.permission import PermissionNames
from ..execution_policy import (
    build_client_execution_payload,
    client_capability_allowed,
    is_client_only_task,
    required_client_capability,
)

class MCPTaskAgent(BaseAgent):
    def __init__(self, llm_model, name: str = None):
        super().__init__(llm_model, name)
        self.tools = {}
        self.permission_manager = None

    def register_tool(self, tool_name: str, tool_callable, permission_name: str = None, safety_level: str = None):
        self.tools[tool_name] = {
            "callable": tool_callable,
            "permission": permission_name or PermissionNames.from_tool_name(tool_name),
            "safety_level": (str(safety_level).upper() if safety_level else None),
        }

    def get_available_tools(self) -> list:
        return list(self.tools.keys())

    async def execute_approved(self, tool_name: str, task: str, context: Dict[str, Any]) -> AgentResult:
        if tool_name not in self.tools:
            return AgentResult(AgentStatus.FAILURE, None, f"Unknown tool: {tool_name}")
        result = await self._invoke_tool(tool_name, task, context)
        emit("mcp_tool_approved", tool=tool_name, status=result.status.value)
        return result

    async def execute(
        self,
        input_data: Any,
        context: Dict[str, Any],
        private_context: Optional[Dict[str, Any]] = None,
        stream_callback=None,
    ) -> AgentResult:
        if context.get("last_client_execution"):
            last_exec = context.pop("last_client_execution")
            status = AgentStatus.SUCCESS if last_exec["success"] else AgentStatus.FAILURE
            return AgentResult(status, last_exec["data"], f"Client tool execution result: {last_exec.get('error', 'Success')}", next_agent="verification")

        task = input_data if isinstance(input_data, dict) else {}
        name = task.get("tool_name", "")
        desc = task.get("description", "")
        if not name:
            return AgentResult(AgentStatus.FAILURE, None, "No tool name specified")
        if is_client_only_task(task, context):
            return self._client_execution(task, context)
        if name not in self.tools:
            return self._handle_missing_tool(name, desc, context, task)
        self._apply_tool_arguments(task, context, desc)

        perm_error = self._check_permissions(name, desc, context)
        if perm_error:
            return perm_error

        return await self._invoke_tool(name, desc, context)

    def _handle_missing_tool(self, name, desc, context, task: Dict[str, Any] = None) -> AgentResult:
        task_payload = task or {"tool_name": name, "description": desc}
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

    @staticmethod
    def _apply_tool_arguments(task: Dict[str, Any], context: Dict[str, Any], desc: str) -> None:
        arguments = task.get("arguments")
        if isinstance(arguments, dict):
            context["tool_arguments"] = arguments
            return
        context.setdefault("tool_arguments", {"description": desc})

    def _client_execution(self, task: Dict[str, Any], context: Dict[str, Any]) -> AgentResult:
        if not client_capability_allowed(task, context):
            required = required_client_capability(task)
            return AgentResult(AgentStatus.FAILURE, None, f"Client capability not declared: {required}")
        payload = build_client_execution_payload(task, context)
        return AgentResult(
            status=AgentStatus.NEEDS_CLIENT_EXECUTION,
            data=payload,
            message="Client execution required for local action",
            next_agent=self.name,
        )

    def _check_permissions(self, name, desc, context) -> Optional[AgentResult]:
        if not self.permission_manager:
            return None
        
        perm_name = self.tools[name]["permission"]
        res = self.permission_manager.check_permission(perm_name, {"tool": name, "task": desc})
        
        if not res["allowed"]:
            return AgentResult(AgentStatus.FAILURE, None, f"Denied: {res['reason']}")
            
        if res["needs_human"]:
            return self._human_required(name, desc, context, res)
        return None

    def _human_required(self, name, desc, context, res) -> AgentResult:
        arguments = context.get("tool_arguments") or {"description": desc}
        return AgentResult(
            AgentStatus.NEEDS_HUMAN,
            {
                "kind": "tool_approval",
                "action": "tool_approval",
                "tool": name,
                "task": desc,
                "arguments": arguments,
                "safety": res["safety_level"],
            },
            message="Approval required",
            next_agent="planning",
        )

    def _auth_required(self, name, desc, context, error) -> AgentResult:
        arguments = context.get("tool_arguments") or {"description": desc}
        err_ctx = getattr(error, "context", None) or {}
        provider = str(err_ctx.get("provider") or "")
        auth = self._start_auth_flow(provider, err_ctx)
        emit("mcp_auth_required", tool=name, provider=provider, authorize_url=auth.get("authorize_url", ""))
        payload = {
            "kind": "mcp_auth_required",
            "action": "mcp_auth_required", "provider": provider,
            "resource_metadata": str(err_ctx.get("resource_metadata") or ""),
            "tool": name, "task": desc, "arguments": arguments, "safety": "HIGH", **auth,
        }
        return AgentResult(
            AgentStatus.NEEDS_HUMAN, payload,
            message=f"Authorization required for MCP provider {provider or 'unknown'}",
            next_agent="planning",
        )

    def _start_auth_flow(self, provider: str, err_ctx: Dict[str, Any]) -> Dict[str, Any]:
        if not provider:
            return {}
        redirect_uri = str(err_ctx.get("redirect_uri") or "")
        scopes = list(err_ctx.get("scopes") or [])
        if not redirect_uri:
            return {"scopes": scopes}
        try:
            from infrastructure.external_auth.mcp_discovery import discover
            from infrastructure.external_auth.oauth import OAuthFlows

            metadata = discover(str(err_ctx.get("resource_metadata") or ""))
            flow = OAuthFlows().start_web(provider, redirect_uri, scopes, metadata=metadata or None)
            return self._open_auth_flow(flow, scopes)
        except Exception:
            return {"scopes": scopes, "redirect_uri": redirect_uri}

    def _open_auth_flow(self, flow: Dict[str, Any], scopes: list) -> Dict[str, Any]:
        url = str(flow.get("authorize_url") or "")
        if url and self._should_open_browser():
            import webbrowser

            webbrowser.open(url)
        return {"authorize_url": url, "state": flow.get("state", ""), "scopes": scopes}

    @staticmethod
    def _should_open_browser() -> bool:
        import os

        value = os.getenv("LLP_AUTH_OPEN_BROWSER", "false").strip().lower()
        return value in {"1", "true", "yes", "on"}

    async def _invoke_tool(self, name, desc, context) -> AgentResult:
        tool_info = self.tools[name]
        start_time = time.time()

        try:
            args = context.get("tool_arguments") or {"description": desc}
            obs = await self._call_tool_callable(tool_info["callable"], name, desc, context)
            latency = (time.time() - start_time) * 1000

            trace = ToolCallTrace(tool_name=name, arguments=args, raw_observation=obs, latency_ms=latency)

            context["last_agent_type"] = "mcp"
            context.setdefault("skills_used", []).append(f"mcp:{name}")

            return AgentResult(AgentStatus.SUCCESS, obs, f"Tool {name} executed", next_agent="verification", tool_calls=[trace])
        except MCPAuthRequiredError as e:
            return self._auth_required(name, desc, context, e)
        except Exception as e:
            return AgentResult(AgentStatus.FAILURE, None, f"Execution error: {str(e)}")

    async def _call_tool_callable(self, callable_obj, name, desc, context) -> Any:
        query = context.get("original_query", "")
        if asyncio.iscoroutinefunction(callable_obj):
            return await callable_obj(query=query, task=desc, context=context)
        return await asyncio.to_thread(callable_obj, query=query, task=desc, context=context)
