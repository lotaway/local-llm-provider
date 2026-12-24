import os
import time
from typing import Any, Dict, Optional
from urllib.parse import quote

from clients.agents.agent_base import AgentResult, AgentStatus
from clients.agents.callable_tool_agent import CallableToolAgent
from infrastructure.external_auth.audit import emit
from infrastructure.external_auth.providers.figma import DEFAULT_REDIRECT_URI, DEFAULT_SCOPES
from infrastructure.figma.rest_client import FigmaAPIError, FigmaAuthRequiredError, FigmaRestClient, FigmaWriteOutcomeUnknown
from schemas.evolution_trace import ToolCallTrace
from schemas.permission import SafetyLevel


class FigmaRestAgent(CallableToolAgent):
    def __init__(self, llm_model=None, client: Optional[FigmaRestClient] = None):
        super().__init__(llm_model, name="task_figma")
        self.client = client or FigmaRestClient()
        self._register_figma_tools()

    def configure_permissions(self, permission_manager) -> None:
        self.permission_manager = permission_manager
        from permission_manager import Permission

        for name, tool in self.tools.items():
            level = SafetyLevel.HIGH if tool["effect"] != "read" else SafetyLevel.LOW
            permission_manager.register_permission(
                Permission(
                    name=tool["permission"],
                    safety_level=level,
                    description=f"Figma REST operation: {name}",
                    requires_human=tool["effect"] != "read",
                )
            )

    @staticmethod
    def _apply_tool_arguments(task: Dict[str, Any], context: Dict[str, Any], desc: str) -> None:
        arguments = task.get("arguments")
        if arguments is None:
            context["tool_arguments"] = {}
        elif isinstance(arguments, dict):
            context["tool_arguments"] = arguments
        else:
            raise ValueError("Figma tool arguments must be an object")

    def _register_figma_tools(self) -> None:
        self._register("get_current_user", "Read the authenticated Figma user profile", "GET", "user.current", "/v1/me", "read", "figma.current_user.read")
        self._register("get_file_metadata", "Read file metadata without file contents", "GET", "file.metadata", "/v1/files/{file_key}/meta", "read", "figma.file.metadata.read", path_fields=("file_key",), resource_field="file_key")
        self._register("get_file", "Read a Figma file document", "GET", "file.content", "/v1/files/{file_key}", "read", "figma.file.content.read", path_fields=("file_key",), query_fields=("version", "ids", "depth", "geometry"), resource_field="file_key")
        self._register("get_file_nodes", "Read selected nodes and their dependencies from a Figma file", "GET", "file.nodes", "/v1/files/{file_key}/nodes", "read", "figma.file.content.read", path_fields=("file_key",), query_fields=("ids", "version", "depth", "geometry"), resource_field="file_key")
        self._register("get_file_comments", "Read comments on a Figma file", "GET", "comments.list", "/v1/files/{file_key}/comments", "read", "figma.comments.read", path_fields=("file_key",), query_fields=("as_md",), resource_field="file_key")
        self._register("post_file_comment", "Post a comment to a Figma file", "POST", "comments.create", "/v1/files/{file_key}/comments", "non_idempotent_write", "figma.comments.write", path_fields=("file_key",), body_fields=("message", "comment_id", "client_meta"), resource_field="file_key", required_fields=("message",))
        self._register("delete_file_comment", "Delete a comment from a Figma file", "DELETE", "comments.delete", "/v1/files/{file_key}/comments/{comment_id}", "idempotent_write", "figma.comments.delete", path_fields=("file_key", "comment_id"), resource_field="file_key")
        self._register("get_file_versions", "Read a Figma file version history", "GET", "file.versions", "/v1/files/{file_key}/versions", "read", "figma.file.versions.read", path_fields=("file_key",), resource_field="file_key")
        self._register("get_team_folders", "List top-level folders in a Figma team", "GET", "folders.team.list", "/v2/teams/{team_id}/folders", "read", "figma.folders.read", path_fields=("team_id",), resource_field="team_id")
        self._register("get_folder_folders", "List direct subfolders in a Figma folder", "GET", "folders.children", "/v2/folders/{folder_id}/folders", "read", "figma.folders.read", path_fields=("folder_id",), resource_field="folder_id")
        self._register("get_folder_files", "List files in a Figma folder", "GET", "folders.files", "/v2/folders/{folder_id}/files", "read", "figma.folders.read", path_fields=("folder_id",), query_fields=("branch_data",), resource_field="folder_id")
        self._register("get_folder_metadata", "Read Figma folder metadata", "GET", "folders.metadata", "/v2/folders/{folder_id}/meta", "read", "figma.folder_metadata.read", path_fields=("folder_id",), resource_field="folder_id")
        self._register("get_file_components", "List published components in a Figma file", "GET", "library.components", "/v1/files/{file_key}/components", "read", "figma.library.content.read", path_fields=("file_key",), query_fields=("page_size", "after", "before"), resource_field="file_key")
        self._register("get_file_styles", "List published styles in a Figma file", "GET", "library.styles", "/v1/files/{file_key}/styles", "read", "figma.library.content.read", path_fields=("file_key",), query_fields=("page_size", "after", "before"), resource_field="file_key")
        self._register("get_component", "Read a published Figma component by key", "GET", "library.component", "/v1/components/{key}", "read", "figma.library.assets.read", path_fields=("key",), resource_field="key")
        self._register("get_style", "Read a published Figma style by key", "GET", "library.style", "/v1/styles/{key}", "read", "figma.library.assets.read", path_fields=("key",), resource_field="key")

    def _register(
        self,
        name: str,
        description: str,
        method: str,
        endpoint_id: str,
        path_template: str,
        effect: str,
        permission: str,
        path_fields: tuple = (),
        query_fields: tuple = (),
        body_fields: tuple = (),
        resource_field: str = "",
        required_fields: tuple = (),
    ) -> None:
        allowed_fields = set(path_fields) | set(query_fields) | set(body_fields)
        required = set(path_fields) | set(required_fields)

        def build_operation(arguments: Dict[str, Any]) -> Dict[str, Any]:
            if not isinstance(arguments, dict):
                raise ValueError("Figma tool arguments must be an object")
            unexpected = set(arguments) - allowed_fields
            if unexpected:
                raise ValueError(f"unsupported Figma arguments: {', '.join(sorted(unexpected))}")
            missing = [key for key in required if not arguments.get(key)]
            if missing:
                raise ValueError(f"missing required Figma arguments: {', '.join(sorted(missing))}")
            for key, value in arguments.items():
                if key in {"branch_data", "as_md"} and not isinstance(value, bool):
                    raise ValueError(f"Figma argument {key} must be boolean")
                if key in {"depth", "page_size", "after", "before"} and (not isinstance(value, int) or isinstance(value, bool)):
                    raise ValueError(f"Figma argument {key} must be an integer")
                if key == "client_meta" and not isinstance(value, dict):
                    raise ValueError("Figma argument client_meta must be an object")
                if key not in {"branch_data", "as_md", "depth", "page_size", "after", "before", "client_meta"} and not isinstance(value, str):
                    raise ValueError(f"Figma argument {key} must be a string")
            path = path_template.format(**{key: quote(str(arguments[key]), safe="") for key in path_fields})
            query = {key: arguments[key] for key in query_fields if key in arguments and arguments[key] is not None}
            body = {key: arguments[key] for key in body_fields if key in arguments and arguments[key] is not None}
            return {
                "method": method,
                "endpoint_id": endpoint_id,
                "path_template": path_template,
                "path": path,
                "query": query,
                "body": body or None,
                "resource_id": str(arguments.get(resource_field) or "") if resource_field else "",
                "effect": effect,
                "tool_schema_version": "1",
            }

        def invoke(query: str, task: str, context: Optional[Dict[str, Any]] = None):
            arguments = (context or {}).get("tool_arguments") or {}
            operation = build_operation(arguments)
            return self.client.request(
                method,
                operation["path"],
                params=operation["query"],
                body=operation["body"],
                effect=effect,
                correlation_id=(context or {}).get("request_correlation_id", ""),
            )

        self.register_tool(
            f"figma.{name}",
            invoke,
            permission,
            safety_level="HIGH" if effect != "read" else "LOW",
            effect=effect,
            transport="rest",
            provider="figma",
            operation_builder=build_operation,
            schema_version="1",
            approval_kind="operation_approval" if effect in {"idempotent_write", "non_idempotent_write"} else "tool_approval",
        )
        self.tools[f"figma.{name}"]["description"] = description
        properties = {}
        for key in sorted(allowed_fields):
            if key == "branch_data" or key == "as_md":
                field_type = "boolean"
            elif key in {"depth", "page_size", "after", "before"}:
                field_type = "integer"
            elif key == "client_meta":
                field_type = "object"
            else:
                field_type = "string"
            properties[key] = {"type": field_type}
        self.tools[f"figma.{name}"]["input_schema"] = {
            "type": "object",
            "properties": properties,
            "required": sorted(required),
            "additionalProperties": False,
        }

    async def _invoke_tool(self, name, desc, context) -> AgentResult:
        tool_info = self.tools[name]
        arguments = context.get("tool_arguments") or {}
        started = time.time()
        try:
            observation = await self._call_tool_with_lock(tool_info, name, desc, context)
            latency = (time.time() - started) * 1000
            trace = ToolCallTrace(tool_name=name, arguments=arguments, raw_observation=observation, latency_ms=latency)
            context["last_agent_type"] = "rest"
            context.setdefault("skills_used", []).append(f"rest:{name}")
            emit("rest_tool_call", provider="figma", tool=name, effect=tool_info["effect"], correlation_id=context.get("request_correlation_id", ""))
            if context.pop("_approved_tool_execution", False):
                emit("rest_tool_approved", provider="figma", tool=name, status="success")
            side_effect_state = "committed" if tool_info.get("effect") in {"idempotent_write", "non_idempotent_write"} else "none"
            return AgentResult(
                AgentStatus.SUCCESS,
                observation,
                f"Figma REST tool {name} executed",
                next_agent="verification",
                tool_calls=[trace],
                metadata={"side_effect_state": side_effect_state},
            )
        except FigmaAuthRequiredError as error:
            return self._auth_required(name, desc, context, error)
        except FigmaWriteOutcomeUnknown as error:
            emit("rest_tool_outcome_unknown", provider="figma", tool=name, correlation_id=error.correlation_id)
            operation = self._build_operation(name, arguments)
            return AgentResult(
                AgentStatus.NEEDS_HUMAN,
                {
                    "kind": "write_outcome_confirmation",
                    "action": "write_outcome_confirmation",
                    "tool": name,
                    "task": desc,
                    "arguments": arguments,
                    "provider": "figma",
                    "effect": tool_info["effect"],
                    "operation": operation,
                    "arguments_fingerprint": self._arguments_fingerprint(arguments),
                    "tool_schema_version": tool_info["schema_version"],
                    "tool_identity_fingerprint": self._tool_identity_fingerprint(tool_info),
                    "request_correlation_id": error.correlation_id,
                    "expires_at": time.time() + 600,
                },
                message="Figma write outcome is unknown and requires confirmation",
                next_agent="planning",
            )
        except FigmaAPIError as error:
            emit("rest_tool_failed", provider="figma", tool=name, code=error.code, status_code=error.status_code)
            return AgentResult(
                AgentStatus.FAILURE,
                {"provider": "figma", "code": error.code, "status_code": error.status_code, "headers": error.headers},
                f"Figma API error: {error.code}",
            )
        except Exception as error:
            return AgentResult(AgentStatus.FAILURE, None, f"Figma REST execution error: {error}")

    def _auth_required(self, name, desc, context, error) -> AgentResult:
        try:
            from infrastructure.external_auth.oauth import OAuthFlows

            redirect_uri = os.getenv("FIGMA_REDIRECT_URI", "").strip() or DEFAULT_REDIRECT_URI
            flow = OAuthFlows().start_web("figma", redirect_uri, list(DEFAULT_SCOPES))
            auth = self._open_auth_flow(flow, list(DEFAULT_SCOPES))
        except Exception as auth_error:
            return AgentResult(AgentStatus.FAILURE, None, f"Figma OAuth configuration error: {auth_error}")
        arguments = context.get("tool_arguments") or {}
        operation = self._build_operation(name, arguments)
        emit("provider_auth_required", provider="figma", tool=name)
        return AgentResult(
            AgentStatus.NEEDS_HUMAN,
            {
                "kind": "mcp_auth_required",
                "action": "provider_auth_required",
                "provider": "figma",
                "tool": name,
                "task": desc,
                "arguments": arguments,
                "effect": self.tools[name]["effect"],
                "operation": operation,
                "arguments_fingerprint": self._arguments_fingerprint(arguments),
                "tool_schema_version": self.tools[name]["schema_version"],
                "tool_identity_fingerprint": self._tool_identity_fingerprint(self.tools[name]),
                "scope": list(DEFAULT_SCOPES),
                "expires_at": time.time() + 600,
                **auth,
            },
            message="Figma authorization required",
            next_agent="planning",
        )
