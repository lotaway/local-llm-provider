import asyncio
import copy
import hashlib
import inspect
import json
import logging
import math
import os
import subprocess
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional
import yaml

from schemas.permission import SAFETY_LEVEL_NAMES, SafetyLevel, normalize_safety_level
from infrastructure.external_auth.audit import emit
from infrastructure.external_auth.credentials import CredentialStore
from infrastructure.mcp_transport.headers import AuthHeaders
from infrastructure.mcp_transport.http_transport import HttpMCPTransport
from utils.mcp_negotiation import discover_tools, negotiate
from utils.mcp_policy import ToolPolicy, filter_specs, is_dangerous_tool, parse_tool_policies, permission_for
from utils.mcp_protocol import JsonRpcTransport, MCPError
from domain.sensitive_data import is_sensitive_key, redact_sensitive_data

logger = logging.getLogger(__name__)

INITIALIZE_TIMEOUT_SECONDS = 3.0
DEFAULT_MCP_REQUEST_TIMEOUT_SECONDS = 30.0
DEFAULT_MCP_MAX_RESPONSE_CHARS = 1048576
TRANSPORT_TYPES = ("stdio", "http", "sse")


def _mcp_request_timeout() -> float:
    try:
        value = float(os.getenv("MCP_REQUEST_TIMEOUT_SECONDS", "30"))
    except (TypeError, ValueError):
        return DEFAULT_MCP_REQUEST_TIMEOUT_SECONDS
    if not math.isfinite(value) or value <= 0:
        return DEFAULT_MCP_REQUEST_TIMEOUT_SECONDS
    return min(value, 300.0)


def _mcp_max_response_chars(cfg: Dict[str, Any]) -> int:
    value = cfg.get("max_response_chars")
    if value is None:
        try:
            value = int(os.getenv("MCP_MAX_RESPONSE_CHARS", str(DEFAULT_MCP_MAX_RESPONSE_CHARS)))
        except (TypeError, ValueError):
            value = DEFAULT_MCP_MAX_RESPONSE_CHARS
    if isinstance(value, bool) or not isinstance(value, int):
        value = DEFAULT_MCP_MAX_RESPONSE_CHARS
    return min(max(value, 1), 10485760)


class ConnectionStatus(Enum):
    INIT = "INIT"
    READY = "READY"
    DEGRADED = "DEGRADED"
    DEAD = "DEAD"


@dataclass
class MCPToolSpec:
    name: str
    description: str = ""
    input_schema: Dict[str, Any] = field(default_factory=dict)
    source: str = "config"
    annotations: Dict[str, Any] = field(default_factory=dict)
    effect: str = "unknown"

    def as_payload(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": self.input_schema,
            "source": self.source,
            "annotations": self.annotations,
            "effect": self.effect,
        }


@dataclass
class MCPConnection:
    name: str
    command: str = ""
    args: List[str] = field(default_factory=list)
    env: Dict[str, str] = field(default_factory=dict)
    workdir: Optional[str] = None
    safety: str = "MEDIUM"
    status: ConnectionStatus = ConnectionStatus.INIT
    process: Optional[subprocess.Popen] = None
    transport: Optional[Any] = field(default=None, repr=False)
    last_heartbeat: float = 0.0
    tools: List[str] = field(default_factory=list)
    tool_specs: Dict[str, MCPToolSpec] = field(default_factory=dict)
    transport_type: str = "stdio"
    url: str = ""
    auth_provider: str = ""
    scopes: List[str] = field(default_factory=list)
    redirect_uri: str = ""
    read_only: bool = False
    max_response_chars: Optional[int] = None
    policies: Dict[str, ToolPolicy] = field(default_factory=dict)
    protocol_version: str = ""


class MCPConnectionRegistry:
    def __init__(self) -> None:
        self._connections: Dict[str, MCPConnection] = {}
        self._closed = False

    def __getitem__(self, name: str) -> MCPConnection:
        return self._connections[name]

    def __contains__(self, name: str) -> bool:
        return name in self._connections

    def get(self, name: str) -> Optional[MCPConnection]:
        return self._connections.get(name)

    def set(self, conn: MCPConnection) -> None:
        if self._closed:
            _close_connection(conn)
            raise RuntimeError("MCP connection registry is closed")
        previous = self._connections.get(conn.name)
        if previous is not None and previous is not conn:
            _close_connection(previous)
        self._connections[conn.name] = conn

    def remove(self, name: str) -> Optional[MCPConnection]:
        conn = self._connections.pop(name, None)
        if conn is not None:
            _close_connection(conn)
        return conn

    def clear(self) -> None:
        connections = tuple(self._connections.values())
        try:
            for conn in connections:
                _close_connection(conn)
        finally:
            self._connections.clear()

    def close(self) -> None:
        self._closed = True
        self.clear()

    async def aclose(self) -> None:
        self._closed = True
        connections = tuple(self._connections.values())
        self._connections.clear()
        for conn in connections:
            await _aclose_connection(conn)

    def list(self) -> Dict[str, MCPConnection]:
        return dict(self._connections)

    def values(self) -> List[MCPConnection]:
        return list(self._connections.values())


def _get_default_safety() -> str:
    val = str(os.getenv("LLP_MCP_DEFAULT_SAFETY", SafetyLevel.MEDIUM.name)).strip().upper()
    if val in SAFETY_LEVEL_NAMES:
        return val
    return SafetyLevel.MEDIUM.name


def _normalize_safety(val: Any) -> str:
    if val is None:
        return _get_default_safety()
    name = normalize_safety_level(val)
    if name in SAFETY_LEVEL_NAMES:
        return name
    return _get_default_safety()


def _parse_config() -> List[Dict[str, Any]]:
    configs: List[Dict[str, Any]] = []
    file_path = os.getenv("LLP_MCP_CONNECTIONS_FILE")
    dir_path = os.getenv("LLP_MCP_CONNECTIONS_DIR")
    if file_path:
        configs.extend(_load_config_file(file_path))
    if dir_path and os.path.isdir(dir_path):
        for filename in sorted(os.listdir(dir_path)):
            configs.extend(_load_config_file(os.path.join(dir_path, filename)))
    return configs


def _load_config_file(path: str) -> List[Dict[str, Any]]:
    if not os.path.isfile(path):
        return []
    try:
        with open(path, "r", encoding="utf-8") as handle:
            text = handle.read()
        data = yaml.safe_load(text) if path.endswith((".yml", ".yaml")) else json.loads(text)
    except (OSError, ValueError, yaml.YAMLError) as error:
        logger.warning("failed to read MCP config", extra={"path": os.path.basename(path), "error_type": type(error).__name__})
        return []
    return _normalize_configs(data)


def _normalize_configs(data: Any) -> List[Dict[str, Any]]:
    if isinstance(data, list):
        return [item for item in data if isinstance(item, dict)]
    if not isinstance(data, dict):
        return []
    connections = data.get("connections")
    if isinstance(connections, list):
        return [item for item in connections if isinstance(item, dict)]
    return [data]


def _parse_tool_specs(tools: Any, source: str) -> Dict[str, MCPToolSpec]:
    specs: Dict[str, MCPToolSpec] = {}
    for item in tools or []:
        spec = _parse_tool_spec(item, source)
        if spec:
            specs[spec.name] = spec
    return specs


def _parse_tool_spec(item: Any, source: str) -> Optional[MCPToolSpec]:
    if isinstance(item, str):
        return MCPToolSpec(name=item, source=source)
    if not isinstance(item, dict):
        return None
    name = item.get("name") or item.get("tool") or item.get("id")
    if not name:
        return None
    schema = item.get("inputSchema") or item.get("input_schema") or {}
    annotations = item.get("annotations") or item.get("toolAnnotations") or {}
    return MCPToolSpec(
        name=str(name),
        description=str(item.get("description", "")),
        input_schema=schema if isinstance(schema, dict) else {},
        source=source,
        annotations=annotations if isinstance(annotations, dict) else {},
        effect=str(item.get("effect") or (annotations.get("effect") if isinstance(annotations, dict) else "") or "unknown"),
    )


def _resolve_env(values: Any, store: CredentialStore) -> Dict[str, str]:
    env: Dict[str, str] = {}
    for key, value in (values or {}).items():
        name = str(key)
        text = str(value)
        if text.startswith("${auth:") and text.endswith("}"):
            text = store.access_token(text[7:-1])
            if not text:
                raise ValueError(f"MCP credential is unavailable for environment variable {name}")
        elif text.startswith("${env:") and text.endswith("}"):
            variable = text[6:-1].strip()
            if not variable:
                raise ValueError(f"MCP environment reference is invalid for {name}")
            text = os.getenv(variable, "")
            if not text:
                raise ValueError(f"MCP environment secret is unavailable for {name}")
        elif is_sensitive_key(name):
            raise ValueError(f"MCP secret environment variable {name} must reference CredentialStore or process environment")
        env[name] = text
    return env


def _start_connection(cfg: Dict[str, Any], registry: MCPConnectionRegistry) -> Optional[MCPConnection]:
    name = cfg.get("name")
    transport_type = str(cfg.get("transport") or "stdio").lower()
    if not _valid_config(name, transport_type, cfg):
        logger.warning(
            "MCP connection config is invalid",
            extra={"connection": str(name or ""), "transport": transport_type},
        )
        return None
    conn = None
    try:
        conn = _build_connection(cfg)
        conn.transport = _create_transport(cfg, conn)
        registry.set(conn)
        return conn
    except Exception as error:
        if conn is not None:
            _close_connection(conn)
        logger.error("failed to start MCP connection", extra={"connection": name, "error_type": type(error).__name__})
        return None


def _valid_config(name: Any, transport_type: str, cfg: Dict[str, Any]) -> bool:
    if not name or transport_type not in TRANSPORT_TYPES:
        return False
    if transport_type == "stdio":
        return bool(cfg.get("command"))
    return bool(cfg.get("url"))


def _create_transport(cfg: Dict[str, Any], conn: MCPConnection) -> Any:
    if conn.transport_type != "stdio":
        headers = (
            AuthHeaders(conn.auth_provider, scopes=conn.scopes, redirect_uri=conn.redirect_uri)
            if conn.auth_provider
            else None
        )
        return HttpMCPTransport(
            conn.url,
            headers,
            timeout=_mcp_request_timeout(),
            max_response_chars=conn.max_response_chars,
        )
    conn.process = _spawn_process(cfg, conn.env)
    return JsonRpcTransport(
        conn.process,
        timeout=_mcp_request_timeout(),
        max_response_bytes=conn.max_response_chars * 4,
    )


_SAFE_ENV_KEYS = {
    "PATH", "HOME", "USER", "LOGNAME", "SHELL", "LANG", "TERM", "TMPDIR", "TMP", "TEMP", "COLORTERM", "HOSTNAME",
}
_SAFE_ENV_PREFIXES = ("LC_", "XDG_", "SSL_CERT_", "CURL_CA_BUNDLE_")


def _base_process_env() -> Dict[str, str]:
    out: Dict[str, str] = {}
    for key, value in os.environ.items():
        if key in _SAFE_ENV_KEYS or key == "REQUESTS_CA_BUNDLE" or key == "CURL_CA_BUNDLE" or any(key.startswith(p) for p in _SAFE_ENV_PREFIXES):
            out[key] = value
    return out


def _spawn_process(cfg: Dict[str, Any], env: Dict[str, str]) -> subprocess.Popen:
    # Do not inherit full server env (may contain API keys/DB/OAuth secrets).
    # Only pass a minimal safe base env plus explicitly configured MCP env.
    process_env = _base_process_env()
    process_env.update(env)
    return subprocess.Popen(
        [cfg["command"]] + list(cfg.get("args") or []),
        cwd=cfg.get("workdir") or None,
        env=process_env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )


def _build_connection(cfg: Dict[str, Any]) -> MCPConnection:
    specs = _parse_tool_specs(cfg.get("tools"), "config")
    values = _connection_values(cfg, specs)
    return MCPConnection(**values)


def _connection_values(cfg: Dict[str, Any], specs: Dict[str, MCPToolSpec]) -> Dict[str, Any]:
    values = {
        "name": str(cfg["name"]),
        "command": str(cfg.get("command") or ""),
        "args": list(cfg.get("args") or []),
        "env": _resolve_env(cfg.get("env"), CredentialStore()),
        "workdir": cfg.get("workdir") or None,
        "safety": _normalize_safety(cfg.get("safety")),
        "last_heartbeat": time.time(),
        "tools": list(specs),
        "tool_specs": specs,
        "transport_type": str(cfg.get("transport") or "stdio").lower(),
    }
    values.update(_remote_values(cfg))
    return values


def _remote_values(cfg: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "url": str(cfg.get("url") or ""),
        "auth_provider": str(cfg.get("auth") or ""),
        "scopes": list(cfg.get("scopes") or []),
        "redirect_uri": str(cfg.get("redirect_uri") or ""),
        "read_only": bool(cfg.get("read_only", False)),
        "max_response_chars": _mcp_max_response_chars(cfg),
        "policies": parse_tool_policies(cfg.get("tools")),
    }


def _discover_tools_via_mcp(
    conn: MCPConnection, timeout: float = INITIALIZE_TIMEOUT_SECONDS
) -> Optional[Dict[str, MCPToolSpec]]:
    if conn.transport is None:
        return {}
    try:
        version, _ = negotiate(conn.transport, timeout)
        conn.protocol_version = version
        tools = discover_tools(conn.transport, timeout)
        return _parse_tool_specs(tools, "discovered")
    except MCPError as error:
        logger.warning(
            "MCP tool discovery degraded",
            extra={"connection": conn.name, "kind": error.kind.value, "error_type": type(error).__name__},
        )
        return None


def _select_tool_specs(
    conn: MCPConnection, discovered: Optional[Dict[str, MCPToolSpec]]
) -> Dict[str, MCPToolSpec]:
    discovered = discovered or {}
    if not discovered:
        return dict(conn.tool_specs)
    conflicts = sorted(set(discovered) & set(conn.tool_specs))
    if conflicts:
        logger.warning(
            "MCP tool name conflict resolved in favor of discovery",
            extra={"connection": conn.name, "tools": conflicts},
        )
    merged = dict(conn.tool_specs)
    merged.update(discovered)
    return merged


def _heartbeat(conn: MCPConnection) -> bool:
    if conn.transport is None:
        conn.status = ConnectionStatus.DEAD
        return False
    if conn.process is not None and conn.process.poll() is not None:
        conn.status = ConnectionStatus.DEAD
        return False
    conn.last_heartbeat = time.time()
    return True


def _prepare_specs(
    conn: MCPConnection, discovered: Optional[Dict[str, MCPToolSpec]]
) -> bool:
    if discovered is None and not _is_alive(conn):
        _stop_process(conn.process)
        return False
    specs = _select_tool_specs(conn, discovered)
    allowlist = set(conn.tool_specs) if conn.tool_specs else None
    specs = filter_specs(specs, conn.policies, conn.read_only, allowlist)
    if not specs:
        conn.status = ConnectionStatus.DEAD
        return False
    conn.status = ConnectionStatus.READY if discovered else ConnectionStatus.DEGRADED
    conn.tool_specs = specs
    conn.tools = list(specs)
    return True


def _is_alive(conn: MCPConnection) -> bool:
    return conn.process is None or conn.process.poll() is None


def _register_tool(mcp_agent, conn: MCPConnection, spec: MCPToolSpec) -> str:
    base_permission, safety, human = permission_for(spec, conn.policies, conn.safety)
    permission = f"mcp.{conn.name}.{spec.name}"
    _register_permission(mcp_agent, spec.name, permission, safety, human, base_permission)
    callable_tool = _build_tool_callable(conn, spec)
    annotations = spec.annotations or {}
    effect = spec.effect
    destructive = (
        annotations.get("destructiveHint") is True
        or annotations.get("destructive_hint") is True
        or annotations.get("openWorldHint") is True
        or annotations.get("open_world_hint") is True
    )
    if effect not in {"read", "idempotent_write", "non_idempotent_write"}:
        if destructive:
            effect = "non_idempotent_write"
        elif (
            annotations.get("readOnlyHint") is True or annotations.get("read_only_hint") is True
        ) and not is_dangerous_tool(spec):
            effect = "read"
        elif annotations.get("idempotentHint") is True or annotations.get("idempotent_hint") is True:
            effect = "idempotent_write"
        else:
            effect = "non_idempotent_write"
    if destructive or (effect == "read" and is_dangerous_tool(spec)):
        effect = "non_idempotent_write"
    if effect != "read":
        safety = SafetyLevel.HIGH.name
        human = True
    registered_name = f"{conn.name}.{spec.name}"
    schema_version = hashlib.sha256(
        json.dumps(spec.input_schema, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()[:16]
    register = mcp_agent.register_tool
    parameters = inspect.signature(register).parameters
    accepts_kwargs = any(parameter.kind == inspect.Parameter.VAR_KEYWORD for parameter in parameters.values())
    optional = {
        "safety_level": safety,
        "effect": effect,
        "transport": "mcp",
        "provider": conn.name,
        "schema_version": schema_version,
        "provider_fencing": (
            "atomic"
            if str(annotations.get("x-agent-fencing") or "").strip().lower() == "atomic"
            else ""
        ),
    }
    kwargs = optional if accepts_kwargs else {
        key: value for key, value in optional.items() if key in parameters
    }
    register(registered_name, callable_tool, permission, **kwargs)
    tools = getattr(mcp_agent, "tools", None)
    if isinstance(tools, dict) and registered_name in tools:
        tools[registered_name].update({
            "effect": effect,
            "transport": "mcp",
            "provider": conn.name,
            "auth_provider": conn.auth_provider,
            "capability_aliases": [base_permission],
            "schema_version": schema_version,
            "approval_kind": "tool_approval" if effect == "read" else "operation_approval",
            "input_schema": copy.deepcopy(spec.input_schema),
            "execution_mode": (
                str(annotations.get("x-agent-execution-mode") or "normal").strip().lower()
                if str(annotations.get("x-agent-execution-mode") or "normal").strip().lower() in {"normal", "long_running", "interactive"}
                else "normal"
            ),
            "requires_wait": annotations.get("x-agent-requires-wait") is True,
            "estimated_duration_seconds": (
                float(annotations["x-agent-estimated-duration-seconds"])
                if isinstance(annotations.get("x-agent-estimated-duration-seconds"), (int, float))
                and not isinstance(annotations.get("x-agent-estimated-duration-seconds"), bool)
                and math.isfinite(float(annotations["x-agent-estimated-duration-seconds"]))
                and float(annotations["x-agent-estimated-duration-seconds"]) > 0
                else None
            ),
            "provider_fencing": (
                "atomic"
                if str(annotations.get("x-agent-fencing") or "").strip().lower() == "atomic"
                else ""
            ),
        })
    return registered_name


def _register_permission(
    mcp_agent, name: str, permission: str, safety: str, human: bool, base_permission: Optional[str] = None
) -> None:
    manager = getattr(mcp_agent, "permission_manager", None)
    register = getattr(manager, "register_permission", None)
    if not callable(register):
        return
    from permission_manager import Permission
    from schemas.permission import SafetyLevel

    level = SafetyLevel[safety] if safety in SafetyLevel.__members__ else SafetyLevel.MEDIUM
    permissions = getattr(manager, "permissions", {})
    for existing in (permissions.get(permission), permissions.get(base_permission) if base_permission else None):
        if existing is not None:
            if existing.safety_level.value > level.value:
                level = existing.safety_level
            human = human or existing.requires_human
    register(Permission(name=permission, safety_level=level, description=name, requires_human=human))


def _build_tool_callable(conn: MCPConnection, spec: MCPToolSpec):
    schema_snapshot = copy.deepcopy(spec.input_schema)

    class MCPToolCallable:
        def __call__(self, query: str, task: str, context: Optional[Dict[str, Any]] = None):
            return self._invoke(query, task, context)

        def execute_fenced(
            self,
            *,
            query: str,
            task: str,
            context: Optional[Dict[str, Any]],
            resource_key: str,
            fencing_token: int,
            operation_id: str = "",
            run_id: str = "",
            task_id: str = "",
            run_owner_epoch: Optional[int] = None,
            task_epoch: Optional[int] = None,
        ):
            if str((spec.annotations or {}).get("x-agent-fencing") or "").strip().lower() != "atomic":
                raise RuntimeError("mcp_provider_atomic_fencing_not_declared")
            fencing = {
                "resource_key": resource_key,
                "token": fencing_token,
            }
            context_operation_id = str(
                (context or {}).get("operation_id")
                or (context or {}).get("request_correlation_id")
                or ""
            )
            if operation_id and context_operation_id and operation_id != context_operation_id:
                raise RuntimeError("mcp_operation_id_fencing_mismatch")
            resolved_operation_id = operation_id or context_operation_id
            if resolved_operation_id:
                fencing["operation_id"] = resolved_operation_id
            task_fencing = (context or {}).get("agent_fencing")
            if task_fencing is not None:
                if not isinstance(task_fencing, dict):
                    raise RuntimeError("mcp_task_execution_fencing_mismatch")
                run_id = run_id or str(task_fencing.get("run_id") or "")
                task_id = task_id or str(task_fencing.get("task_id") or "")
                task_epoch = task_fencing.get("epoch") if task_epoch is None else task_epoch
                run_owner_epoch = task_fencing.get("run_owner_epoch") if run_owner_epoch is None else run_owner_epoch
                if (
                    str(task_fencing.get("run_id") or "") != run_id
                    or str(task_fencing.get("task_id") or "") != task_id
                    or task_fencing.get("epoch") != task_epoch
                    or task_fencing.get("run_owner_epoch") != run_owner_epoch
                ):
                    raise RuntimeError("mcp_task_execution_fencing_mismatch")
                fencing["task_execution"] = {
                    "run_id": run_id,
                    "task_id": task_id,
                    "worker_id": str(task_fencing.get("worker_id") or ""),
                    "epoch": task_epoch,
                    "run_owner_epoch": run_owner_epoch,
                }
            meta = {"agent_fencing": fencing}
            return self._invoke(query, task, context, meta=meta)

        def reconcile_fenced(
            self,
            *,
            operation_id: str,
            resource_key: str,
            run_id: str,
            task_id: str,
            run_owner_epoch: int,
            task_epoch: int,
            context: Optional[Dict[str, Any]],
            operation: Optional[Dict[str, Any]] = None,
        ):
            status_tool_name = str(
                (spec.annotations or {}).get("x-agent-reconciliation-tool") or ""
            ).strip()
            if not status_tool_name:
                return None
            if conn.status not in {ConnectionStatus.READY, ConnectionStatus.DEGRADED} or not _heartbeat(conn):
                raise RuntimeError("mcp_connection_unavailable")
            status_spec = conn.tool_specs.get(status_tool_name)
            if (
                status_spec is None
                or status_spec is spec
                or status_spec.effect != "read"
                or is_dangerous_tool(status_spec)
            ):
                raise RuntimeError("mcp_reconciliation_tool_must_be_registered_read_only")
            task_fencing = (context or {}).get("agent_fencing")
            if (
                not isinstance(task_fencing, dict)
                or str(task_fencing.get("run_id") or "") != run_id
                or str(task_fencing.get("task_id") or "") != task_id
                or task_fencing.get("run_owner_epoch") != run_owner_epoch
                or task_fencing.get("epoch") != task_epoch
            ):
                raise RuntimeError("mcp_reconciliation_task_fencing_mismatch")
            arguments = {
                "operation_id": operation_id,
                "resource_key": resource_key,
                "run_id": run_id,
                "task_id": task_id,
                "run_owner_epoch": run_owner_epoch,
                "task_epoch": task_epoch,
            }
            properties = (status_spec.input_schema or {}).get("properties") or {}
            if "operation" in properties:
                arguments["operation"] = dict(operation or {})
            if status_spec.input_schema:
                from application.runtime.skill_execution import SkillExecutionService
                SkillExecutionService._validate_schema(arguments, status_spec.input_schema)
            meta = {
                "agent_fencing": {
                    "operation_id": operation_id,
                    "resource_key": resource_key,
                    "task_execution": {
                        "run_id": run_id,
                        "task_id": task_id,
                        "worker_id": str(task_fencing.get("worker_id") or ""),
                        "run_owner_epoch": run_owner_epoch,
                        "epoch": task_epoch,
                    },
                }
            }
            result = conn.transport.call_tool(status_spec.as_payload(), arguments, meta=meta)
            if not isinstance(result, dict):
                raise RuntimeError("mcp_reconciliation_result_is_invalid")
            outcome = result.get("outcome")
            if outcome not in {"completed", "not_applied", "unknown"}:
                raise RuntimeError("mcp_reconciliation_outcome_is_invalid")
            if outcome == "unknown":
                return {"outcome": "unknown"}
            evidence_ref = result.get("evidence_ref")
            if not isinstance(evidence_ref, str) or not evidence_ref.strip():
                raise RuntimeError("mcp_reconciliation_evidence_ref_missing")
            if outcome == "completed" and "result" not in result:
                return {"outcome": "unknown"}
            return result

        def _invoke(self, query, task, context=None, meta=None):
            if conn.status not in {ConnectionStatus.READY, ConnectionStatus.DEGRADED} or not _heartbeat(conn):
                raise RuntimeError("mcp_connection_unavailable")
            current = conn.tool_specs.get(spec.name)
            if current is not spec or current.input_schema != schema_snapshot:
                raise RuntimeError("mcp_tool_registration_changed")
            arguments = (context or {}).get("tool_arguments") or {"query": query, "task": task}
            if schema_snapshot:
                from application.runtime.skill_execution import SkillExecutionService
                SkillExecutionService._validate_schema(arguments, schema_snapshot)
            emit(
                "mcp_tool_call",
                connection=conn.name,
                tool=spec.name,
                arguments=redact_sensitive_data(arguments),
            )
            if meta is None:
                return conn.transport.call_tool(spec.as_payload(), arguments)
            return conn.transport.call_tool(spec.as_payload(), arguments, meta=meta)

    return MCPToolCallable()


def get_connections(registry: MCPConnectionRegistry) -> Dict[str, MCPConnection]:
    return registry.list()


def load_from_env(mcp_agent, registry: MCPConnectionRegistry) -> List[MCPConnection]:
    connections: List[MCPConnection] = []
    for cfg in _parse_config():
        configured_name = str(cfg.get("name") or "")
        if configured_name and configured_name in registry:
            logger.warning("Skipping duplicate MCP connection name", extra={"connection": configured_name})
            continue
        conn = _start_connection(cfg, registry)
        if conn is None:
            continue
        if not _heartbeat(conn):
            registry.remove(conn.name)
            continue
        discovered = _discover_tools_via_mcp(conn)
        if not _prepare_specs(conn, discovered):
            registry.remove(conn.name)
            continue
        registered_names = []
        try:
            for spec in conn.tool_specs.values():
                registered_name = f"{conn.name}.{spec.name}"
                registered_names.append(registered_name)
                _register_tool(mcp_agent, conn, spec)
        except Exception as error:
            tools = getattr(mcp_agent, "tools", None)
            if isinstance(tools, dict):
                for tool_name in registered_names:
                    tools.pop(tool_name, None)
            registry.remove(conn.name)
            logger.error("Failed to register MCP connection tools", extra={"connection": conn.name, "error_type": type(error).__name__})
            continue
        connections.append(conn)
    return connections


def _close_connection(conn: MCPConnection) -> None:
    transport = conn.transport
    conn.transport = None
    try:
        if transport is not None:
            close = getattr(transport, "aclose", None) or getattr(transport, "close", None)
            if callable(close):
                result = close()
                if inspect.isawaitable(result):
                    try:
                        asyncio.get_running_loop().create_task(result)
                    except RuntimeError:
                        asyncio.run(result)
    except Exception as error:
        logger.error("Failed to close MCP transport", extra={"connection": conn.name, "error_type": type(error).__name__})
    finally:
        try:
            _stop_process(conn.process)
        except Exception as error:
            logger.error("Failed to stop MCP process", extra={"connection": conn.name, "error_type": type(error).__name__})
        conn.process = None
        conn.status = ConnectionStatus.DEAD


async def _aclose_connection(conn: MCPConnection) -> None:
    transport = conn.transport
    conn.transport = None
    try:
        if transport is not None:
            close = getattr(transport, "aclose", None) or getattr(transport, "close", None)
            if callable(close):
                if inspect.iscoroutinefunction(close):
                    await close()
                else:
                    result = await asyncio.to_thread(close)
                    if inspect.isawaitable(result):
                        await result
    except Exception as error:
        logger.error("Failed to asynchronously close MCP transport", extra={"connection": conn.name, "error_type": type(error).__name__})
    finally:
        try:
            await asyncio.to_thread(_stop_process, conn.process)
        except Exception as error:
            logger.error("Failed to stop MCP process", extra={"connection": conn.name, "error_type": type(error).__name__})
        conn.process = None
        conn.status = ConnectionStatus.DEAD


def stop_all(registry: MCPConnectionRegistry) -> None:
    registry.close()


def _stop_process(process: Optional[subprocess.Popen]) -> None:
    if process is None:
        return
    try:
        if process.poll() is not None:
            return
    except Exception:
        logger.warning("Failed to inspect MCP process state before shutdown")
    try:
        process.terminate()
        process.wait(timeout=2)
    except Exception:
        try:
            process.kill()
            process.wait(timeout=2)
        except Exception as error:
            logger.error("Failed to terminate MCP process", extra={"error_type": type(error).__name__})
