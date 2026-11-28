from typing import Any, Dict, List, Optional, Tuple

from utils.mcp_protocol import MCPError, MCPProtocolError

PREFERRED_VERSIONS = ("2025-03-26", "2024-11-05", "2024-10-07")
MAX_PAGES = 10
CLIENT_INFO = {"name": "local-llm-provider", "version": "1.0.0"}


def initialize_params(version: str) -> Dict[str, Any]:
    return {
        "protocolVersion": version,
        "capabilities": {},
        "clientInfo": dict(CLIENT_INFO),
    }


def negotiate(transport: Any, timeout: float) -> Tuple[str, Dict[str, Any]]:
    failures: List[str] = []
    for version in PREFERRED_VERSIONS:
        try:
            result = transport.request("initialize", initialize_params(version), timeout=timeout)
            transport.notify("notifications/initialized")
            return version, result
        except MCPError as error:
            if "protocol" not in str(error).lower():
                raise
            failures.append(str(error))
    raise MCPProtocolError(f"unsupported MCP protocol versions: {failures}")


def discover_tools(transport: Any, timeout: float, max_pages: int = MAX_PAGES) -> List[Dict[str, Any]]:
    tools: List[Dict[str, Any]] = []
    cursor: Optional[str] = None
    for _ in range(max_pages):
        params = {"cursor": cursor} if cursor else {}
        result = transport.request("tools/list", params, timeout=timeout)
        tools.extend(result.get("tools", []) if isinstance(result, dict) else [])
        cursor = result.get("nextCursor") if isinstance(result, dict) else None
        if not cursor:
            break
    return tools
