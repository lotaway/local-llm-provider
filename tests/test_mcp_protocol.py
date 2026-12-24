import json
import subprocess
import sys
import textwrap

import httpx
import textwrap

import pytest

from utils.mcp_loader import MCPConnection, MCPToolSpec, _select_tool_specs
from utils.mcp_protocol import (
    JsonRpcTransport,
    MCPTimeoutError,
    MCPRemoteError,
    MCPToolExecutionError,
    MCPValidationError,
)

SERVER_SCRIPT = textwrap.dedent(
    """
    import json
    import sys

    for line in sys.stdin:
        request = json.loads(line)
        if "id" not in request:
            continue
        method = request.get("method")
        if method == "initialize":
            result = {"protocolVersion": "2024-11-05"}
        elif method == "tools/list":
            result = {"tools": [{"name": f"tool-{index}"} for index in range(2000)]}
        elif method == "tools/call":
            name = request["params"]["name"]
            if name == "remote-error":
                response = {"jsonrpc": "2.0", "id": request["id"], "error": {"code": -32000, "message": "boom"}}
                sys.stdout.write(json.dumps(response))
                sys.stdout.flush()
                continue
            result = {"content": [{"type": "text", "text": str(request["params"]["arguments"])}], "isError": name == "fail"}
        else:
            result = {}
        response = {"jsonrpc": "2.0", "id": request["id"], "result": result}
        sys.stdout.write(json.dumps(response))
        sys.stdout.flush()
    """
)


@pytest.fixture
def transport():
    process = subprocess.Popen(
        [sys.executable, "-c", SERVER_SCRIPT],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    client = JsonRpcTransport(process, timeout=5, max_retries=0)
    yield client
    client.close()
    process.terminate()
    process.wait(timeout=5)


class TestJsonRpcTransport:
    def test_reads_large_json_without_newline_delimiters(self, transport):
        result = transport.request("tools/list", {})

        assert len(result["tools"]) == 2000
        assert result["tools"][-1]["name"] == "tool-1999"

    def test_calls_tool_with_validated_arguments(self, transport):
        spec = {
            "name": "echo",
            "inputSchema": {
                "required": ["query"],
                "properties": {"query": {"type": "string"}},
            },
        }

        result = transport.call_tool(spec, {"query": "hello"})

        assert result["isError"] is False

    def test_rejects_invalid_arguments_before_sending(self, transport):
        spec = {
            "name": "echo",
            "inputSchema": {
                "required": ["query"],
                "properties": {"query": {"type": "string"}},
            },
        }

        with pytest.raises(MCPValidationError):
            transport.call_tool(spec, {"query": 1})

    def test_classifies_remote_tool_errors(self, transport):
        with pytest.raises(MCPRemoteError) as error:
            transport.request("tools/call", {"name": "remote-error", "arguments": {}})

        assert error.value.kind.value == "TOOL_EXECUTION"

    def test_classifies_result_level_tool_failure(self, transport):
        with pytest.raises(MCPToolExecutionError):
            transport.call_tool({"name": "fail", "inputSchema": {}}, {})


class TestToolSpecPriority:
    def test_discovered_tools_override_config_conflicts(self):
        connection = MCPConnection(
            name="server",
            command="python",
            tool_specs={"shared": MCPToolSpec(name="shared", source="config"), "config-only": MCPToolSpec(name="config-only")},
        )
        discovered = {"shared": MCPToolSpec(name="shared", source="discovered")}

        selected = _select_tool_specs(connection, discovered)

        assert selected["shared"].source == "discovered"
        assert "config-only" in selected

    def test_config_tools_are_used_when_discovery_is_empty(self):
        connection = MCPConnection(
            name="server",
            command="python",
            tool_specs={"configured": MCPToolSpec(name="configured")},
        )

        selected = _select_tool_specs(connection, {})

        assert list(selected) == ["configured"]


def test_stdio_mcp_transport_carries_atomic_fencing_metadata():
    from unittest.mock import Mock

    transport = object.__new__(JsonRpcTransport)
    transport.request = Mock(return_value={"content": []})
    meta = {"agent_fencing": {"resource_key": "mcp:server:resource-1", "token": 9}}

    transport.call_tool(
        {"name": "write", "inputSchema": {"type": "object"}, "effect": "non_idempotent_write"},
        {"value": 1},
        meta=meta,
    )

    transport.request.assert_called_once_with(
        "tools/call",
        {"name": "write", "arguments": {"value": 1}, "_meta": meta},
        retryable=False,
    )


def test_http_mcp_transport_carries_atomic_fencing_metadata():
    from infrastructure.mcp_transport.http_transport import HttpMCPTransport

    captured = {}

    class Client:
        def post(self, url, **kwargs):
            captured["url"] = url
            captured["payload"] = kwargs["json"]
            return httpx.Response(
                200,
                json={"jsonrpc": "2.0", "id": 1, "result": {"content": []}},
            )

    transport = object.__new__(HttpMCPTransport)
    transport._url = "https://mcp.example.test"
    transport._headers_provider = lambda: {}
    transport._client = Client()
    transport._max_response_chars = None
    transport._session_header = "Mcp-Session-Id"
    transport._session_id = ""
    transport._request_id = 0
    meta = {"agent_fencing": {"resource_key": "mcp:server:resource-1", "token": 9}}

    transport.call_tool(
        {"name": "write", "inputSchema": {"type": "object"}},
        {"value": 1},
        meta=meta,
    )

    assert captured["payload"]["params"]["_meta"] == meta


def test_mcp_tool_callable_passes_fencing_metadata_to_provider(monkeypatch):
    from types import SimpleNamespace

    import utils.mcp_loader as loader

    class ProviderTransport:
        def __init__(self):
            self.meta = None

        def call_tool(self, tool_spec, arguments, meta=None):
            self.meta = meta
            return {"content": []}

    spec = MCPToolSpec(
        name="write",
        input_schema={"type": "object"},
        annotations={"x-agent-fencing": "atomic"},
        effect="non_idempotent_write",
    )
    transport = ProviderTransport()
    connection = SimpleNamespace(
        name="server",
        status=loader.ConnectionStatus.READY,
        tool_specs={"write": spec},
        transport=transport,
    )
    monkeypatch.setattr(loader, "_heartbeat", lambda conn: True)
    tool = loader._build_tool_callable(connection, spec)

    tool.execute_fenced(
        query="",
        task="write",
        context={"tool_arguments": {"resource": "file-1"}, "operation_id": "operation-1"},
        resource_key="mcp:server:file-1",
        fencing_token=12,
    )

    assert transport.meta == {
        "agent_fencing": {
            "resource_key": "mcp:server:file-1",
            "token": 12,
            "operation_id": "operation-1",
        }
    }


def test_mcp_provider_fencing_annotation_reaches_callable_registration(monkeypatch):
    from types import SimpleNamespace

    import utils.mcp_loader as loader

    class Agent:
        def __init__(self):
            self.tools = {}
            self.permission_manager = None

        def register_tool(self, name, callable_tool, permission, **kwargs):
            self.tools[name] = {"callable": callable_tool, **kwargs}

    spec = MCPToolSpec(
        name="write",
        effect="non_idempotent_write",
        annotations={"x-agent-fencing": "atomic"},
        input_schema={"type": "object"},
    )
    connection = SimpleNamespace(
        name="server",
        policies={},
        safety={},
        auth_provider="",
        tool_specs={"write": spec},
    )
    monkeypatch.setattr(loader, "permission_for", lambda *args: ("mcp.write", "HIGH", True))
    monkeypatch.setattr(loader, "_register_permission", lambda *args: None)
    monkeypatch.setattr(loader, "_build_tool_callable", lambda *args: object())

    agent = Agent()
    loader._register_tool(agent, connection, spec)

    assert agent.tools["server.write"]["provider_fencing"] == "atomic"


def test_unknown_mcp_tool_calls_disable_automatic_transport_retries():
    from unittest.mock import Mock

    transport = object.__new__(JsonRpcTransport)
    transport.request = Mock(return_value={"content": []})

    transport.call_tool({"name": "write", "inputSchema": {"type": "object"}}, {})

    transport.request.assert_called_once_with(
        "tools/call",
        {"name": "write", "arguments": {}},
        retryable=False,
    )


def test_non_retryable_mcp_request_attempts_only_once():
    from unittest.mock import Mock

    transport = object.__new__(JsonRpcTransport)
    transport._max_retries = 3
    transport._request_once = Mock(side_effect=MCPTimeoutError("timeout"))

    with pytest.raises(MCPTimeoutError):
        transport.request("tools/call", {}, retryable=False)

    assert transport._request_once.call_count == 1


@pytest.mark.parametrize("effect", ["read", "idempotent_write"])
def test_explicitly_retryable_mcp_effects_keep_transport_retries(effect):
    from unittest.mock import Mock

    transport = object.__new__(JsonRpcTransport)
    transport.request = Mock(return_value={"content": []})

    transport.call_tool(
        {"name": "safe", "inputSchema": {"type": "object"}, "effect": effect},
        {},
    )

    transport.request.assert_called_once_with(
        "tools/call",
        {"name": "safe", "arguments": {}},
        retryable=True,
    )


def test_non_idempotent_mcp_effect_disables_transport_retries():
    from unittest.mock import Mock

    transport = object.__new__(JsonRpcTransport)
    transport.request = Mock(return_value={"content": []})

    transport.call_tool(
        {
            "name": "write",
            "inputSchema": {"type": "object"},
            "effect": "non_idempotent_write",
        },
        {},
    )

    transport.request.assert_called_once_with(
        "tools/call",
        {"name": "write", "arguments": {}},
        retryable=False,
    )


def test_json_rpc_transport_rejects_invalid_response_size_limit():
    from types import SimpleNamespace

    process = SimpleNamespace(stdin=object(), stdout=object(), stderr=object())

    with pytest.raises(ValueError, match="response size limit"):
        JsonRpcTransport(process, max_response_bytes=100)


def test_json_rpc_transport_stops_reading_oversized_responses():
    import io
    import threading
    from queue import Queue
    from types import SimpleNamespace

    transport = object.__new__(JsonRpcTransport)
    import json
    transport._decoder = json.JSONDecoder()
    transport._process = SimpleNamespace(stdout=io.BytesIO(b'{"id":1,"result":"oversized"}'))
    transport._buffer = b""
    transport._buffer_lock = threading.Lock()
    transport._responses = {1: Queue(maxsize=1)}
    transport._responses_lock = threading.Lock()
    transport._running = True
    transport._max_response_bytes = 8

    transport._read_loop()

    response = transport._responses[1].get_nowait()
    assert response["error"]["message"] == "mcp response exceeds configured size"
    assert transport._running is False
