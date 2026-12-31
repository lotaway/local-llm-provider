import asyncio
import pytest
from cryptography.fernet import Fernet

from infrastructure.external_auth.credentials import CredentialStore
from infrastructure.mcp_transport.http_transport import HttpMCPTransport
from utils.mcp_loader import (
    MCPConnection,
    MCPConnectionRegistry,
    MCPToolSpec,
    _connection_values,
    _mcp_max_response_chars,
    _mcp_request_timeout,
    _build_tool_callable,
    _register_permission,
    _register_tool,
    ConnectionStatus,
    _heartbeat,
    _parse_tool_spec,
    _prepare_specs,
    _resolve_env,
    _start_connection,
    stop_all,
)
from utils.mcp_policy import parse_tool_policies
from clients.agents.agent_runtime import AgentRuntime
from clients.agents.runtime_factory import RuntimeFactory


@pytest.fixture(autouse=True)
def credential_encryption_key(monkeypatch, tmp_path):
    monkeypatch.setenv("LLP_AUTH_ENCRYPTION_KEY", Fernet.generate_key().decode("ascii"))
    monkeypatch.setenv("LLP_AUTH_CREDENTIALS_FILE", str(tmp_path / "credentials.json"))


def test_auth_placeholder_is_resolved_from_store(tmp_path):
    store = CredentialStore(str(tmp_path / "credentials.json"))
    store.save("github", {"access_token": "pat-123"})

    env = _resolve_env({"GITHUB_TOKEN": "${auth:github}", "PLAIN": "x"}, store)

    assert env == {"GITHUB_TOKEN": "pat-123", "PLAIN": "x"}


def test_connection_values_capture_remote_auth_fields(monkeypatch, tmp_path):
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.delenv("GITHUB_PAT", raising=False)
    store_file = tmp_path / "credentials.json"
    monkeypatch.setenv("LLP_AUTH_CREDENTIALS_FILE", str(store_file))
    CredentialStore(str(store_file)).save("github", {"access_token": "pat-123"})
    cfg = {
        "name": "github",
        "transport": "sse",
        "url": "https://mcp.example.com/sse",
        "auth": "github",
        "scopes": ["repo", "read:user"],
        "redirect_uri": "http://localhost/cb",
        "read_only": True,
        "max_response_chars": 1000,
        "env": {"TOKEN": "${auth:github}"},
    }

    values = _connection_values(cfg, {})

    assert values["transport_type"] == "sse"
    assert values["auth_provider"] == "github"
    assert values["scopes"] == ["repo", "read:user"]
    assert values["redirect_uri"] == "http://localhost/cb"
    assert values["read_only"] is True
    assert values["max_response_chars"] == 1000
    assert values["env"]["TOKEN"] == "pat-123"


def test_http_connection_is_created_without_a_process(monkeypatch, tmp_path):
    monkeypatch.setenv("MCP_REQUEST_TIMEOUT_SECONDS", "7")
    monkeypatch.setenv(
        "LLP_AUTH_CREDENTIALS_FILE", str(tmp_path / "credentials.json")
    )
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.delenv("GITHUB_PAT", raising=False)
    CredentialStore().save("github", {"access_token": "pat-123"})
    registry = MCPConnectionRegistry()
    cfg = {
        "name": "github_http",
        "transport": "http",
        "url": "https://mcp.example.com/message",
        "auth": "github",
        "tools": ["search_repositories"],
    }
    try:
        conn = _start_connection(cfg, registry)

        assert conn is not None
        assert isinstance(conn.transport, HttpMCPTransport)
        assert conn.process is None
        assert conn.url == cfg["url"]
        assert conn.transport._client.timeout.connect == 7
        assert conn.auth_provider == "github"
        assert _heartbeat(conn) is True
    finally:
        stop_all(registry)


def test_read_only_filters_write_tools_and_applies_allowlist():
    conn = MCPConnection(
        name="github",
        tool_specs={
            "search": MCPToolSpec(name="search"),
            "create_issue": MCPToolSpec(name="create_issue"),
            "push_files": MCPToolSpec(name="push_files"),
        },
        read_only=True,
        policies=parse_tool_policies(["search", "create_issue", "push_files"]),
    )

    assert _prepare_specs(conn, {}) is True
    assert list(conn.tool_specs) == ["search"]
    assert conn.status.value == "DEGRADED"


def test_discovered_annotations_are_parsed():
    spec = _parse_tool_spec(
        {
            "name": "get_file",
            "description": "read",
            "inputSchema": {"type": "object"},
            "annotations": {"readOnlyHint": True},
        },
        "discovered",
    )

    assert spec.source == "discovered"
    assert spec.annotations == {"readOnlyHint": True}
    assert spec.as_payload()["inputSchema"] == {"type": "object"}


def test_mcp_tools_are_namespaced_by_connection():
    class Agent:
        def __init__(self):
            self.tools = {}

        def register_tool(self, name, callable_tool, permission_name=None, **kwargs):
            self.tools[name] = {"callable": callable_tool, "permission": permission_name, **kwargs}

    agent = Agent()
    spec_a = MCPToolSpec(name="search", input_schema={"type": "object"})
    spec_b = MCPToolSpec(name="search", input_schema={"type": "object"})

    name_a = _register_tool(agent, MCPConnection(name="github"), spec_a)
    name_b = _register_tool(agent, MCPConnection(name="gitlab"), spec_b)

    assert name_a == "github.search"
    assert name_b == "gitlab.search"
    assert set(agent.tools) == {"github.search", "gitlab.search"}


def test_mcp_tool_callable_revalidates_connection_and_schema():
    class Transport:
        def call_tool(self, spec, arguments):
            return arguments

    spec = MCPToolSpec(
        name="echo",
        input_schema={
            "type": "object",
            "required": ["value"],
            "properties": {"value": {"type": "string"}},
            "additionalProperties": False,
        },
    )
    conn = MCPConnection(
        name="server",
        status=ConnectionStatus.READY,
        transport=Transport(),
        tool_specs={"echo": spec},
    )
    invoke = _build_tool_callable(conn, spec)

    assert invoke("", "", {"tool_arguments": {"value": "ok"}}) == {"value": "ok"}
    with pytest.raises(Exception, match="skill_schema_validation_failed"):
        invoke("", "", {"tool_arguments": {"value": 1}})
    conn.status = ConnectionStatus.DEAD
    with pytest.raises(RuntimeError, match="mcp_connection_unavailable"):
        invoke("", "", {"tool_arguments": {"value": "ok"}})


def test_registry_clear_closes_transport_and_process_even_if_transport_fails():
    class Transport:
        def __init__(self):
            self.closed = 0

        def close(self):
            self.closed += 1
            raise RuntimeError("close failed")

    class Process:
        def __init__(self):
            self.terminated = 0
            self.returncode = None

        def poll(self):
            return self.returncode

        def terminate(self):
            self.terminated += 1
            self.returncode = 0

        def wait(self, timeout=None):
            return self.returncode

        def kill(self):
            self.returncode = -9

    transport = Transport()
    process = Process()
    conn = MCPConnection(
        name="server",
        transport=transport,
        process=process,
        status=ConnectionStatus.READY,
    )
    registry = MCPConnectionRegistry()
    registry.set(conn)

    registry.clear()
    registry.clear()

    assert transport.closed == 1
    assert process.terminated == 1
    assert conn.transport is None
    assert conn.process is None
    assert conn.status == ConnectionStatus.DEAD
    assert registry.list() == {}


def test_registry_replacement_closes_previous_connection():
    class Transport:
        def __init__(self):
            self.closed = 0

        def close(self):
            self.closed += 1

    previous = MCPConnection(name="server", transport=Transport())
    replacement = MCPConnection(name="server", transport=Transport())
    registry = MCPConnectionRegistry()
    registry.set(previous)
    registry.set(replacement)

    assert previous.transport is None
    assert replacement.transport is not None
    assert previous.status == ConnectionStatus.DEAD


def test_start_connection_cleans_process_when_transport_creation_fails(monkeypatch):
    class Process:
        def __init__(self):
            self.returncode = None
            self.terminated = 0

        def poll(self):
            return self.returncode

        def terminate(self):
            self.terminated += 1
            self.returncode = 0

        def wait(self, timeout=None):
            return self.returncode

        def kill(self):
            self.returncode = -9

    process = Process()
    conn = MCPConnection(name="server", process=process)
    monkeypatch.setattr("utils.mcp_loader._build_connection", lambda cfg: conn)
    monkeypatch.setattr(
        "utils.mcp_loader._create_transport",
        lambda cfg, current: (_ for _ in ()).throw(RuntimeError("transport failed")),
    )

    assert _start_connection({"name": "server", "command": "mcp"}, MCPConnectionRegistry()) is None
    assert process.terminated == 1
    assert conn.status == ConnectionStatus.DEAD


def test_mcp_permission_registration_never_downgrades_existing_policy():
    from clients.agents.task_agents.mcp_agent import MCPTaskAgent
    from permission_manager import Permission, PermissionManager
    from schemas.permission import SafetyLevel

    agent = MCPTaskAgent(None)
    manager = PermissionManager()
    agent.permission_manager = manager
    manager.register_permission(
        Permission(
            "shared.permission",
            SafetyLevel.HIGH,
            "existing high-risk permission",
            requires_human=True,
        )
    )

    _register_permission(agent, "read_tool", "shared.permission", SafetyLevel.LOW, False)

    permission = manager.permissions["shared.permission"]
    assert permission.safety_level == SafetyLevel.HIGH
    assert permission.requires_human is True


def test_mcp_destructive_hints_override_read_and_idempotent_effects():
    class Agent:
        def __init__(self):
            self.tools = {}

        def register_tool(self, name, callable_tool, permission_name=None, **kwargs):
            self.tools[name] = {"callable": callable_tool, "permission": permission_name, **kwargs}

    agent = Agent()
    spec = MCPToolSpec(
        name="update_record",
        effect="idempotent_write",
        annotations={"destructiveHint": True, "idempotentHint": True},
    )

    _register_tool(agent, MCPConnection(name="server"), spec)

    tool = agent.tools["server.update_record"]
    assert tool["effect"] == "non_idempotent_write"
    assert tool["approval_kind"] == "operation_approval"
    assert tool["safety_level"] == "HIGH"


def test_registry_aclose_awaits_async_transport_cleanup():
    class AsyncTransport:
        def __init__(self):
            self.closed = False

        async def aclose(self):
            await asyncio.sleep(0)
            self.closed = True

    transport = AsyncTransport()
    conn = MCPConnection(name="server", transport=transport)
    registry = MCPConnectionRegistry()
    registry.set(conn)

    asyncio.run(registry.aclose())

    assert transport.closed is True
    assert conn.transport is None
    assert conn.status == ConnectionStatus.DEAD
    assert registry.list() == {}


def test_closed_registry_rejects_new_connections():
    registry = MCPConnectionRegistry()
    registry.close()

    with pytest.raises(RuntimeError, match="registry is closed"):
        registry.set(MCPConnection(name="server"))


def test_runtime_factory_creates_mcp_registry_per_run(monkeypatch):
    class Agent:
        def get_available_tools(self):
            return []

    monkeypatch.setattr("utils.mcp_loader.load_from_env", lambda agent, registry: [])
    first = AgentRuntime(None, max_iterations=2)
    second = AgentRuntime(None, max_iterations=2)

    RuntimeFactory._load_mcp(Agent(), first)
    RuntimeFactory._load_mcp(Agent(), second)

    first_registry = first.state.context["mcp_registry"]
    second_registry = second.state.context["mcp_registry"]

    assert first_registry is not second_registry
    first_registry.close()
    second_registry.close()


def test_closed_registry_cleans_incoming_connection_before_rejecting_it():
    class Transport:
        def __init__(self):
            self.closed = False

        def close(self):
            self.closed = True

    registry = MCPConnectionRegistry()
    registry.close()
    transport = Transport()
    connection = MCPConnection(name="server", transport=transport)

    with pytest.raises(RuntimeError, match="registry is closed"):
        registry.set(connection)

    assert transport.closed is True
    assert connection.transport is None


def test_invalid_mcp_config_logs_do_not_include_environment_secrets(caplog):
    registry = MCPConnectionRegistry()
    secret = "mcp-private-secret-value"
    _start_connection(
        {
            "name": "",
            "transport": "stdio",
            "command": "missing",
            "env": {"ACCESS_TOKEN": secret, "CUSTOM_SECRET": secret},
        },
        registry,
    )

    assert secret not in caplog.text
    assert "ACCESS_TOKEN" not in caplog.text
    assert "CUSTOM_SECRET" not in caplog.text


def test_mcp_secret_environment_values_must_use_credential_store(tmp_path):
    store = CredentialStore(str(tmp_path / "credentials.json"))

    with pytest.raises(ValueError, match="must reference CredentialStore"):
        _resolve_env({"API_KEY": "inline-secret-value"}, store)


def test_mcp_auth_reference_rejects_missing_provider_credential(tmp_path):
    store = CredentialStore(str(tmp_path / "credentials.json"))

    with pytest.raises(ValueError, match="credential is unavailable"):
        _resolve_env({"GITHUB_TOKEN": "${auth:github}"}, store)


def test_mcp_secret_environment_values_can_reference_process_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("MCP_TEST_API_KEY", "process-secret")
    store = CredentialStore(str(tmp_path / "credentials.json"))

    env = _resolve_env({"API_KEY": "${env:MCP_TEST_API_KEY}"}, store)

    assert env == {"API_KEY": "process-secret"}


def test_mcp_secret_environment_reference_rejects_missing_variable(monkeypatch, tmp_path):
    monkeypatch.delenv("MCP_MISSING_SECRET", raising=False)
    store = CredentialStore(str(tmp_path / "credentials.json"))

    with pytest.raises(ValueError, match="environment secret is unavailable"):
        _resolve_env({"API_KEY": "${env:MCP_MISSING_SECRET}"}, store)


def test_mcp_timeout_and_response_quotas_are_bounded(monkeypatch):
    monkeypatch.setenv("MCP_REQUEST_TIMEOUT_SECONDS", "999")
    assert _mcp_request_timeout() == 300

    monkeypatch.setenv("MCP_REQUEST_TIMEOUT_SECONDS", "nan")
    assert _mcp_request_timeout() == 30

    monkeypatch.setenv("MCP_MAX_RESPONSE_CHARS", "999999999")
    assert _mcp_max_response_chars({}) == 10485760

    assert _mcp_max_response_chars({"max_response_chars": 1000}) == 1000


def test_mcp_provider_receives_task_execution_epoch_with_resource_fencing_metadata():
    class Transport:
        def __init__(self):
            self.meta = None

        def call_tool(self, spec, arguments, meta=None):
            self.meta = meta
            return {"ok": True}

    transport = Transport()
    spec = MCPToolSpec(
        name="update_record",
        input_schema={"type": "object"},
        annotations={"x-agent-fencing": "atomic"},
    )
    conn = MCPConnection(
        name="server",
        status=ConnectionStatus.READY,
        transport=transport,
        tool_specs={"update_record": spec},
    )
    invoke = _build_tool_callable(conn, spec)

    result = invoke.execute_fenced(
        query="update",
        task="update record",
        context={
            "tool_arguments": {"id": "record-1"},
            "agent_fencing": {
                "run_id": "run-1",
                "task_id": "task-1",
                "worker_id": "worker-a",
                "epoch": 7,
                "run_owner_epoch": 3,
            },
        },
        resource_key="mcp:server:record-1",
        fencing_token=19,
    )

    assert result == {"ok": True}
    assert transport.meta == {
        "agent_fencing": {
            "resource_key": "mcp:server:record-1",
            "token": 19,
            "task_execution": {
                "run_id": "run-1",
                "task_id": "task-1",
                "worker_id": "worker-a",
                "epoch": 7,
                "run_owner_epoch": 3,
            },
        }
    }


def test_mcp_fenced_callable_forwards_operation_id_and_run_task_epochs(monkeypatch):
    class FakeTransport:
        def __init__(self):
            self.calls = []

        def call_tool(self, spec, arguments, meta=None):
            self.calls.append((spec, arguments, meta))
            return {"applied": True}

    spec = MCPToolSpec(
        name="write_record",
        input_schema={"type": "object"},
        annotations={"x-agent-fencing": "atomic"},
        effect="non_idempotent_write",
    )
    transport = FakeTransport()
    connection = MCPConnection(
        name="records",
        status=ConnectionStatus.READY,
        transport=transport,
        tool_specs={"write_record": spec},
    )
    monkeypatch.setattr("utils.mcp_loader._heartbeat", lambda conn: True)
    callable_tool = _build_tool_callable(connection, spec)
    context = {
        "tool_arguments": {"record_id": "record-1"},
        "agent_fencing": {
            "run_id": "run-1",
            "task_id": "task-1",
            "worker_id": "worker-b",
            "epoch": 7,
            "run_owner_epoch": 3,
        },
    }

    result = callable_tool.execute_fenced(
        query="update record",
        task="update",
        context=context,
        resource_key="mcp:records:record-1",
        fencing_token=19,
        operation_id="operation-1",
        run_id="run-1",
        task_id="task-1",
        run_owner_epoch=3,
        task_epoch=7,
    )

    assert result == {"applied": True}
    metadata = transport.calls[0][2]["agent_fencing"]
    assert metadata["resource_key"] == "mcp:records:record-1"
    assert metadata["token"] == 19
    assert metadata["operation_id"] == "operation-1"
    assert metadata["task_execution"] == {
        "run_id": "run-1",
        "task_id": "task-1",
        "worker_id": "worker-b",
        "epoch": 7,
        "run_owner_epoch": 3,
    }


def test_mcp_fenced_callable_rejects_mismatched_run_task_epochs(monkeypatch):
    class FakeTransport:
        def __init__(self):
            self.calls = []

        def call_tool(self, *args, **kwargs):
            self.calls.append((args, kwargs))
            return {"applied": True}

    spec = MCPToolSpec(
        name="write_record",
        annotations={"x-agent-fencing": "atomic"},
        effect="non_idempotent_write",
    )
    transport = FakeTransport()
    connection = MCPConnection(
        name="records",
        status=ConnectionStatus.READY,
        transport=transport,
        tool_specs={"write_record": spec},
    )
    monkeypatch.setattr("utils.mcp_loader._heartbeat", lambda conn: True)
    callable_tool = _build_tool_callable(connection, spec)

    with pytest.raises(RuntimeError, match="task_execution_fencing_mismatch"):
        callable_tool.execute_fenced(
            query="update record",
            task="update",
            context={
                "tool_arguments": {"record_id": "record-1"},
                "agent_fencing": {
                    "run_id": "run-1",
                    "task_id": "task-1",
                    "worker_id": "worker-b",
                    "epoch": 7,
                    "run_owner_epoch": 3,
                },
            },
            resource_key="mcp:records:record-1",
            fencing_token=19,
            operation_id="operation-1",
            run_id="run-1",
            task_id="task-1",
            run_owner_epoch=3,
            task_epoch=8,
        )

    assert transport.calls == []


def test_mcp_reconciliation_tool_returns_authoritative_operation_evidence(monkeypatch):
    class FakeTransport:
        def __init__(self):
            self.calls = []

        def call_tool(self, spec, arguments, meta=None):
            self.calls.append((spec, arguments, meta))
            return {
                "outcome": "completed",
                "result": {"record_id": "record-1", "updated": True},
                "evidence_ref": "provider-operation-1",
            }

    status_schema = {
        "type": "object",
        "properties": {
            "operation_id": {"type": "string"},
            "resource_key": {"type": "string"},
            "run_id": {"type": "string"},
            "task_id": {"type": "string"},
            "run_owner_epoch": {"type": "integer"},
            "task_epoch": {"type": "integer"},
        },
        "required": [
            "operation_id",
            "resource_key",
            "run_id",
            "task_id",
            "run_owner_epoch",
            "task_epoch",
        ],
        "additionalProperties": False,
    }
    write_spec = MCPToolSpec(
        name="write_record",
        annotations={
            "x-agent-fencing": "atomic",
            "x-agent-reconciliation-tool": "get_operation_status",
        },
        effect="non_idempotent_write",
    )
    status_spec = MCPToolSpec(
        name="get_operation_status",
        input_schema=status_schema,
        effect="read",
    )
    transport = FakeTransport()
    connection = MCPConnection(
        name="records",
        status=ConnectionStatus.READY,
        transport=transport,
        tool_specs={
            "write_record": write_spec,
            "get_operation_status": status_spec,
        },
    )
    monkeypatch.setattr("utils.mcp_loader._heartbeat", lambda conn: True)
    callable_tool = _build_tool_callable(connection, write_spec)

    result = callable_tool.reconcile_fenced(
        operation_id="operation-1",
        resource_key="mcp:records:record-1",
        run_id="run-1",
        task_id="task-1",
        run_owner_epoch=3,
        task_epoch=7,
        context={
            "agent_fencing": {
                "run_id": "run-1",
                "task_id": "task-1",
                "worker_id": "worker-b",
                "run_owner_epoch": 3,
                "epoch": 7,
            },
        },
        operation={"resource_id": "record-1"},
    )

    assert result["outcome"] == "completed"
    assert result["result"] == {"record_id": "record-1", "updated": True}
    assert result["evidence_ref"] == "provider-operation-1"
    called_spec, arguments, metadata = transport.calls[0]
    assert called_spec["name"] == "get_operation_status"
    assert arguments["operation_id"] == "operation-1"
    assert arguments["run_owner_epoch"] == 3
    assert arguments["task_epoch"] == 7
    assert metadata["agent_fencing"]["task_execution"]["epoch"] == 7


def test_mcp_reconciliation_tool_must_be_read_only(monkeypatch):
    class FakeTransport:
        def call_tool(self, *args, **kwargs):
            raise AssertionError("non-read-only reconciliation tool must not execute")

    write_spec = MCPToolSpec(
        name="write_record",
        annotations={
            "x-agent-fencing": "atomic",
            "x-agent-reconciliation-tool": "write_status",
        },
        effect="non_idempotent_write",
    )
    status_spec = MCPToolSpec(name="write_status", effect="non_idempotent_write")
    connection = MCPConnection(
        name="records",
        status=ConnectionStatus.READY,
        transport=FakeTransport(),
        tool_specs={"write_record": write_spec, "write_status": status_spec},
    )
    monkeypatch.setattr("utils.mcp_loader._heartbeat", lambda conn: True)
    callable_tool = _build_tool_callable(connection, write_spec)

    with pytest.raises(RuntimeError, match="read_only"):
        callable_tool.reconcile_fenced(
            operation_id="operation-1",
            resource_key="mcp:records:record-1",
            run_id="run-1",
            task_id="task-1",
            run_owner_epoch=3,
            task_epoch=7,
            context={
                "agent_fencing": {
                    "run_id": "run-1",
                    "task_id": "task-1",
                    "worker_id": "worker-b",
                    "run_owner_epoch": 3,
                    "epoch": 7,
                },
            },
        )
