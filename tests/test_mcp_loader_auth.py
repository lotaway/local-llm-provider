from infrastructure.external_auth.credentials import CredentialStore
from infrastructure.mcp_transport.http_transport import HttpMCPTransport
from utils.mcp_loader import (
    MCPConnection,
    MCPConnectionRegistry,
    MCPToolSpec,
    _connection_values,
    _heartbeat,
    _parse_tool_spec,
    _prepare_specs,
    _resolve_env,
    _start_connection,
    stop_all,
)
from utils.mcp_policy import parse_tool_policies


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
