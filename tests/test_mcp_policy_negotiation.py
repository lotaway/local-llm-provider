import pytest

from utils.mcp_loader import MCPToolSpec
from utils.mcp_negotiation import discover_tools, negotiate
from utils.mcp_policy import filter_specs, parse_tool_policies, permission_for
from utils.mcp_protocol import MCPProtocolError


class FakeTransport:
    def __init__(self, requests=None, errors=()):
        self.requests = list(requests or [])
        self.errors = set(errors)
        self.attempts = []
        self.notifications = []

    def request(self, method, params=None, timeout=None):
        self.attempts.append((method, params, timeout))
        if len(self.attempts) in self.errors:
            raise MCPProtocolError("unsupported protocol version")
        if method == "tools/list":
            return self.requests.pop(0)
        return {"protocolVersion": params["protocolVersion"]}

    def notify(self, method, params=None):
        self.notifications.append(method)


def test_policies_filter_allowlist_read_only_and_write_tools():
    specs = {
        "search": MCPToolSpec(name="search", description="find", source="discovered"),
        "create_issue": MCPToolSpec(name="create_issue", description="open issue"),
        "annotated": MCPToolSpec(
            name="annotated", annotations={"readOnlyHint": True}
        ),
    }
    policies = parse_tool_policies(
        [
            "search",
            {"name": "create_issue", "allow": False},
            {"name": "annotated", "read_only": True},
        ]
    )

    selected = filter_specs(specs, policies, read_only=True)

    assert list(selected) == ["search", "annotated"]


def test_permission_for_promotes_write_tools_from_connection_default():
    spec = MCPToolSpec(name="push_files", description="push changes")
    permission, safety, human = permission_for(spec, {}, "MEDIUM")

    assert permission == "mcp.push_files"
    assert safety == "HIGH"
    assert human is True


def test_permission_for_honors_explicit_policy():
    spec = MCPToolSpec(name="delete_file", description="remove")
    policies = parse_tool_policies(
        [{"name": "delete_file", "safety": "CRITICAL", "requires_human": False}]
    )

    _, safety, human = permission_for(spec, policies, "MEDIUM")

    assert safety == "CRITICAL"
    assert human is False


def test_negotiate_falls_back_to_supported_version():
    transport = FakeTransport(errors=(1,))

    version, result = negotiate(transport, 2.0)

    assert version == "2024-11-05"
    assert result["protocolVersion"] == "2024-11-05"
    assert transport.notifications == ["notifications/initialized"]


def test_discover_tools_follows_pagination_cursor():
    transport = FakeTransport(
        [
            {"tools": [{"name": "page-1"}], "nextCursor": "next"},
            {"tools": [{"name": "page-2"}]},
        ]
    )

    tools = discover_tools(transport, 1.0)

    assert [tool["name"] for tool in tools] == ["page-1", "page-2"]
    assert transport.attempts[1][1] == {"cursor": "next"}


def test_negotiate_rejects_non_protocol_timeout():
    class TimeoutTransport(FakeTransport):
        def request(self, method, params=None, timeout=None):
            from utils.mcp_protocol import MCPTimeoutError

            raise MCPTimeoutError("mcp request timed out")

    with pytest.raises(Exception) as error:
        negotiate(TimeoutTransport(), 1.0)

    assert "timed out" in str(error.value)
