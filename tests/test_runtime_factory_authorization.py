from clients.agents.runtime_factory import RuntimeFactory


def test_mcp_capabilities_are_filtered_by_current_authorized_aliases():
    class MCPAgent:
        tools = {
            "server.search": {
                "permission": "mcp.server.search",
                "capability_aliases": ["mcp.search"],
                "safety_level": "LOW",
                "effect": "read",
            }
        }

    allowed = RuntimeFactory._build_capabilities(
        [], MCPAgent(), None, authorized_capabilities=["mcp.search"]
    )
    denied = RuntimeFactory._build_capabilities(
        [], MCPAgent(), None, authorized_capabilities=[]
    )

    assert [item["name"] for item in allowed] == ["server.search"]
    assert denied == []


def test_rest_capabilities_are_filtered_by_current_authorized_permissions():
    class RestAgent:
        tools = {
            "figma.update": {
                "permission": "figma.write",
                "safety_level": "HIGH",
                "effect": "non_idempotent_write",
            }
        }

    allowed = RuntimeFactory._build_capabilities(
        [], None, None, RestAgent(), ["figma.write"]
    )
    denied = RuntimeFactory._build_capabilities(
        [], None, None, RestAgent(), []
    )

    assert [item["name"] for item in allowed] == ["figma.update"]
    assert denied == []


def test_wildcard_authorization_exposes_all_registered_capabilities():
    class MCPAgent:
        tools = {
            "server.search": {
                "permission": "mcp.server.search",
                "capability_aliases": ["mcp.search"],
                "safety_level": "LOW",
                "effect": "read",
            }
        }

    capabilities = RuntimeFactory._build_capabilities(
        [], MCPAgent(), None, authorized_capabilities=["*"]
    )

    assert [item["name"] for item in capabilities] == ["server.search"]
