from types import SimpleNamespace

from clients.agents.agent_runtime import AgentRuntime
from clients.agents.runtime_factory import RuntimeFactory
from interfaces.http.routes.agent_routes import AgentRunManager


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


def test_run_identity_refresh_rebuilds_skill_scope(monkeypatch):
    class Scope:
        def __init__(self):
            self.closed = False

        def close(self):
            self.closed = True

    manager = AgentRunManager()
    runtime = AgentRuntime(None, max_iterations=2)
    runtime.model_router = object()
    old_scope = Scope()
    new_scope = Scope()
    runtime.skill_registry = old_scope
    runtime.agents["task_mcp"] = SimpleNamespace(permission_manager=object())

    def rebuild(current_runtime, permission_manager):
        assert current_runtime.state.context["authorized_capabilities"] == ["*"]
        current_runtime.skill_registry = new_scope

    monkeypatch.setattr(RuntimeFactory, "_setup_context", staticmethod(rebuild))
    identity = {"client_id": "admin", "role": "admin", "authorized_capabilities": ["*"]}

    manager._refresh_runtime_client_context(runtime, "admin", identity)

    assert old_scope.closed is True
    assert runtime.skill_registry is new_scope


def test_mcp_initialization_errors_do_not_log_exception_secrets(monkeypatch, caplog):
    class MCPAgent:
        def get_available_tools(self):
            return []

    def fail_load(agent, registry):
        raise OSError("apiKey=runtime-private-secret")

    monkeypatch.setattr("utils.mcp_loader.load_from_env", fail_load)
    runtime = AgentRuntime(None, max_iterations=2)

    RuntimeFactory._load_mcp(MCPAgent(), runtime)

    assert "runtime-private-secret" not in caplog.text
    assert "apiKey" not in caplog.text
    assert "OSError" in caplog.text
