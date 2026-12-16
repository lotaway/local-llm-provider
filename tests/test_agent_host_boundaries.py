import ast
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def imports(path):
    tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
    return {
        node.module or ""
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
    } | {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    }


def test_runtime_factory_does_not_depend_on_http_routes_or_conversation_repositories():
    dependencies = imports("clients/agents/runtime_factory.py")

    assert not any("interfaces.http" in value for value in dependencies)
    assert not any("conversation.repository" in value for value in dependencies)


def test_agent_runtime_does_not_depend_on_http_routes_or_concrete_conversation_repositories():
    dependencies = imports("clients/agents/agent_runtime.py")

    assert not any("interfaces.http" in value for value in dependencies)
    assert not any("infrastructure.conversation" in value for value in dependencies)


def test_agent_host_contract_is_the_http_lifecycle_boundary():
    from application.agents.agent_host import AgentHost
    from interfaces.http.routes.agent_routes import AgentRunManager

    assert isinstance(AgentRunManager(), AgentHost)
