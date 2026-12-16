from clients.agents.agent_runtime import AgentRuntime
from clients.agents.context_storage import MemoryContextStorage
from interfaces.http.routes.agent_run_store import AgentRunStoreMixin


def test_runtime_context_snapshot_redacts_secrets_and_local_paths():
    storage = MemoryContextStorage()
    runtime = AgentRuntime(None, max_iterations=2, context_storage=storage, session_id="session-1")
    runtime.state.context.update({
        "run_id": "run-1",
        "apiKey": "runtime-secret",
        "local_path": r"C:\Users\developer\workspace\project",
        "safe_value": "retained",
        "mcp_registry": object(),
        "authorization_context": {"accessToken": "runtime-token"},
    })

    runtime._save_current_state()

    snapshot = storage.load("run-1")
    context = snapshot["context"]

    assert "apiKey" not in context
    assert context["local_path"] == "[LOCAL_PATH]"
    assert context["safe_value"] == "retained"
    assert "mcp_registry" not in context
    assert "authorization_context" not in context


def test_run_store_api_response_redacts_pending_secrets_and_local_paths():
    manager = object.__new__(AgentRunStoreMixin)
    response = manager._response({
        "run_id": "run-1",
        "session_id": "session-1",
        "runtime_state": {
            "status": "waiting_client",
            "context": {
                "pending_client_execution": {
                    "tool": "write_file",
                    "arguments": {
                        "apiKey": "pending-secret",
                        "path": r"C:\Users\developer\secret.txt",
                    },
                }
            },
        },
    })

    arguments = response["pending_client_execution"]["arguments"]

    assert "apiKey" not in arguments
    assert arguments["path"] == "[LOCAL_PATH]"
