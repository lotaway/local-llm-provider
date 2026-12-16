from fastapi import FastAPI
from fastapi.testclient import TestClient

from interfaces.http.routes import health_routes


def test_liveness_does_not_query_dependencies(monkeypatch):
    def fail():
        raise AssertionError("liveness must not query dependencies")

    monkeypatch.setattr(health_routes, "get_container", fail)
    app = FastAPI()
    app.include_router(health_routes.router)

    response = TestClient(app).get("/health/live")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_readiness_checks_conversation_store(monkeypatch):
    calls = []

    class Admin:
        def command(self, name):
            calls.append(name)
            return {"ok": 1}

    class MongoClient:
        admin = Admin()

    class Container:
        def mongo_client(self):
            return MongoClient()

    monkeypatch.setattr(health_routes, "get_container", lambda: Container())
    app = FastAPI()
    app.include_router(health_routes.router)

    response = TestClient(app).get("/health/ready")

    assert response.status_code == 200
    assert response.json()["checks"]["conversation_store"] == "ok"
    assert calls == ["ping"]


def test_readiness_returns_stable_unavailable_error(monkeypatch):
    class MongoClient:
        class Admin:
            def command(self, name):
                raise TimeoutError("private connection details")

        admin = Admin()

    class Container:
        def mongo_client(self):
            return MongoClient()

    monkeypatch.setattr(health_routes, "get_container", lambda: Container())
    app = FastAPI()
    app.include_router(health_routes.router)

    response = TestClient(app).get("/health/ready")

    assert response.status_code == 503
    assert response.json()["detail"] == "conversation_store_unavailable"
    assert "private connection details" not in response.text


def test_agent_metrics_endpoint_requires_admin_and_returns_safe_aggregates(monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from interfaces.http.routes import agent_routes

    class Manager:
        def metrics_snapshot(self):
            return {
                "runs_total": 3,
                "runs_by_status": {"completed": 2, "running": 1},
                "active_runs": 1,
                "online_clients": 1,
                "task_metrics": {"llm_requests": 2},
            }

    monkeypatch.setattr(agent_routes, "manager", Manager())
    app = FastAPI()

    @app.middleware("http")
    async def identity(request, call_next):
        request.state.client_identity = {"role": "admin", "client_id": "admin"}
        return await call_next(request)

    app.include_router(agent_routes.router)

    response = TestClient(app).get("/v1/agents/metrics")

    assert response.status_code == 200
    assert response.json()["runs_total"] == 3
    assert response.json()["task_metrics"]["llm_requests"] == 2


def test_agent_metrics_endpoint_rejects_non_admin(monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from interfaces.http.routes import agent_routes

    monkeypatch.setattr(agent_routes, "manager", type("Manager", (), {"metrics_snapshot": lambda self: {}})())
    app = FastAPI()

    @app.middleware("http")
    async def identity(request, call_next):
        request.state.client_identity = {"role": "client", "client_id": "client-1"}
        return await call_next(request)

    app.include_router(agent_routes.router)

    response = TestClient(app).get("/v1/agents/metrics")

    assert response.status_code == 403


def test_run_manager_metrics_snapshot_aggregates_status_and_task_counters():
    from types import SimpleNamespace
    from interfaces.http.routes.agent_routes import AgentRunManager

    class Runtime:
        task_observability = SimpleNamespace(metrics=lambda run_id: {
            "queued": 2,
            "started": 2,
            "completed": 1,
            "failed": 1,
            "llm_requests": 3,
            "llm_tokens": 42,
        })

        def get_state(self):
            return SimpleNamespace(status=SimpleNamespace(value="running"))

    manager = object.__new__(AgentRunManager)
    manager.runs = {
        "run-1": {"run_id": "run-1", "runtime": Runtime()},
        "run-2": {"stored_response": {"status": "completed"}},
    }
    manager.client_registry = {"client-1": {"status": "online"}}

    metrics = manager.metrics_snapshot()

    assert metrics["runs_total"] == 2
    assert metrics["runs_by_status"] == {"running": 1, "completed": 1}
    assert metrics["active_runs"] == 1
    assert metrics["online_clients"] == 1
    assert metrics["task_metrics"]["llm_tokens"] == 42
    assert "private prompt" not in str(metrics)
