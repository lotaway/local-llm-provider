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
