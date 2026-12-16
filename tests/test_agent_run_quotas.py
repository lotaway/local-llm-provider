import asyncio

import pytest
from fastapi import HTTPException

from interfaces.http.routes.agent_routes import AgentRunManager


def manager_with_active_runs(records):
    manager = AgentRunManager()
    manager.runs = records
    return manager


def test_active_run_quota_limits_each_client(monkeypatch):
    monkeypatch.setenv("MAX_ACTIVE_RUNS_PER_CLIENT", "1")
    monkeypatch.setenv("MAX_ACTIVE_RUNS_GLOBAL", "10")
    manager = manager_with_active_runs({
        "run-1": {
            "client_id": "client-1",
            "stored_response": {"status": "running"},
        }
    })

    async def run():
        with pytest.raises(HTTPException) as error:
            await manager._reserve_run_slot("client-1")
        assert error.value.status_code == 429
        assert error.value.detail == "active_run_client_limit_exceeded"
        reservation = await manager._reserve_run_slot("client-2")
        await manager._release_run_slot(reservation)

    asyncio.run(run())


def test_active_run_quota_limits_global_concurrency(monkeypatch):
    monkeypatch.setenv("MAX_ACTIVE_RUNS_PER_CLIENT", "10")
    monkeypatch.setenv("MAX_ACTIVE_RUNS_GLOBAL", "1")
    manager = manager_with_active_runs({
        "run-1": {
            "client_id": "client-1",
            "stored_response": {"status": "waiting_client"},
        }
    })

    async def run():
        with pytest.raises(HTTPException) as error:
            await manager._reserve_run_slot("client-2")
        assert error.value.status_code == 429
        assert error.value.detail == "active_run_global_limit_exceeded"

    asyncio.run(run())


def test_run_reservations_prevent_concurrent_quota_overbooking(monkeypatch):
    monkeypatch.setenv("MAX_ACTIVE_RUNS_PER_CLIENT", "1")
    monkeypatch.setenv("MAX_ACTIVE_RUNS_GLOBAL", "10")
    manager = manager_with_active_runs({})

    async def run():
        first = await manager._reserve_run_slot("client-1")
        with pytest.raises(HTTPException) as error:
            await manager._reserve_run_slot("client-1")
        assert error.value.detail == "active_run_client_limit_exceeded"
        await manager._release_run_slot(first)
        second = await manager._reserve_run_slot("client-1")
        await manager._release_run_slot(second)
        assert manager.run_reservations == {}

    asyncio.run(run())


def test_agent_host_rejects_multiple_server_workers(monkeypatch):
    monkeypatch.setenv("WEB_CONCURRENCY", "2")

    with pytest.raises(RuntimeError, match="process-local"):
        AgentRunManager()


def test_agent_host_accepts_single_server_worker(monkeypatch):
    monkeypatch.setenv("WEB_CONCURRENCY", "1")
    monkeypatch.delenv("UVICORN_WORKERS", raising=False)
    monkeypatch.delenv("GUNICORN_WORKERS", raising=False)

    manager = AgentRunManager()

    assert manager.runs == {}
