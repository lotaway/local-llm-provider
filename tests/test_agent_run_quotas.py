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



def test_runtime_initialization_scopes_llm_and_tool_budgets_to_owner_and_session(monkeypatch):
    from clients.agents.agent_runtime import AgentRuntime
    monkeypatch.setenv("MAX_LLM_REQUESTS_PER_USER", "7")
    monkeypatch.setenv("MAX_TOOL_CALLS_PER_SESSION", "9")

    class ScopedBudget:
        def __init__(self):
            self.scopes = ()

        def reset(self):
            return None

        def set_quota_scopes(self, scopes):
            self.scopes = tuple(scopes)

    runtime = AgentRuntime(None, max_iterations=3)
    runtime.agents["qa"] = object()
    llm_budget = ScopedBudget()
    tool_budget = ScopedBudget()
    runtime.llm_budget = llm_budget
    runtime.tool_call_budget = tool_budget

    runtime.initialize_run(
        "run-1",
        "query",
        initial_context={"owner_id": "owner-1", "session_id": "session-1"},
    )

    assert llm_budget.scopes == tool_budget.scopes
    assert [scope.scope_type for scope in llm_budget.scopes] == ["user", "session"]
    assert llm_budget.scopes[0].subject == "owner-1"
    assert llm_budget.scopes[0].limits.requests == 7
    assert llm_budget.scopes[1].subject == "session-1"
    assert llm_budget.scopes[1].limits.tool_calls == 9



def test_host_recovery_restores_user_and_session_quota_scopes():
    from application.runtime.quota_ledger import InMemoryQuotaLedger
    from clients.agents.agent_runtime import AgentRuntime
    from clients.agents.runtime_state import RuntimeStatus

    class ScopedBudget:
        def __init__(self):
            self.scopes = ()

        def set_quota_scopes(self, scopes):
            self.scopes = tuple(scopes)

    runtime = AgentRuntime(None, max_iterations=3)
    runtime.llm_budget = ScopedBudget()
    runtime.tool_call_budget = ScopedBudget()
    runtime.state.status = RuntimeStatus.WAITING_CLIENT
    runtime.state.context.update({
        "run_id": "run-recovery-quota",
        "session_id": "session-recovery-quota",
        "owner_id": "owner-recovery-quota",
        "client_id": "client-recovery-quota",
        "initial_input": "recovery query",
        "orchestration_resume_snapshot": {"schema_version": 2, "dag": {}},
    })
    runtime.quota_ledger = InMemoryQuotaLedger(60)

    manager = object.__new__(AgentRunManager)
    manager.client_registry = {}
    manager.create_runtime = lambda session_id: runtime
    manager._bind_runtime_persistence = lambda restored_runtime: None
    record = {
        "run_id": "run-recovery-quota",
        "session_id": "session-recovery-quota",
        "owner_id": "owner-recovery-quota",
        "client_id": "client-recovery-quota",
        "runtime": None,
        "runtime_state": runtime.state.to_dict(),
    }

    restored = manager._rehydrate_runtime(record)

    assert restored is runtime
    assert [scope.scope_type for scope in runtime.llm_budget.scopes] == ["user", "session"]
    assert runtime.llm_budget.scopes == runtime.tool_call_budget.scopes
    assert runtime.llm_budget.scopes[0].subject == "owner-recovery-quota"
    assert runtime.llm_budget.scopes[1].subject == "session-recovery-quota"



def test_host_uses_redis_active_run_admission_when_configured():
    from application.runtime.active_run_admission import RedisActiveRunAdmission, ActiveRunReservation

    class RedisStub:
        def __init__(self):
            self.calls = []

        def eval(self, script, key_count, *values):
            self.calls.append((script, key_count, values))
            return 0 if "ZCARD" in script else 1

    manager = object.__new__(AgentRunManager)
    manager.active_run_admission = RedisActiveRunAdmission(RedisStub(), lease_seconds=30)
    manager.run_admission_lock = asyncio.Lock()
    manager.runs = {}
    manager.run_reservations = {}

    async def run():
        reservation = await manager._reserve_run_slot("owner-1")
        assert isinstance(reservation, ActiveRunReservation)
        await manager._release_run_slot(reservation)
        return reservation

    reservation = asyncio.run(run())

    assert reservation.owner_id == "owner-1"


def test_host_startup_renews_persisted_active_run_admission_lease():
    from application.runtime.active_run_admission import ActiveRunReservation, RedisActiveRunAdmission

    class RedisStub:
        def __init__(self):
            self.calls = []

        def eval(self, script, key_count, *values):
            self.calls.append((script, key_count, values))
            return 0 if "ZREMRANGEBYSCORE" in script else 1

    redis = RedisStub()
    admission = RedisActiveRunAdmission(redis, lease_seconds=30)
    reservation = admission.reserve("owner-1", 2, 8)
    manager = object.__new__(AgentRunManager)
    manager.active_run_admission = admission
    manager.active_run_lease_tasks = {}
    manager.runs = {
        "run-1": {
            "run_id": "run-1",
            "client_id": "owner-1",
            "stored_response": {"status": "waiting_human"},
            "active_run_reservation": {
                "owner_id": reservation.owner_id,
                "token": reservation.token,
                "expires_at": reservation.expires_at,
                "lease_seconds": reservation.lease_seconds,
                "owner_key": reservation.owner_key,
                "global_key": reservation.global_key,
            },
        }
    }
    manager._save_store = lambda: True

    async def run():
        await manager.startup()
        task = manager.active_run_lease_tasks["run-1"]
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(run())

    assert any("ZSCORE" in call[0] for call in redis.calls)


def test_terminal_run_releases_persisted_active_run_lease():
    from application.runtime.active_run_admission import RedisActiveRunAdmission

    class RedisStub:
        def __init__(self):
            self.calls = []

        def eval(self, script, key_count, *values):
            self.calls.append((script, key_count, values))
            return 0 if "ZREMRANGEBYSCORE" in script else 1

    redis = RedisStub()
    admission = RedisActiveRunAdmission(redis, lease_seconds=30)
    reservation = admission.reserve("owner-1", 2, 8)
    manager = object.__new__(AgentRunManager)
    manager.active_run_admission = admission
    manager.active_run_lease_tasks = {}
    manager._acleanup_runtime_mcp = lambda record: _noop()
    record = {
        "run_id": "run-1",
        "stored_response": {"status": "completed"},
        "active_run_reservation": {
            "owner_id": reservation.owner_id,
            "token": reservation.token,
            "expires_at": reservation.expires_at,
            "lease_seconds": reservation.lease_seconds,
            "owner_key": reservation.owner_key,
            "global_key": reservation.global_key,
        },
    }

    asyncio.run(manager._cleanup_runtime_mcp_if_terminal(record))

    assert "active_run_reservation" not in record
    assert any("ZREM" in call[0] for call in redis.calls)


async def _noop():
    return None
