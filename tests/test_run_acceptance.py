import asyncio

import pytest
from fastapi import HTTPException

from clients.agents.runtime_state import RuntimeStatus
from interfaces.http.routes.agent_routes import AgentRunManager, RunRequest


class FakeRuntimeState:
    def __init__(self):
        self.status = RuntimeStatus.RUNNING
        self.context = {}
        self.error_message = ""
        self.final_result = None


class FakeRuntime:
    def __init__(self):
        self.state = FakeRuntimeState()

    def get_state(self):
        return self.state


def build_manager():
    manager = AgentRunManager()
    manager.create_runtime = lambda session_id: FakeRuntime()
    manager._start_background = lambda record, query, start_agent, context: {
        "run_id": record["run_id"], "session_id": record["session_id"]
    }
    return manager


async def start_concurrent_runs(manager, before_start):
    request = RunRequest(query="hello", session_id="session-1", background=True)
    return await asyncio.gather(
        manager.start_run(request, before_start=before_start),
        manager.start_run(request, before_start=before_start),
        return_exceptions=True,
    )


def test_same_session_acceptance_is_serialized():
    manager = build_manager()
    accepted = []

    results = asyncio.run(
        start_concurrent_runs(
            manager, lambda run_id, session_id: accepted.append((run_id, session_id))
        )
    )

    assert sum(isinstance(item, dict) for item in results) == 1
    assert sum(isinstance(item, HTTPException) for item in results) == 1
    assert len(accepted) == 1
    assert len(manager.runs) == 1



def fail_runtime(session_id):
    raise RuntimeError("runtime failed")


def test_runtime_creation_failure_does_not_call_acceptance_hook():
    manager = build_manager()
    manager.create_runtime = fail_runtime
    accepted = []

    with pytest.raises(RuntimeError):
        asyncio.run(
            manager.start_run(
                RunRequest(query="hello", session_id="session-1"),
                before_start=lambda run_id, session_id: accepted.append(run_id),
            )
        )

    assert accepted == []
    assert manager.runs == {}



def test_run_store_failure_prevents_conversation_append():
    manager = build_manager()
    manager.store_enabled = True
    manager._save_store = lambda: False
    accepted = []

    with pytest.raises(HTTPException) as error:
        asyncio.run(
            manager.start_run(
                RunRequest(query="hello", session_id="session-1"),
                before_start=lambda run_id, session_id: accepted.append(run_id),
            )
        )

    assert error.value.status_code == 503
    assert accepted == []
    assert manager.runs == {}


def test_acceptance_failure_retains_failed_run_for_idempotent_reconciliation():
    manager = build_manager()

    def reject(run_id, session_id):
        raise ValueError("message append failed")

    with pytest.raises(HTTPException) as error:
        asyncio.run(
            manager.start_run(
                RunRequest(query="hello", session_id="session-1"),
                before_start=reject,
            )
        )

    assert error.value.status_code == 503
    assert len(manager.runs) == 1
    record = next(iter(manager.runs.values()))
    assert record["state"].status is RuntimeStatus.FAILED
    assert manager.session_latest["session-1"] == record["run_id"]


def test_save_updated_record_returns_503_when_run_store_write_fails():
    manager = build_manager()
    manager.store_enabled = True
    manager._save_store = lambda: False
    record = {
        "run_id": "run-1",
        "session_id": "session-1",
        "client_id": "client-1",
        "state": FakeRuntimeState(),
        "runtime": None,
    }

    with pytest.raises(HTTPException) as error:
        asyncio.run(manager._save_updated_record(record))

    assert error.value.status_code == 503


def test_final_message_persistence_reports_missing_run_owner():
    manager = build_manager()
    record = {
        "run_id": "run-1",
        "session_id": "session-1",
        "client_id": "",
        "runtime_state": {"status": "completed", "final_result": "done"},
    }

    assert manager._persist_final_message(record) is False


def test_final_message_failure_does_not_rewrite_completed_run_as_failed():
    class CompletedRuntime(FakeRuntime):
        async def execute(self, *args, **kwargs):
            self.state.status = RuntimeStatus.COMPLETED
            return self.state

    manager = build_manager()
    runtime = CompletedRuntime()
    runtime.state.final_result = "answer"
    manager.store_enabled = True
    manager._persist_final_message = lambda record: False
    manager._save_store = lambda: True
    record = {
        "run_id": "run-1",
        "session_id": "session-1",
        "client_id": "client-1",
        "runtime": runtime,
        "state": runtime.state,
    }

    with pytest.raises(HTTPException) as error:
        asyncio.run(manager._execute_foreground(record, "hello", "qa", {}))

    assert error.value.status_code == 503
    assert runtime.state.status is RuntimeStatus.COMPLETED
    assert runtime.state.error_message == ""


def test_background_final_message_failure_keeps_completed_run_retriable():
    class CompletedRuntime(FakeRuntime):
        async def execute(self, *args, **kwargs):
            self.state.status = RuntimeStatus.COMPLETED
            return self.state

        async def aclose(self):
            return None

    manager = build_manager()
    runtime = CompletedRuntime()
    manager.store_enabled = True
    manager._persist_final_message = lambda record: False
    manager._save_store = lambda: True
    record = {
        "run_id": "run-1",
        "session_id": "session-1",
        "client_id": "client-1",
        "runtime": runtime,
        "state": runtime.state,
    }

    asyncio.run(manager._run_background(record, "hello", "qa", {}))

    assert runtime.state.status is RuntimeStatus.COMPLETED


def test_get_run_retries_missing_final_message_without_changing_terminal_status():
    manager = build_manager()
    runtime = FakeRuntime()
    runtime.state.status = RuntimeStatus.COMPLETED
    runtime.state.final_result = "answer"
    manager.store_enabled = True
    manager._save_store = lambda: True
    manager._persist_final_message = lambda record: False
    record = {
        "run_id": "run-1",
        "session_id": "session-1",
        "client_id": "client-1",
        "runtime": runtime,
        "state": runtime.state,
    }
    manager.runs["run-1"] = record

    with pytest.raises(HTTPException) as error:
        manager.get_run("run-1", "client-1")

    assert error.value.status_code == 503
    assert runtime.state.status is RuntimeStatus.COMPLETED

    manager._persist_final_message = lambda record: True
    response = manager.get_run("run-1", "client-1")

    assert response["status"] == "completed"
