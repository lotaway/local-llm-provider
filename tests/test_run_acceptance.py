import asyncio
import time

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
        self.current_agent = "qa"
        self.iteration_count = 0
        self.iteration_count_round = 0
        self.max_iterations = 5

    def to_dict(self):
        return {
            "status": self.status.value,
            "context": dict(self.context),
            "error_message": self.error_message,
            "final_result": self.final_result,
            "current_agent": self.current_agent,
            "iteration_count": self.iteration_count,
            "iteration_count_round": self.iteration_count_round,
            "max_iterations": self.max_iterations,
        }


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


def test_uncertain_user_message_append_is_reconciled_against_retained_run(monkeypatch):
    from types import SimpleNamespace

    from domain.conversation.message import ConversationMessageContentType
    from interfaces.http.routes import run_conversation, session_routes

    class MessageService:
        def __init__(self):
            self.messages = {}

        def append(self, draft):
            existing = self.messages.get(draft.idempotency_key)
            if existing is not None:
                return existing
            message = SimpleNamespace(
                message_id="message-1",
                run_id=draft.run_id,
                draft=draft,
            )
            self.messages[draft.idempotency_key] = message
            return message

        def get_by_idempotency_key(self, session_id, owner_id, key):
            return self.messages.get(key)

    service = MessageService()
    monkeypatch.setattr(session_routes, "_message_service", lambda: service)
    manager = build_manager()
    manager.client_registry["client-a"] = {
        "client_id": "client-a",
        "status": "online",
        "capabilities": [],
        "last_seen_at": time.time(),
    }
    manager.store_enabled = True
    manager._save_store = lambda: True
    request = RunRequest(query="hello", session_id="session-1", background=True)
    request.idempotency_key = "request-1"
    request._idempotency_fingerprint = "fingerprint-1"

    def append_then_lose_response(run_id, session_id):
        from interfaces.http.routes.run_conversation import _draft
        service.append(_draft(
            session_id,
            "client-a",
            "request-1",
            "hello",
            ConversationMessageContentType.TEXT,
            run_id,
        ))
        raise RuntimeError("message commit response lost")

    with pytest.raises(HTTPException) as error:
        asyncio.run(manager.start_run(
            request,
            client_id="client-a",
            before_start=append_then_lose_response,
        ))

    assert error.value.status_code == 503
    assert len(manager.runs) == 1
    retained = next(iter(manager.runs.values()))
    assert retained["state"].status is RuntimeStatus.FAILED

    response = run_conversation._existing_run_response(
        "session-1",
        "client-a",
        "request-1",
        "hello",
        ConversationMessageContentType.TEXT,
        "fingerprint-1",
        manager,
    )

    assert response["run_id"] == retained["run_id"]
    assert response["status"] == "failed"
    assert len(service.messages) == 1


def test_active_run_admission_enforces_per_session_limit(monkeypatch):
    manager = build_manager()
    monkeypatch.setenv("MAX_ACTIVE_RUNS_PER_SESSION", "1")
    state = FakeRuntimeState()
    manager.runs["run-1"] = {
        "run_id": "run-1",
        "session_id": "session-1",
        "owner_id": "owner-1",
        "client_id": "client-1",
        "state": state,
    }

    async def run():
        with pytest.raises(HTTPException) as error:
            await manager._reserve_run_slot("owner-1", "session-1")
        assert error.value.status_code == 429
        reservation = await manager._reserve_run_slot("owner-1", "session-2")
        assert reservation == ("owner-1", "session-2")
        await manager._release_run_slot(reservation)

    asyncio.run(run())


def test_run_context_cannot_inject_internal_dag_or_budget_state():
    manager = AgentRunManager.__new__(AgentRunManager)
    manager._authorized_client_capabilities = lambda client_id, identity: []
    manager._effective_client_capabilities = lambda client_id, identity, requested: requested
    request = RunRequest(
        query="execute a task",
        context={
            "task_dag": {"run_id": "attacker-run", "tasks": []},
            "orchestration_state": {"phase": "completed"},
            "llm_budget_usage": {"requests": 0},
            "tool_call_budget_usage": {"used": 0},
            "run_deadline_at": 9999999999,
            "original_query": "attacker goal",
        },
    )

    context = manager._prepared_context(request, "client-1", {})

    assert "task_dag" not in context
    assert "orchestration_state" not in context
    assert "llm_budget_usage" not in context
    assert "tool_call_budget_usage" not in context
    assert "run_deadline_at" not in context
    assert "original_query" not in context
