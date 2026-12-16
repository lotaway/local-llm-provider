import pytest
from pydantic import ValidationError

from interfaces.http.routes.agent_routes import (
    ClientExecutionResultRequest,
    DecisionRequest,
    RunRequest,
)


def test_run_request_rejects_oversized_input(monkeypatch):
    monkeypatch.setenv("AGENT_RUN_INPUT_MAX_BYTES", "1024")

    with pytest.raises(ValidationError, match="agent_run_input_max_bytes_exceeded"):
        RunRequest(query="x" * 1025)


def test_run_request_rejects_oversized_context(monkeypatch):
    monkeypatch.setenv("AGENT_RUN_CONTEXT_MAX_BYTES", "1024")

    with pytest.raises(ValidationError, match="agent_run_context_max_bytes_exceeded"):
        RunRequest(query="safe", context={"payload": "x" * 1025})


def test_run_request_rejects_excessive_message_count():
    with pytest.raises(ValidationError, match="run_message_count_exceeded"):
        RunRequest(messages=[{"role": "user", "content": "x"} for _ in range(101)])


def test_decision_request_rejects_oversized_data(monkeypatch):
    monkeypatch.setenv("AGENT_DECISION_DATA_MAX_BYTES", "1024")

    with pytest.raises(ValidationError, match="agent_decision_data_max_bytes_exceeded"):
        DecisionRequest(
            session_id="session-1",
            pending_id="pending-1",
            decision="approve",
            data={"payload": "x" * 1025},
        )


def test_client_result_request_rejects_oversized_data(monkeypatch):
    monkeypatch.setenv("AGENT_CLIENT_RESULT_MAX_BYTES", "1024")

    with pytest.raises(ValidationError, match="agent_client_result_max_bytes_exceeded"):
        ClientExecutionResultRequest(
            session_id="session-1",
            execution_id="execution-1",
            data={"payload": "x" * 1025},
        )
