from clients.agents.agent_base import AgentStatus
from clients.agents.verification_agent import VerificationAgent


def test_verification_agent_reports_execution_errors_as_failures():
    agent = VerificationAgent(None)

    result = agent._handle_error(RuntimeError("provider unavailable"), {"answer": "unverified"})

    assert result.status == AgentStatus.FAILURE
    assert result.data is None
    assert result.metadata["error_type"] == "RuntimeError"
