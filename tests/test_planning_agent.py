import json

from clients.agents.agent_base import AgentStatus
from clients.agents.planning_agent import PlanningAgent


def test_planning_agent_emits_direct_completion_metadata():
    agent = PlanningAgent(None)

    result = agent._handle_response(
        {
            "response": json.dumps({
                "completed": True,
                "clarification_required": False,
                "final_answer": "The answer is available directly.",
            }),
            "thought": "",
        },
        {},
    )

    assert result.status == AgentStatus.COMPLETE
    assert result.data == "The answer is available directly."
    assert result.metadata["clarification_required"] is False


def test_planning_agent_emits_clarification_metadata():
    agent = PlanningAgent(None)

    result = agent._handle_response(
        {
            "response": json.dumps({
                "completed": True,
                "clarification_required": True,
                "final_answer": "Which deployment environment should I target?",
            }),
            "thought": "",
        },
        {},
    )

    assert result.status == AgentStatus.COMPLETE
    assert result.data == "Which deployment environment should I target?"
    assert result.metadata["clarification_required"] is True
