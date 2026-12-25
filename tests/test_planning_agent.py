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



def test_planning_agent_preserves_validated_decision_reason_for_direct_answer():
    agent = PlanningAgent(None)

    result = agent._handle_response(
        {
            "response": json.dumps({
                "completed": True,
                "clarification_required": False,
                "decision_reason": "direct_answer",
                "final_answer": "The answer is available directly.",
            }),
            "thought": "",
        },
        {},
    )

    assert result.metadata["decision_reason"] == "direct_answer"


def test_planning_agent_uses_safe_default_for_unknown_decision_reason():
    agent = PlanningAgent(None)

    result = agent._handle_response(
        {
            "response": json.dumps({
                "completed": True,
                "clarification_required": True,
                "decision_reason": "launch_every_agent",
                "final_answer": "Which environment should I target?",
            }),
            "thought": "",
        },
        {},
    )

    assert result.metadata["decision_reason"] == "clarification_required"


def test_planning_agent_records_decision_reason_with_accepted_plan():
    agent = PlanningAgent(None)
    context = {"run_id": "run-1", "original_query": "compare two sources", "planning_policy": {"max_tasks": 4}}
    response = {
        "response": json.dumps({
            "completed": False,
            "decision_reason": "parallel_independent_work",
            "reasoning": "The two source reviews are independent.",
            "plan": [
                {
                    "task_id": "T1",
                    "description": "Review source one",
                    "agent_type": "llm",
                    "dependencies": [],
                    "timeout_seconds": 60,
                    "output_schema": {"type": "string"},
                },
                {
                    "task_id": "T2",
                    "description": "Review source two",
                    "agent_type": "rag",
                    "dependencies": [],
                    "timeout_seconds": 60,
                    "output_schema": {"type": "string"},
                },
            ],
        }),
        "thought": "",
    }

    result = agent._handle_response(response, context)

    assert result.status == AgentStatus.SUCCESS
    assert context["current_plan"]["decision_reason"] == "parallel_independent_work"



def test_planning_agent_detects_long_running_execution_intents():
    assert PlanningAgent._requires_delegation("请帮我编译当前项目")
    assert PlanningAgent._requires_delegation("run tests for this repository")
    assert PlanningAgent._requires_delegation("解析这个 PDF 文件")
    assert PlanningAgent._requires_delegation([
        {"role": "user", "content": "build this project"}
    ])


def test_planning_agent_does_not_delegate_how_to_questions_or_nouns():
    assert not PlanningAgent._requires_delegation("如何构建一个项目")
    assert not PlanningAgent._requires_delegation("how to build a project")
    assert not PlanningAgent._requires_delegation("编译器是什么")


def test_planning_agent_rejects_direct_answer_for_execution_request():
    import pytest
    from clients.agents.plan_validator import PlanValidationError

    agent = PlanningAgent(None)
    context = {"original_query": "Please build this project"}
    response = {
        "response": json.dumps({
            "completed": True,
            "decision_reason": "direct_answer",
            "final_answer": "Here are the build steps.",
        }),
        "thought": "",
    }

    with pytest.raises(PlanValidationError):
        agent._handle_response(response, context)


def test_planning_agent_accepts_explicit_capability_unavailable_outcome():
    agent = PlanningAgent(None)
    context = {"original_query": "Please build this project"}
    response = {
        "response": json.dumps({
            "completed": True,
            "decision_reason": "capability_unavailable",
            "final_answer": "No authorized build capability is available.",
        }),
        "thought": "",
    }

    result = agent._handle_response(response, context)

    assert result.status == AgentStatus.COMPLETE
    assert result.metadata["decision_reason"] == "capability_unavailable"
