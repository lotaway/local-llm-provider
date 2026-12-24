import json
from pathlib import Path

import pytest

from clients.agents.plan_validator import PlanValidationError
from scripts.planner_decision_eval import evaluate_response


CASES = json.loads(
    (Path(__file__).parent / "fixtures" / "planner_decision_cases.json").read_text(encoding="utf-8")
)


def _plan(reason, dependencies=None):
    dependencies = dependencies or [[], []]
    tasks = []
    for index, task_dependencies in enumerate(dependencies):
        tasks.append({
            "task_id": f"T{index + 1}",
            "description": f"Task {index + 1}",
            "agent_type": "llm" if index == 0 else "rag",
            "dependencies": task_dependencies,
            "timeout_seconds": 60,
            "output_schema": {"type": "string"},
        })
    return json.dumps({
        "completed": False,
        "decision_reason": reason,
        "plan": tasks,
    })


def test_direct_answer_case_requires_direct_completion():
    case = next(item for item in CASES if item["id"] == "direct_definition")
    response = json.dumps({
        "completed": True,
        "clarification_required": False,
        "decision_reason": "direct_answer",
        "final_answer": "RDNA is AMD's GPU architecture.",
    })

    result = evaluate_response(case, response)

    assert result["passed"] is True
    assert result["task_count"] == 0


def test_parallel_case_requires_independent_ready_tasks():
    case = next(item for item in CASES if item["id"] == "parallel_versions")

    result = evaluate_response(
        case,
        _plan("parallel_independent_work", [[], []]),
    )

    assert result["passed"] is True
    assert result["parallel_width"] == 2
    assert result["dependency_count"] == 0


def test_dependency_case_requires_dependency_edges():
    case = next(item for item in CASES if item["id"] == "dependency_api")

    result = evaluate_response(
        case,
        _plan("dependency_required", [[], [], ["T1", "T2"]]),
    )

    assert result["passed"] is True
    assert result["parallel_width"] == 2
    assert result["dependency_count"] == 2


def test_dependency_case_rejects_plan_without_dependencies():
    case = next(item for item in CASES if item["id"] == "dependency_api")

    result = evaluate_response(
        case,
        _plan("dependency_required", [[], [], []]),
    )

    assert result["passed"] is False
    assert result["dependency_count"] == 0


def test_clarification_case_requires_clarification_flag():
    case = next(item for item in CASES if item["id"] == "clarify_target")
    response = json.dumps({
        "completed": True,
        "clarification_required": True,
        "decision_reason": "clarification_required",
        "final_answer": "Which server and deployment platform should I use?",
    })

    result = evaluate_response(case, response)

    assert result["passed"] is True


def test_invalid_agent_type_is_rejected():
    case = next(item for item in CASES if item["id"] == "parallel_versions")
    response = json.dumps({
        "completed": False,
        "decision_reason": "parallel_independent_work",
        "plan": [
            {
                "task_id": "T1",
                "description": "Task one",
                "agent_type": "invented",
                "dependencies": [],
                "timeout_seconds": 60,
                "output_schema": {"type": "string"},
            },
            {
                "task_id": "T2",
                "description": "Task two",
                "agent_type": "rag",
                "dependencies": [],
                "timeout_seconds": 60,
                "output_schema": {"type": "string"},
            },
        ],
    })

    with pytest.raises(PlanValidationError, match="agent_type"):
        evaluate_response(case, response)


def test_run_evaluation_keeps_all_cases_when_one_endpoint_request_fails(monkeypatch):
    from scripts import planner_decision_eval

    calls = {"count": 0}
    response = json.dumps({
        "completed": True,
        "clarification_required": False,
        "decision_reason": "direct_answer",
        "final_answer": "Completed directly.",
    })

    def request_completion(*args):
        calls["count"] += 1
        if calls["count"] == 2:
            raise TimeoutError("endpoint timeout")
        return response

    monkeypatch.setattr(planner_decision_eval, "_request_completion", request_completion)

    results = planner_decision_eval.run_evaluation(
        "http://localhost:8000/v1",
        "test-model",
        "",
        CASES[:2],
        1,
    )

    assert len(results) == 2
    assert results[0]["passed"] is True
    assert results[1]["passed"] is False
    assert results[1]["actual_mode"] == "request_error"
    assert results[1]["raw_response"] is None
    assert results[1]["validation_error"] == "TimeoutError: endpoint timeout"
