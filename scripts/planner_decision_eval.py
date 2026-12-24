import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Mapping

from clients.agents.plan_validator import AgentPlanValidator
from clients.agents.planning_agent import PlanningAgent


DEFAULT_CASES = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "planner_decision_cases.json"
PLANNING_POLICY = {
    "max_tasks": 8,
    "max_dependencies": 16,
    "max_dependency_depth": 6,
    "max_total_timeout_seconds": 900,
    "max_total_attempts": 16,
    "max_task_timeout_seconds": 300,
    "allowed_agent_types": ["llm", "rag"],
}


def _plan_width(tasks: list[Mapping[str, Any]]) -> int:
    pending = {str(task["task_id"]): set(task.get("dependencies") or ()) for task in tasks}
    completed = set()
    width = 0
    while pending:
        ready = [task_id for task_id, dependencies in pending.items() if dependencies <= completed]
        if not ready:
            raise ValueError("plan dependencies contain a cycle or unknown task")
        width = max(width, len(ready))
        completed.update(ready)
        for task_id in ready:
            pending.pop(task_id)
    return width


def evaluate_response(case: Mapping[str, Any], response: str) -> dict[str, Any]:
    agent = PlanningAgent(None)
    payload = agent._parse_json_response(response)
    if not isinstance(payload, dict):
        raise ValueError("Planner response must be a JSON object")
    decision_reason = payload.get("decision_reason")
    task_count = 0
    parallel_width = 0
    dependency_count = 0

    if payload.get("completed") is True:
        if not isinstance(payload.get("final_answer"), str) or not payload["final_answer"].strip():
            raise ValueError("completed response must include final_answer")
        actual_mode = "clarification_required" if payload.get("clarification_required") is True else "direct_answer"
    elif payload.get("completed") is False:
        context = {
            "run_id": f"planner-eval-{case['id']}",
            "capabilities": [],
            "authorized_capabilities": [],
            "client_capabilities": [],
            "planning_policy": PLANNING_POLICY,
        }
        dag = AgentPlanValidator(PLANNING_POLICY).validate(payload, context, context["run_id"])
        task_count = len(dag.tasks)
        dependency_count = sum(len(task.get("dependencies") or ()) for task in payload["plan"])
        parallel_width = _plan_width(payload["plan"])
        actual_mode = decision_reason or "missing_decision_reason"
    else:
        raise ValueError("Planner response must include boolean completed")

    expected_mode = case["expected_mode"]
    checks = [
        actual_mode == expected_mode,
        decision_reason == expected_mode,
        task_count >= int(case.get("min_tasks", 0)),
        task_count <= int(case.get("max_tasks", PLANNING_POLICY["max_tasks"])),
        parallel_width >= int(case.get("min_parallel_width", 0)),
        dependency_count >= int(case.get("min_dependencies", 0)),
        dependency_count <= int(case.get("max_dependencies", PLANNING_POLICY["max_dependencies"])),
    ]
    return {
        "case_id": case["id"],
        "expected_mode": expected_mode,
        "actual_mode": actual_mode,
        "decision_reason": decision_reason,
        "task_count": task_count,
        "parallel_width": parallel_width,
        "dependency_count": dependency_count,
        "passed": all(checks),
    }


def _messages(case: Mapping[str, Any]) -> list[dict[str, str]]:
    context = {
        "original_query": case["query"],
        "available_skills": [],
        "capabilities": [],
        "planning_policy": PLANNING_POLICY,
        "replan_context": {},
    }
    return PlanningAgent(None)._prepare_messages(case["query"], context)


def _request_completion(base_url: str, model: str, api_key: str, messages: list[dict[str, str]], timeout: float) -> str:
    endpoint = base_url.rstrip("/")
    if not endpoint.endswith("/chat/completions"):
        endpoint += "/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    body = json.dumps({
        "model": model,
        "messages": messages,
        "temperature": 0.2,
        "stream": False,
    }).encode("utf-8")
    request = urllib.request.Request(endpoint, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            result = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")[:1000]
        raise RuntimeError(f"LLM endpoint returned HTTP {error.code}: {detail}") from error
    except urllib.error.URLError as error:
        raise RuntimeError(f"LLM endpoint request failed: {error.reason}") from error
    choices = result.get("choices") or []
    if not choices:
        raise RuntimeError("LLM response contains no choices")
    content = (choices[0].get("message") or {}).get("content")
    if not isinstance(content, str) or not content.strip():
        raise RuntimeError("LLM response contains no message content")
    return content


def run_evaluation(base_url: str, model: str, api_key: str, cases: list[Mapping[str, Any]], timeout: float) -> list[dict[str, Any]]:
    results = []
    for case in cases:
        raw_response = None
        try:
            raw_response = _request_completion(base_url, model, api_key, _messages(case), timeout)
            evaluation = evaluate_response(case, raw_response)
        except Exception as error:
            evaluation = {
                "case_id": case["id"],
                "expected_mode": case["expected_mode"],
                "actual_mode": "invalid_response" if raw_response is not None else "request_error",
                "decision_reason": None,
                "task_count": 0,
                "parallel_width": 0,
                "dependency_count": 0,
                "passed": False,
                "validation_error": f"{type(error).__name__}: {error}",
            }
        results.append({
            **evaluation,
            "model": model,
            "raw_response": raw_response,
        })
    return results


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default=os.getenv("OPENAI_BASE_URL", "http://127.0.0.1:8000/v1"))
    parser.add_argument("--model", required=True)
    parser.add_argument("--api-key", default=os.getenv("OPENAI_API_KEY", ""))
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--output", type=Path, default=Path("artifacts/planner-decision-evaluation.jsonl"))
    parser.add_argument("--timeout", type=float, default=120)
    args = parser.parse_args()

    cases = json.loads(args.cases.read_text(encoding="utf-8"))
    results = run_evaluation(args.base_url, args.model, args.api_key, cases, args.timeout)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "".join(json.dumps(result, ensure_ascii=False) + "\n" for result in results),
        encoding="utf-8",
    )
    passed = sum(result["passed"] for result in results)
    print(json.dumps({
        "model": args.model,
        "total": len(results),
        "passed": passed,
        "failed": len(results) - passed,
        "output": str(args.output),
    }, ensure_ascii=False))
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
