from typing import Any, Dict, List
import uuid

from .agent_base import BaseAgent, AgentResult, AgentStatus
from .plan_validator import AgentPlanValidator, PlanValidationError


class PlanningAgent(BaseAgent):
    SYSTEM_PROMPT = """You are a Task Planning Assistant.
Decompose the user's goal into a bounded list of independent or explicitly dependent tasks. Use one task for a simple request. Do not split a task merely because multiple Agents are available. Split only when work has distinct responsibilities, meaningful independent parallelism, or capabilities that cannot be handled by one Agent. Combine strictly sequential steps handled by the same Agent. If essential user input is missing, ask one concise clarification question instead of inventing task inputs. When Replan Context is present, plan only unfinished required work, reuse supplied completed task results, do not repeat completed task IDs or operations, and do not create dependencies on completed task IDs. If essential user input is missing, return JSON with needs_clarification=true and one concise question instead of creating tasks.
Use only these agent_type values: llm, rag, mcp, rest, skill.
Every task must include task_id, description, agent_type, dependencies, and output_schema. Set required=false only for useful but non-blocking tasks; required defaults to true.
For mcp, rest, and skill tasks, tool_name and arguments are required and must match an available capability. Skill tasks must also use the exact skill_name from that capability.
Declare execution_location as client for all local machine actions.
Use explicit dependency IDs. Never rely on natural-language ordering.
Do not invent tools, permissions, capabilities, or approval state.
Return only JSON:
{
  "plan": [{
    "task_id": "T1",
    "description": "Task description",
    "agent_type": "llm|rag|mcp|rest|skill",
    "tool_name": "registered tool name when required",
    "execution_location": "server|client",
    "arguments": {},
    "dependencies": [],
    "priority": 0,
    "required": true,
    "timeout_seconds": 300,
    "retry_policy": {"max_attempts": 1, "backoff_seconds": 0, "max_backoff_seconds": 60},
    "resource_tags": [],
    "model_id": "optional server-allowlisted model ID",
    "output_schema": {"type": "string"}
  }],
  "reasoning": "Short rationale",
  "change_reason": "initial_plan",
  "completed": false,
  "final_answer": ""
}"""

    def __init__(self, llm_model, name: str = None):
        super().__init__(llm_model, name)
        self._plan_validator = AgentPlanValidator()

    async def execute(self, input_data: Any, context: Dict[str, Any], private_context: Dict[str, Any], stream_callback=None) -> AgentResult:
        messages = self._prepare_messages(input_data, context)
        attempts = self._repair_limit(context) + 1
        attempt_records = []
        context["planning_attempts"] = attempt_records
        for attempt in range(attempts):
            response = None
            try:
                response = await self._call_llm(messages, stream_callback, temperature=0.2)
                parsed = self._parse_json_response(response["response"])
                model_id = response.get("model_id") or response.get("model") or getattr(self.llm_model, "model_name", None)
                attempt_record = {
                    "attempt": attempt + 1,
                    "model_id": str(model_id or "")[:128],
                    "raw_plan": self._sanitize_plan_snapshot(parsed),
                }
                attempt_records.append(attempt_record)
                response["_parsed_plan"] = parsed
                result = self._handle_response(response, context)
                return result
            except PlanValidationError as error:
                if not attempt_records or attempt_records[-1].get("attempt") != attempt + 1:
                    attempt_records.append({"attempt": attempt + 1})
                attempt_records[-1]["validation_error"] = str(error)[:512]
                if attempt + 1 == attempts:
                    return AgentResult(AgentStatus.FAILURE, None, "InvalidPlan: validation failed")
                messages = self._repair_messages(messages, response["response"], str(error))
            except Exception as error:
                if not attempt_records or attempt_records[-1].get("attempt") != attempt + 1:
                    attempt_records.append({"attempt": attempt + 1})
                attempt_records[-1]["error_code"] = type(error).__name__
                return AgentResult(AgentStatus.FAILURE, None, f"PlanningError: {type(error).__name__}")
        return AgentResult(AgentStatus.FAILURE, None, "InvalidPlan: repair limit reached")

    def _prepare_messages(self, input_data: Any, context: Dict[str, Any]) -> List[Dict]:
        info = self._get_env_info(context)
        capability_data = self._format_untrusted_data("available_capabilities", info)
        content = f"User goal: {context.get('original_query')}\n{capability_data}"
        untrusted_context = self._format_untrusted_context(context)
        if untrusted_context:
            content += f"\n\n{untrusted_context}"
        return [self._system_message(self.SYSTEM_PROMPT), {"role": "user", "content": content}]

    def _get_env_info(self, context: Dict[str, Any]) -> str:
        skills = self._format_untrusted_data("skill_catalog", context.get("available_skills") or [])
        capabilities = context.get("capabilities") or []
        agents = self._format_untrusted_data("available_agents", context.get("available_agents") or [])
        replan = self._format_untrusted_data("replan_context", context.get("replan_request") or {})
        return (
            f"Available Skills:\n{skills}\n"
            f"Available Agents:\n{agents}\n"
            f"Available Capabilities:\n{capabilities}\n"
            f"Planning Policy:\n{context.get('planning_policy') or {}}\n"
            f"Replan Context:\n{replan}"
        )

    def _handle_response(self, llm_res: Dict[str, str], context: Dict[str, Any]) -> AgentResult:
        plan_data = llm_res.get("_parsed_plan") or self._parse_json_response(llm_res["response"])
        if isinstance(plan_data, dict) and plan_data.get("needs_clarification") is True:
            question = plan_data.get("question")
            if not isinstance(question, str) or not question.strip():
                raise PlanValidationError("clarification question is required")
            return AgentResult(
                AgentStatus.NEEDS_HUMAN,
                {"kind": "clarification_required", "question": question.strip()[:2048]},
                "Planner requires user clarification",
                thought_process=llm_res["thought"],
            )
        if self._is_completed(plan_data):
            return AgentResult(AgentStatus.COMPLETE, plan_data["final_answer"], thought_process=llm_res["thought"])
        run_id = str(context.get("run_id") or "")
        if not run_id:
            raise PlanValidationError("run_id is required")
        validator = AgentPlanValidator(context.get("planning_policy"))
        dag = validator.validate(plan_data, context, run_id)
        version = int(context.get("plan_version") or 0) + 1
        plan_id = str(uuid.uuid4())
        tasks = [self._serialize_task(task) for task in dag.tasks]
        context["plan_version"] = version
        context["current_plan"] = {
            "plan_id": plan_id,
            "run_id": run_id,
            "original_goal": str(context.get("original_query") or ""),
            "version": version,
            "change_reason": str(plan_data.get("change_reason") or ("initial_plan" if version == 1 else "replan")),
            "reasoning": str(plan_data.get("reasoning") or ""),
            "model_id": str((context.get("planning_attempts") or [{}])[-1].get("model_id") or "")[:128],
            "repair_count": max(len(context.get("planning_attempts") or []) - 1, 0),
            "validation_errors": [
                str(item["validation_error"])[:512]
                for item in context.get("planning_attempts") or []
                if item.get("validation_error")
            ],
            "raw_plan": self._sanitize_plan_snapshot(plan_data),
            "normalized_plan": self._sanitize_plan_snapshot(tasks),
            "tasks": tasks,
        }
        context.setdefault("plan_history", []).append({
            "plan_id": plan_id,
            "version": version,
            "change_reason": context["current_plan"]["change_reason"],
            "model_id": context["current_plan"]["model_id"],
            "repair_count": context["current_plan"]["repair_count"],
            "validation_errors": list(context["current_plan"]["validation_errors"]),
            "task_ids": [task["task_id"] for task in tasks],
        })
        next_task = self._next_ready_task(dag)
        if next_task is None:
            raise PlanValidationError("plan has no executable task")
        return AgentResult(AgentStatus.SUCCESS, dict(next_task.input), "Structured plan accepted", next_agent="router", thought_process=llm_res["thought"])

    @staticmethod
    def _is_completed(plan_data):
        return (
            isinstance(plan_data, dict)
            and plan_data.get("completed") is True
            and isinstance(plan_data.get("final_answer"), str)
            and bool(plan_data["final_answer"].strip())
        )

    @staticmethod
    def _serialize_task(task):
        return {
            "task_id": task.task_id,
            "run_id": task.run_id,
            "agent_name": task.agent_name,
            "input": dict(task.input),
            "dependencies": list(task.dependencies),
            "status": task.status.value,
            "result_ref": task.result_ref,
            "error": task.error,
            "retry_count": task.retry_count,
            "priority": task.priority,
            "timeout_seconds": task.timeout_seconds,
            "retry_policy": {
                "max_attempts": task.retry_policy.max_attempts,
                "backoff_seconds": task.retry_policy.backoff_seconds,
                "max_backoff_seconds": task.retry_policy.max_backoff_seconds,
            },
            "resource_tags": list(task.resource_tags),
            "input_schema": dict(task.input_schema),
            "output_schema": dict(task.output_schema),
            "model_id": task.model_id,
            "required": task.required,
            "created_at": task.created_at.isoformat(),
        }

    @staticmethod
    def _next_ready_task(dag):
        ready = dag.ready_tasks()
        return max(ready, key=lambda task: (task.priority, task.task_id)) if ready else None

    @classmethod
    def _sanitize_plan_snapshot(cls, value, depth=0):
        sensitive_keys = {
            "api_key",
            "access_token",
            "refresh_token",
            "authorization",
            "cookie",
            "credential",
            "password",
            "private_key",
            "secret",
            "token",
        }
        if depth > 8:
            return "[truncated]"
        if isinstance(value, dict):
            result = {}
            for key, item in list(value.items())[:100]:
                normalized_key = str(key).lower()
                if any(secret in normalized_key for secret in sensitive_keys):
                    result[str(key)] = "[redacted]"
                else:
                    result[str(key)] = cls._sanitize_plan_snapshot(item, depth + 1)
            return result
        if isinstance(value, (list, tuple)):
            return [cls._sanitize_plan_snapshot(item, depth + 1) for item in value[:100]]
        if isinstance(value, str):
            return value[:4096]
        if value is None or isinstance(value, (bool, int, float)):
            return value
        return str(value)[:512]

    @staticmethod
    def _repair_limit(context):
        policy = context.get("planning_policy") or {}
        return min(max(int(policy.get("max_repair_attempts", 1)), 0), 1)

    def _repair_messages(self, messages, invalid_response, reason):
        payload = self._format_untrusted_data("invalid_plan_response", invalid_response)
        return [
            *messages,
            {"role": "assistant", "content": payload},
            {"role": "user", "content": f"The plan failed validation: {reason}. Return a corrected JSON plan only."},
        ]
