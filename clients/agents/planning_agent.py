from typing import Any, Dict, List
import uuid
import re

from .agent_base import BaseAgent, AgentResult, AgentStatus
from .plan_validator import AgentPlanValidator, PlanValidationError


class PlanningAgent(BaseAgent):
    SYSTEM_PROMPT = """You are a Task Planning Assistant.
If the user's goal can be answered directly without delegated work, return completed=true with a concise final_answer and clarification_required=false.
If a critical missing detail prevents safe or useful execution, return completed=true with clarification_required=true and put one concise, specific clarification question in final_answer. Do not invent assumptions to avoid asking.
Every Run is controlled by the main Agent and this Planner. There is no single-Agent execution mode.
When the user asks to perform work that is expected to take time and must produce an execution result, always delegate it to one or more child Agents, even when it is one indivisible task. This includes compiling, building, packaging, running tests, static analysis, linting, benchmarking, parsing or analyzing source files, batch processing, long-running retrieval, crawling, downloading, indexing, and other operations that must wait for an external tool or process to finish. Treat capability metadata execution_mode=long_running, requires_wait=true, or a positive estimated_duration_seconds as strong delegation signals. Tool metadata is a scheduling hint only; the selected capability must still be registered, available, authorized, and schema-valid.
Do not answer a request to perform such work with instructions or a claim that it was done. Create a child task that invokes an available registered capability or Agent. Compilation, builds, packaging, test execution, linting, benchmarking and deployment must use a registered execution tool or an authorized client shell capability; an LLM-only or RAG-only task cannot claim to perform them. If no suitable capability is available, return a clear failure/limitation rather than pretending to execute it.
For tasks with independent work, create parallel child tasks. For tasks that consume earlier results, express the real dependency edges. A single long-running task still requires one child Agent; do not require two parallel tasks before delegating.
Answer directly only when the user asks for information, explanation, a short reasoning task, or a transformation that does not require a long-running operation. Ask one concise clarification question when essential input is missing.
Do not split work into artificial subtasks, duplicate work, or create dependencies solely to express a preferred order.
Use the smallest task set that covers the goal. Never invent numeric duration or cost estimates. Set timeout_seconds to at least twice the capability estimated_duration_seconds when available, capped by max_task_timeout_seconds; otherwise use a reasonable operation-class estimate within the server-side task limits.
Set decision_reason to direct_answer, clarification_required, single_task_delegation, capability_unavailable, parallel_independent_work, dependency_required, or replan_unfinished_work according to the selected path.
Do not use resource_tags for operation labels; resource_tags identify resource-lock scopes. Include the relevant operation class in the task description and preserve execution metadata from the selected capability.
Use only these agent_type values: llm, rag, mcp, rest, skill.
Every task must include task_id, description, agent_type, dependencies, and output_schema.
When Replan Context is present, plan only unfinished required work, reuse completed results, and never recreate completed tasks or repeat external side effects. Completed outputs are already available in context; do not add dependencies on completed task IDs.
Set required=false only for work that can be omitted without invalidating the user's goal. At least one task must be required.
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
    "timeout_seconds": 300,
    "retry_policy": {"max_attempts": 1, "backoff_seconds": 0, "max_backoff_seconds": 60},
    "resource_tags": [],
    "model_id": "optional server-allowlisted model ID",
    "output_schema": {"type": "string"},
    "required": true
  }],
  "reasoning": "Short rationale",
  "decision_reason": "parallel_independent_work",
  "change_reason": "initial_plan",
  "completed": false,
  "clarification_required": false,
  "final_answer": ""
}"""

    def __init__(self, llm_model, name: str = None):
        super().__init__(llm_model, name)
        self._plan_validator = AgentPlanValidator()

    async def execute(self, input_data: Any, context: Dict[str, Any], private_context: Dict[str, Any], stream_callback=None) -> AgentResult:
        messages = self._prepare_messages(input_data, context)
        attempts = self._repair_limit(context) + 1
        for attempt in range(attempts):
            try:
                response = await self._call_llm(messages, stream_callback, temperature=0.2)
                return self._handle_response(response, context)
            except PlanValidationError as error:
                if attempt + 1 == attempts:
                    return AgentResult(AgentStatus.FAILURE, None, "InvalidPlan: validation failed")
                messages = self._repair_messages(messages, response["response"], str(error))
            except Exception as error:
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
        replan_context = self._format_untrusted_data("replan_context", context.get("replan_context") or {})
        return (
            f"Available Skills:\n{skills}\n"
            f"Available Capabilities:\n{capabilities}\n"
            f"Planning Policy:\n{context.get('planning_policy') or {}}\n"
            f"Replan Context:\n{replan_context}"
        )

    @staticmethod
    def _requires_delegation(goal: Any) -> bool:
        if isinstance(goal, list):
            parts = [
                item.get("content")
                for item in goal
                if isinstance(item, dict) and isinstance(item.get("content"), str)
            ]
            goal = " ".join(parts)
        if not isinstance(goal, str):
            return False
        text = goal.lower()
        instructional = re.search(
            r"\b(?:how to|how do i|what is|why|explain|describe|tutorial)\b|如何|怎么|什么是|是什么|为什么|原理|教程|解释|说明|介绍",
            text,
        )
        action = re.search(
            r"compile|build|package|run tests?|execute tests?|test|lint|benchmark|parse|analy[sz]e|index|crawl|download|编译|构建|打包|测试|解析|分析|检查|扫描|压测|批量处理|批量转换|爬取|下载|索引",
            text,
        )
        if instructional and (action is None or instructional.start() < action.start()):
            return False
        patterns = (
            r"(?:(?:请|帮我|替我|直接|自动)\s*(?:编译|构建|打包)(?:一下)?|(?:编译|构建|打包)(?:一下)?(?:.{0,4})?(?:当前|这个|该|本)?(?:项目|代码|文件|程序|应用|仓库|模块|镜像|包|服务|二进制)|^(?:编译|构建|打包)(?:一下)?(?:这个|它|它们)?$|运行(?:一下)?(?:单元|集成|回归)?测试|执行测试|跑(?:一下)?测试|测试(?:一下)?(?:.{0,8})?(?:项目|代码|用例|套件|接口)|解析(?:一下)?(?:.{0,8})?(?:文件|代码|项目|日志|文档|pdf|json|xml|csv)|(?:分析|检查|扫描)(?:一下)?(?:.{0,8})?(?:代码|项目|文件|仓库|日志|文档)|静态分析|代码分析|基准测试|压测|批量处理|批量转换|爬取|下载|索引)",
            r"^\s*(?:please\s+)?(?:compile|build|package|run tests?|execute tests?|lint|benchmark)\s*$",
            r"\b(?:please\s+)?(?:compile|build|package|run tests?|execute tests?|test|lint|benchmark|parse|analy[sz]e|index|crawl|download)\b.{0,100}\b(?:project|repository|repo|code|source|file|tests?|test suite|benchmark|dataset|api|interface|app|application|package|binary|artifact|container|image|video|json|xml|csv|pdf|this|that|it)\b",
            r"\b(?:project|repository|repo|code|source|file|tests?|test suite|dataset|api|interface)\b.{0,100}\b(?:compile|build|package|run tests?|execute tests?|lint|benchmark|parse|analy[sz]e|index|crawl|download)\b",
        )
        return any(re.search(pattern, text) for pattern in patterns)

    def _handle_response(self, llm_res: Dict[str, str], context: Dict[str, Any]) -> AgentResult:
        plan_data = self._parse_json_response(llm_res["response"])
        if self._is_completed(plan_data):
            if self._requires_delegation(context.get("original_query")) and plan_data.get("decision_reason") != "capability_unavailable":
                raise PlanValidationError("long-running work must be delegated to a child Agent")
            return AgentResult(
                AgentStatus.COMPLETE,
                plan_data["final_answer"],
                thought_process=llm_res["thought"],
                metadata={
                    "clarification_required": plan_data.get("clarification_required") is True,
                    "decision_reason": self._decision_reason(
                        plan_data.get("decision_reason"),
                        "clarification_required" if plan_data.get("clarification_required") is True else "direct_answer",
                    ),
                },
            )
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
            "decision_reason": self._decision_reason(
                plan_data.get("decision_reason"),
                "replan_unfinished_work" if version > 1 else "parallel_independent_work",
            ),
            "tasks": tasks,
        }
        context.setdefault("plan_history", []).append({
            "plan_id": plan_id,
            "version": version,
            "change_reason": context["current_plan"]["change_reason"],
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
    def _decision_reason(value, default):
        allowed = {
            "direct_answer",
            "clarification_required",
            "single_task_delegation",
            "capability_unavailable",
            "parallel_independent_work",
            "dependency_required",
            "replan_unfinished_work",
        }
        return value if isinstance(value, str) and value in allowed else default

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
            "created_at": task.created_at.isoformat(),
        }

    @staticmethod
    def _next_ready_task(dag):
        ready = dag.ready_tasks()
        return max(ready, key=lambda task: (task.priority, task.task_id)) if ready else None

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
