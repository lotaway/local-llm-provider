import asyncio
import inspect
import math
import time
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Callable, Mapping

from domain.runtime.task_dag import AgentTask, AgentTaskDAG, AgentTaskStatus
from application.runtime.llm_budget import LLMBudgetExceededError
from domain.runtime.task_result import TaskResult
from application.runtime.task_failure_policy import TaskFailureDisposition, TaskFailurePolicy


class AggregationStatus:
    WAITING = "waiting"
    READY = "ready"
    INCOMPLETE = "incomplete"


@dataclass(frozen=True, slots=True)
class ResolvedTaskOutput:
    run_id: str
    task_id: str
    result_ref: str
    value: Any
    quality_score: float | None = None


@dataclass(frozen=True, slots=True)
class AggregationReport:
    run_id: str
    status: str
    task_results: tuple[TaskResult, ...]
    outputs: Mapping[str, Any]
    failures: Mapping[str, str]
    retryable_task_ids: tuple[str, ...]
    can_replan: bool
    plan_version: int

    def __post_init__(self):
        object.__setattr__(self, "outputs", MappingProxyType(dict(self.outputs)))
        object.__setattr__(self, "failures", MappingProxyType(dict(self.failures)))


@dataclass(frozen=True, slots=True)
class RunFinalResult:
    run_id: str
    idempotency_key: str
    final_answer: str
    created_at: float


class RunFinalResultConflictError(ValueError):
    pass


class RunFinalResultRegistry:
    def __init__(self):
        self._guard = asyncio.Lock()
        self._locks = {}
        self._results = {}

    async def finalize_once(self, run_id, finalizer, report):
        lock = await self._run_lock(run_id)
        async with lock:
            existing = self._results.get(run_id)
            if existing:
                return existing
            answer = finalizer(report)
            answer = await answer if inspect.isawaitable(answer) else answer
            if not isinstance(answer, str) or not answer.strip():
                raise ValueError("final answer must be a non-empty string")
            result = RunFinalResult(run_id, f"{run_id}:final:v1", answer, time.time())
            self._results[run_id] = result
            return result

    async def get(self, run_id):
        return self._results.get(run_id)

    async def _run_lock(self, run_id):
        async with self._guard:
            return self._locks.setdefault(run_id, asyncio.Lock())


class VerificationExecutionError(RuntimeError):
    pass


class TaskResultAggregator:
    def __init__(
        self,
        result_loader: Callable[[str], Any],
        quality_evaluator: Callable[[Any, AgentTask], float] | None = None,
        min_quality: float = 0.5,
        max_replans: int = 1,
        final_result_registry: RunFinalResultRegistry | None = None,
    ):
        if not 0 <= min_quality <= 1 or max_replans < 0:
            raise ValueError("aggregation quality and replan limits are invalid")
        self._result_loader = result_loader
        self._quality_evaluator = quality_evaluator
        self._min_quality = min_quality
        self._max_replans = max_replans
        self._final_results = final_result_registry or RunFinalResultRegistry()

    async def aggregate(self, dag: AgentTaskDAG, plan_version: int = 1, replan_count: int = 0):
        if isinstance(replan_count, bool) or not isinstance(replan_count, int) or replan_count < 0:
            raise ValueError("replan_count must be a non-negative integer")
        result_statuses = {
            AgentTaskStatus.WAITING_HUMAN,
            AgentTaskStatus.WAITING_CLIENT,
            AgentTaskStatus.SUCCEEDED,
            AgentTaskStatus.FAILED,
            AgentTaskStatus.CANCELLED,
            AgentTaskStatus.SKIPPED,
        }
        results = tuple(self._task_result(task) for task in dag.tasks if task.status in result_statuses)
        if not self._all_terminal(dag):
            return self._report(dag, AggregationStatus.WAITING, results, {}, {}, (), False, plan_version)
        outputs, failures = await self._collect_outputs(dag)
        retryable = self._retryable_tasks(dag, failures)
        required_count = sum(1 for task in dag.tasks if task.input.get("required", True) is not False)
        completed_required = sum(1 for task in dag.tasks if task.input.get("required", True) is not False and task.task_id in outputs)
        status = AggregationStatus.READY if not failures and completed_required == required_count else AggregationStatus.INCOMPLETE
        replanable = any(
            TaskFailurePolicy.assess(dag.task_map[task_id], error=dag.task_map[task_id].error or reason).disposition == TaskFailureDisposition.REPLAN
            for task_id, reason in failures.items()
        )
        can_replan = bool(replanable and replan_count < self._max_replans)
        return self._report(dag, status, results, outputs, failures, retryable, can_replan, plan_version)

    async def finalize(self, report: AggregationReport, finalizer):
        if report.status != AggregationStatus.READY:
            raise ValueError("only a fully validated aggregation can be finalized")
        return await self._final_results.finalize_once(report.run_id, finalizer, report)

    async def _collect_outputs(self, dag):
        outputs = {}
        failures = {}
        refs = self._duplicate_refs(dag)
        for task in dag.tasks:
            required = task.input.get("required", True) is not False
            if task.side_effect_state == "uncertain":
                failures[task.task_id] = "side_effect_uncertain"
            elif task.status != AgentTaskStatus.SUCCEEDED:
                if required:
                    failures[task.task_id] = f"task_{task.status.value}"
            elif task.result_ref in refs:
                if required:
                    failures[task.task_id] = "duplicate_result_reference"
            else:
                before = set(failures)
                await self._collect_task_output(task, outputs, failures, dag.run_id)
                if not required and task.task_id not in before:
                    failures.pop(task.task_id, None)
        return outputs, failures

    async def _collect_task_output(self, task, outputs, failures, run_id):
        try:
            output = await self._load_output(task.result_ref)
            self._validate_output_identity(output, run_id, task)
            self._validate_output_schema(output.value, task.output_schema)
            score = self._quality_score(output, task)
            if inspect.isawaitable(score):
                score = await score
            if (
                isinstance(score, bool)
                or not isinstance(score, (int, float))
                or not math.isfinite(float(score))
                or not 0 <= score <= 1
            ):
                raise ValueError("output_quality_score_invalid")
            if score < self._min_quality:
                raise ValueError("output_quality_below_threshold")
            outputs[task.task_id] = output.value
        except LLMBudgetExceededError:
            failures[task.task_id] = "verification_budget_exhausted"
        except VerificationExecutionError:
            failures[task.task_id] = "verification_execution_failed"
        except Exception as error:
            failures[task.task_id] = str(error) if isinstance(error, ValueError) else f"result_load_failed:{type(error).__name__}"

    async def _load_output(self, result_ref):
        output = self._result_loader(result_ref)
        return await output if inspect.isawaitable(output) else output

    def _quality_score(self, output, task):
        if self._quality_evaluator:
            return self._quality_evaluator(output.value, task)
        return output.quality_score if output.quality_score is not None else 1.0

    @staticmethod
    def _validate_output_identity(output, run_id, task):
        if not isinstance(output, ResolvedTaskOutput):
            raise ValueError("result_loader must return ResolvedTaskOutput")
        if (output.run_id, output.task_id, output.result_ref) != (run_id, task.task_id, task.result_ref):
            raise ValueError("task output identity or result reference conflicts")

    @classmethod
    def _validate_output_schema(cls, value, schema):
        if not isinstance(schema, Mapping) or not cls._matches_type(value, schema.get("type")):
            raise ValueError("task output does not match its declared output schema")
        cls._validate_schema_value(value, schema)

    @classmethod
    def _validate_schema_value(cls, value, schema):
        expected = schema.get("type")
        if expected == "object":
            cls._validate_object(value, schema)
        if expected == "array" and schema.get("items"):
            for item in value:
                cls._validate_output_schema(item, schema["items"])
        if "enum" in schema and value not in schema["enum"]:
            raise ValueError("task output is outside its declared enum")

    @classmethod
    def _validate_object(cls, value, schema):
        properties = schema.get("properties") or {}
        required = schema.get("required") or []
        if any(key not in value for key in required):
            raise ValueError("task output is missing required fields")
        if schema.get("additionalProperties") is False and set(value) - set(properties):
            raise ValueError("task output contains unsupported fields")
        for key, item in value.items():
            if key in properties:
                cls._validate_output_schema(item, properties[key])

    @staticmethod
    def _matches_type(value, expected):
        checks = {
            "object": lambda item: isinstance(item, dict),
            "array": lambda item: isinstance(item, list),
            "string": lambda item: isinstance(item, str),
            "integer": lambda item: isinstance(item, int) and not isinstance(item, bool),
            "number": lambda item: isinstance(item, (int, float)) and not isinstance(item, bool),
            "boolean": lambda item: isinstance(item, bool),
            "null": lambda item: item is None,
        }
        return expected in checks and checks[expected](value)

    @staticmethod
    def _duplicate_refs(dag):
        refs = [task.result_ref for task in dag.tasks if task.status == AgentTaskStatus.SUCCEEDED and task.result_ref]
        return {ref for ref in refs if refs.count(ref) > 1}

    @staticmethod
    def _retryable_tasks(dag, failures):
        tasks = dag.task_map
        retryable = []
        for task_id, reason in failures.items():
            task = tasks.get(task_id)
            if task is None or task.side_effect_state != "none" or reason == "duplicate_result_reference":
                continue
            if task.status == AgentTaskStatus.FAILED:
                if TaskFailurePolicy.assess(task, error=task.error or reason).retryable:
                    retryable.append(task_id)
            elif task.status == AgentTaskStatus.SUCCEEDED and (
                reason in {
                    "task output does not match schema",
                    "task output does not match its declared output schema",
                    "task output is missing required fields",
                    "task output contains unsupported fields",
                    "task output is outside its declared enum",
                    "output_quality_below_threshold",
                    "output_quality_score_invalid",
                }
                or task.retry_count + 1 < task.retry_policy.max_attempts
            ):
                retryable.append(task_id)
        return tuple(retryable)

    @staticmethod
    def _all_terminal(dag):
        terminal = {
            AgentTaskStatus.SUCCEEDED, AgentTaskStatus.FAILED,
            AgentTaskStatus.CANCELLED, AgentTaskStatus.SKIPPED,
        }
        return all(task.status in terminal for task in dag.tasks)

    @staticmethod
    def _task_result(task):
        return TaskResult(
            task_id=task.task_id,
            run_id=task.run_id,
            agent_name=task.agent_name,
            status=task.status,
            result_ref=task.result_ref,
            error_code=task.error,
            retry_count=task.retry_count,
            started_at=task.started_at or task.created_at,
            finished_at=task.finished_at,
            metadata={
                "dependencies": task.dependencies,
                "model_id": task.model_id,
                "priority": task.priority,
                "side_effect_state": task.side_effect_state,
                "effect": task.input.get("effect"),
                "effect": task.input.get("effect"),
            },
        )

    @staticmethod
    def _report(dag, status, results, outputs, failures, retryable, can_replan, plan_version):
        return AggregationReport(
            dag.run_id, status, results, outputs, failures, retryable, can_replan, plan_version
        )
