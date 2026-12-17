import asyncio
import json
import math
import inspect
import os
import time
import uuid
from contextlib import AsyncExitStack
from typing import Any, Callable, Mapping

from application.runtime.task_context import TaskContextFactory
from application.runtime.task_dag_scheduler import TaskExecutionOutcome
from application.runtime.task_result_aggregator import ResolvedTaskOutput
from domain.runtime.task_dag import AgentTask, AgentTaskStatus
from clients.agents.agent_base import AgentStatus
from domain.sensitive_data import redact_persisted_data


class AgentTaskDispatcher:
    def __init__(
        self,
        agents: Mapping[str, Any],
        context_provider: Callable[[], Mapping[str, Any]],
        private_contexts_provider: Callable[[], dict],
        resource_lock_manager=None,
        stream_callback=None,
        pending_executor=None,
        result_storage=None,
        tool_call_budget=None,
        allowed_agent_names=None,
    ):
        if not isinstance(agents, Mapping):
            raise TypeError("agents must be a mapping")
        if not callable(context_provider) or not callable(private_contexts_provider):
            raise TypeError("runtime context providers must be callable")
        self._agents = agents
        self._allowed_agent_names = frozenset(allowed_agent_names if allowed_agent_names is not None else agents)
        if not self._allowed_agent_names.issubset(set(agents)):
            raise ValueError("dispatcher allowlist contains an unregistered Agent")
        self._context_provider = context_provider
        self._private_contexts_provider = private_contexts_provider
        self._resource_lock_manager = resource_lock_manager
        self._stream_callback = stream_callback
        self._pending_executor = pending_executor
        self._result_storage = result_storage
        self._tool_call_budget = tool_call_budget
        self._agent_locks = {}
        self._pending_lock = asyncio.Lock()
        self._outputs = {}
        self._stream_lock = asyncio.Lock()

    async def execute(self, task: AgentTask) -> TaskExecutionOutcome:
        self._assert_agent_allowed(task)
        if not isinstance(task.input, Mapping):
            raise TypeError("task input must be a mapping")
        from clients.agents.plan_validator import AgentPlanValidator
        AgentPlanValidator._validate_json_schema(dict(task.input), task.input_schema)
        agent = self._agents.get(task.agent_name)
        if agent is None:
            raise ValueError(f"agent is not registered: {task.agent_name}")
        existing = self._existing_result_outcome(task)
        if existing is not None:
            return existing
        lock = self._agent_locks.setdefault(task.agent_name, asyncio.Lock())
        async with lock:
            async with AsyncExitStack() as stack:
                if self._resource_lock_manager is not None:
                    for resource_tag in sorted(task.resource_tags):
                        await stack.enter_async_context(self._resource_lock_manager.acquire(resource_tag))
                context = self._context_provider()
                private_contexts = self._private_contexts_provider()
                factory = TaskContextFactory(task.run_id, context, private_contexts)
                execution = factory.create(task)
                execution_input, dependency_results, dependency_refs = self._prepare_task_input(task, context)
                AgentPlanValidator._validate_json_schema(execution_input, task.input_schema)
                agent_context = execution.agent_context()
                agent_context["current_task"] = _clone(execution_input)
                agent_context["task_input"] = _clone(execution_input)
                agent_context["dependency_results"] = dependency_results
                agent_context["dependency_result_refs"] = dependency_refs
                agent_context["task_output_schema"] = dict(task.output_schema)
                agent_context["task_attempt"] = task.retry_count + 1
                if self._tool_call_budget is not None:
                    agent_context["_tool_call_budget"] = self._tool_call_budget
                result = await agent.execute(
                    execution_input,
                    agent_context,
                    execution.private_context,
                    self._task_stream_callback(),
                )
                if result.private_data:
                    execution.private_context.update(result.private_data)
                private_contexts[task.agent_name] = execution.private_context
                return self._outcome(task, result, execution_input)

    async def resume(self, task, pending, decision, result):
        self._assert_agent_allowed(task)
        existing = self._existing_result_outcome(task)
        if existing is not None:
            return existing
        if pending.kind == "client_execution_required":
            if decision != "client_result":
                raise ValueError("client task requires a client_result decision")
            if not isinstance(result, Mapping) or not isinstance(result.get("success"), bool):
                raise ValueError("client execution result is invalid")
            agent = self._agents.get(task.agent_name)
            if agent is None:
                raise ValueError(f"agent is not registered: {task.agent_name}")
            lock = self._agent_locks.setdefault(task.agent_name, asyncio.Lock())
            async with lock:
                async with AsyncExitStack() as stack:
                    if self._resource_lock_manager is not None:
                        for resource_tag in sorted(task.resource_tags):
                            await stack.enter_async_context(self._resource_lock_manager.acquire(resource_tag))
                    context = self._context_provider()
                    private_contexts = self._private_contexts_provider()
                    execution = TaskContextFactory(task.run_id, context, private_contexts).create(task)
                    execution_input, dependency_results, dependency_refs = self._prepare_task_input(task, context)
                    AgentPlanValidator._validate_json_schema(execution_input, task.input_schema)
                    agent_context = execution.agent_context()
                    agent_context["current_task"] = _clone(execution_input)
                    agent_context["task_input"] = _clone(execution_input)
                    agent_context["dependency_results"] = dependency_results
                    agent_context["dependency_result_refs"] = dependency_refs
                    agent_context["task_output_schema"] = dict(task.output_schema)
                    agent_context["task_attempt"] = task.retry_count + 1
                    if self._tool_call_budget is not None:
                        agent_context["_tool_call_budget"] = self._tool_call_budget
                    agent_context["last_client_execution"] = {
                        "success": result["success"],
                        "data": result.get("data"),
                        "error": result.get("error", ""),
                        "execution_id": pending.execution_id,
                    }
                    agent_result = await agent.execute(
                        execution_input,
                        agent_context,
                        execution.private_context,
                        self._task_stream_callback(),
                    )
                    if agent_result.private_data:
                        execution.private_context.update(agent_result.private_data)
                    private_contexts[task.agent_name] = execution.private_context
                    return self._outcome(task, agent_result, execution_input)

        if not callable(self._pending_executor):
            raise RuntimeError("human pending execution handler is not configured")
        lock = self._agent_locks.setdefault(task.agent_name, asyncio.Lock())
        async with self._pending_lock:
            async with lock:
                async with AsyncExitStack() as stack:
                    if self._resource_lock_manager is not None:
                        for resource_tag in sorted(task.resource_tags):
                            await stack.enter_async_context(self._resource_lock_manager.acquire(resource_tag))
                    outcome = self._pending_executor(task, pending, decision, result)
                    outcome = await outcome if asyncio.iscoroutine(outcome) else outcome
        if not isinstance(outcome, TaskExecutionOutcome):
            raise TypeError("pending executor must return TaskExecutionOutcome")
        return outcome

    def _prepare_task_input(self, task, context):
        dependency_refs = self._dependency_result_refs(task, context)
        dependency_results = {}
        for dependency_id, result_ref in dependency_refs.items():
            output = self.load_output(result_ref)
            if output is None or output.run_id != task.run_id or output.task_id != dependency_id:
                raise ValueError(f"dependency task result is unavailable: {dependency_id}")
            dependency_results[dependency_id] = _clone(output.value)
        execution_input = _clone(task.input)
        bindings = execution_input.pop("input_bindings", [])
        from clients.agents.plan_validator import AgentPlanValidator
        bindings = AgentPlanValidator._normalize_input_bindings(bindings, task.dependencies)
        for binding in bindings:
            source_task_id = binding["source_task_id"]
            if source_task_id not in dependency_results:
                raise ValueError("input binding references an unavailable dependency")
            value = self._resolve_json_pointer(dependency_results[source_task_id], binding["source_path"])
            target_parts = binding["target"].split(".")[1:]
            target = execution_input.setdefault("arguments", {})
            if not isinstance(target, dict):
                raise ValueError("input binding arguments target is not an object")
            for part in target_parts[:-1]:
                nested = target.setdefault(part, {})
                if not isinstance(nested, dict):
                    raise ValueError("input binding target path crosses a non-object value")
                target = nested
            target[target_parts[-1]] = _clone(value)
        return execution_input, dependency_results, dependency_refs

    @staticmethod
    def _resolve_json_pointer(value, pointer):
        current = value
        for raw_part in pointer.split("/")[1:]:
            part = raw_part.replace("~1", "/").replace("~0", "~")
            if isinstance(current, Mapping):
                if part not in current:
                    raise ValueError("input binding source path does not exist")
                current = current[part]
            elif isinstance(current, (list, tuple)):
                try:
                    index = int(part)
                except (TypeError, ValueError) as error:
                    raise ValueError("input binding array index is invalid") from error
                if index < 0 or index >= len(current):
                    raise ValueError("input binding array index is out of range")
                current = current[index]
            else:
                raise ValueError("input binding source path crosses a scalar value")
        return current

    def _dependency_result_refs(self, task, context):
        if not task.dependencies:
            return {}
        snapshot = context.get("task_dag")
        if not isinstance(snapshot, Mapping) or snapshot.get("run_id") != task.run_id:
            raise ValueError("dependency task snapshot is unavailable")
        tasks = snapshot.get("tasks")
        if not isinstance(tasks, list):
            raise ValueError("dependency task snapshot is invalid")
        by_id = {
            item.get("task_id"): item
            for item in tasks
            if isinstance(item, Mapping) and isinstance(item.get("task_id"), str)
        }
        refs = {}
        for dependency_id in task.dependencies:
            dependency = by_id.get(dependency_id)
            if not isinstance(dependency, Mapping) or dependency.get("status") != AgentTaskStatus.SUCCEEDED.value:
                raise ValueError(f"dependency task is not successful: {dependency_id}")
            result_ref = dependency.get("result_ref")
            if not isinstance(result_ref, str) or not result_ref:
                raise ValueError(f"dependency task result reference is missing: {dependency_id}")
            refs[dependency_id] = result_ref
        return refs

    def _load_dependency_results(self, task, context):
        refs = self._dependency_result_refs(task, context)
        outputs = {}
        for dependency_id, result_ref in refs.items():
            output = self.load_output(result_ref)
            if output is None or output.run_id != task.run_id or output.task_id != dependency_id:
                raise ValueError(f"dependency task result is unavailable: {dependency_id}")
            outputs[dependency_id] = _clone(output.value)
        return outputs

    def _existing_result_outcome(self, task):
        result_ref = self.result_ref_for(task)
        try:
            persisted = self.load_output(result_ref)
        except ValueError:
            return TaskExecutionOutcome(
                AgentTaskStatus.FAILED,
                error="persisted_task_result_unavailable",
                side_effect_state=self._failure_side_effect(task),
            )
        if persisted is None:
            return None
        if persisted.agent_name != task.agent_name:
            return TaskExecutionOutcome(
                AgentTaskStatus.FAILED,
                error="persisted_task_agent_identity_conflict",
                side_effect_state=self._failure_side_effect(task),
            )
        return TaskExecutionOutcome(
            AgentTaskStatus.SUCCEEDED,
            result_ref=result_ref,
            side_effect_state=self._success_side_effect(task),
        )

    def _outcome(self, task, result, input_data=None):
        input_data = input_data if isinstance(input_data, Mapping) else task.input
        if result.status in {AgentStatus.SUCCESS, AgentStatus.CONTINUE, AgentStatus.COMPLETE}:
            result_ref = self.result_ref_for(task)
            quality = result.metadata.get("quality_score") if isinstance(result.metadata, dict) else None
            if quality is not None and (
                isinstance(quality, bool)
                or not isinstance(quality, (int, float))
                or not math.isfinite(quality)
                or not 0 <= quality <= 1
            ):
                quality = 0.0
            output = ResolvedTaskOutput(
                task.run_id,
                task.task_id,
                result_ref,
                result.data,
                quality,
                task.agent_name,
            )
            self._outputs[result_ref] = output
            self._persist_output(output)
            side_effect = "committed" if input_data.get("effect") in {"write", "idempotent_write", "non_idempotent_write"} else "none"
            return TaskExecutionOutcome(
                AgentTaskStatus.SUCCEEDED,
                result_ref=result_ref,
                side_effect_state=side_effect,
            )
        if result.status == AgentStatus.NEEDS_HUMAN:
            return self._pending_outcome(task, result, False, input_data)
        if result.status == AgentStatus.NEEDS_CLIENT_EXECUTION:
            return self._pending_outcome(task, result, True, input_data)
        if result.status == AgentStatus.FAILURE:
            return TaskExecutionOutcome(
                AgentTaskStatus.FAILED,
                error="agent_execution_failed",
                side_effect_state=self._failure_side_effect(task),
            )
        if result.status == AgentStatus.NEEDS_RETRY:
            return TaskExecutionOutcome(
                AgentTaskStatus.FAILED,
                error="agent_requested_retry",
                side_effect_state=self._failure_side_effect(task),
            )
        return TaskExecutionOutcome(
            AgentTaskStatus.FAILED,
            error="unsupported_agent_status",
            side_effect_state=self._failure_side_effect(task),
        )

    def _pending_outcome(self, task, result, client_execution, input_data=None):
        context = self._context_provider()
        data = result.data if isinstance(result.data, dict) else {}
        input_data = input_data if isinstance(input_data, Mapping) else task.input
        pending_id = str(data.get("pending_id") or uuid.uuid4())
        client_id = context.get("client_id")
        owner_id = context.get("owner_id")
        subject = str(client_id or owner_id or "").strip()
        if not subject:
            raise ValueError("pending execution requires an authenticated execution subject")
        if client_execution:
            kind = "client_execution_required"
            ttl_name = "CLIENT_EXECUTION_PENDING_TTL_SECONDS"
            default_ttl = 900
        else:
            allowed = {
                "operation_approval",
                "tool_approval",
                "mcp_auth_required",
                "write_outcome_confirmation",
            }
            candidate = data.get("kind") or data.get("action") or "tool_approval"
            kind = candidate if isinstance(candidate, str) and candidate in allowed else "tool_approval"
            ttl_name = "HUMAN_APPROVAL_PENDING_TTL_SECONDS"
            default_ttl = 600
        try:
            ttl = float(os.getenv(ttl_name, str(default_ttl)))
        except (TypeError, ValueError):
            ttl = float(default_ttl)
        if not 0 < ttl <= 86400:
            ttl = float(default_ttl)
        expires_at = time.time() + ttl
        payload = {
            "pending_id": pending_id,
            "execution_id": pending_id,
            "run_id": task.run_id,
            "task_id": task.task_id,
            "agent": task.agent_name,
            "agent_name": task.agent_name,
            "session_id": context.get("session_id") or "",
            "owner_id": owner_id or "",
            "client_id": client_id or "",
            "tool": data.get("tool") or data.get("tool_name") or input_data.get("tool_name") or "",
            "task": data.get("task") or data.get("description") or input_data.get("description") or "",
            "arguments": data.get("arguments") or input_data.get("arguments") or {},
            "original_query": context.get("original_query") or "",
            "kind": kind,
            "status": "pending",
            "expires_at": expires_at,
            "resume_strategy": "resume_after_client_result" if client_execution else "resume_after_decision",
        }
        for key in (
            "action",
            "provider",
            "resource_metadata",
            "safety",
            "scope",
            "authorize_url",
            "state",
            "redirect_uri",
            "effect",
            "idempotency_key",
            "operation",
            "arguments_fingerprint",
            "tool_schema_version",
            "tool_identity_fingerprint",
            "request_correlation_id",
            "required_capability",
            "backend_available",
            "reason",
        ):
            if data.get(key) not in (None, ""):
                payload[key] = data[key]
        if payload.get("effect") in (None, "") and input_data.get("effect"):
            payload["effect"] = input_data["effect"]
        if payload.get("idempotency_key") in (None, "") and input_data.get("idempotency_key"):
            payload["idempotency_key"] = input_data["idempotency_key"]
        if client_execution:
            payload["execution_location"] = "client"
            payload["client_capabilities"] = list(context.get("client_capabilities") or [])
        else:
            agent = self._agents.get(task.agent_name)
            tools = getattr(agent, "tools", {})
            tool_info = tools.get(payload["tool"]) if isinstance(tools, Mapping) else None
            identity_builder = getattr(agent, "_tool_identity_fingerprint", None)
            if isinstance(tool_info, dict) and callable(identity_builder):
                payload["tool_identity_fingerprint"] = identity_builder(tool_info)
                payload.setdefault("tool_schema_version", str(tool_info.get("schema_version") or "1"))
                payload.setdefault("effect", tool_info.get("effect") or "unknown")
        return TaskExecutionOutcome(
            AgentTaskStatus.WAITING_CLIENT if client_execution else AgentTaskStatus.WAITING_HUMAN,
            pending_id=pending_id,
            agent_name=task.agent_name,
            execution_subject=subject,
            pending_kind=kind,
            pending_payload=payload,
            expires_at=expires_at,
            side_effect_state="uncertain" if kind == "write_outcome_confirmation" else "not_started",
        )

    @staticmethod
    def _failure_side_effect(task):
        effect = task.input.get("effect")
        return "none" if effect in {None, "", "read", "none"} else "uncertain"

    @staticmethod
    def _success_side_effect(task):
        effect = task.input.get("effect")
        return "none" if effect in {None, "", "read", "none"} else "committed"

    def set_allowed_agent_names(self, agent_names):
        allowed = frozenset(agent_names)
        if not allowed or not allowed.issubset(set(self._agents)):
            raise ValueError("dispatcher allowlist must contain registered Agents")
        self._allowed_agent_names = allowed

    def _assert_agent_allowed(self, task):
        if task.agent_name not in self._allowed_agent_names:
            raise PermissionError("task Agent is outside the Run delegation allowlist")

    def set_stream_callback(self, callback):
        self._stream_callback = callback if callable(callback) else None

    def _task_stream_callback(self):
        if not callable(self._stream_callback):
            return None

        async def emit(chunk):
            async with self._stream_lock:
                result = self._stream_callback(chunk)
                if inspect.isawaitable(result):
                    await result

        return emit

    @property
    def agent_names(self):
        return frozenset(self._agents)

    @property
    def agent_descriptions(self):
        descriptions = []
        for name, agent in sorted(self._agents.items()):
            description = getattr(agent, "description", None)
            if not isinstance(description, str) or not description.strip():
                description = agent.__class__.__name__
            capabilities = getattr(agent, "capabilities", ())
            if not isinstance(capabilities, (list, tuple, set, frozenset)):
                capabilities = ()
            descriptions.append({
                "agent_name": name,
                "description": description[:256],
                "capabilities": [str(value)[:64] for value in list(capabilities)[:16]],
            })
        return tuple(descriptions)

    def load_output(self, result_ref: str):
        output = self._outputs.get(result_ref)
        if output is not None or self._result_storage is None:
            return output
        run_id, task_id, attempt = self._parse_result_ref(result_ref)
        record = self._result_storage.load(self._result_storage_key(run_id, task_id, attempt))
        if record is None and attempt == 0:
            record = self._result_storage.load(f"agent_task_result:{run_id}:{task_id}")
        if not isinstance(record, dict) or record.get("schema_version") != 1:
            return None
        if (
            record.get("run_id") != run_id
            or record.get("task_id") != task_id
            or record.get("result_ref") != result_ref
            or record.get("attempt", attempt) != attempt
        ):
            raise ValueError("persisted task result identity conflicts")
        if record.get("available") is not True:
            raise ValueError("persisted task result is unavailable after sensitive-data redaction")
        output = ResolvedTaskOutput(
            run_id,
            task_id,
            result_ref,
            record.get("value"),
            record.get("quality_score"),
            record.get("agent_name"),
        )
        self._outputs[result_ref] = output
        return output

    def get_output(self, result_ref: str):
        return self.load_output(result_ref)

    def _persist_output(self, output):
        if self._result_storage is None:
            return
        value = _json_value(output.value)
        available = value is not _UNAVAILABLE
        if available:
            safe_value = redact_persisted_data(value)
            available = safe_value == value
        else:
            safe_value = None
        _, _, attempt = self._parse_result_ref(output.result_ref)
        record = {
            "schema_version": 1,
            "run_id": output.run_id,
            "task_id": output.task_id,
            "agent_name": output.agent_name,
            "attempt": attempt,
            "result_ref": output.result_ref,
            "quality_score": output.quality_score,
            "available": available,
            "value": safe_value if available else None,
        }
        saved = self._result_storage.save(
            self._result_storage_key(output.run_id, output.task_id, attempt),
            record,
        )
        if not saved:
            raise RuntimeError("task result persistence failed")

    @staticmethod
    def result_ref_for(task):
        return f"task-result://{task.run_id}/{task.task_id}?attempt={task.retry_count}"

    @staticmethod
    def _result_storage_key(run_id, task_id, attempt):
        return f"agent_task_result:{run_id}:{task_id}:{attempt}"

    @staticmethod
    def _parse_result_ref(result_ref):
        prefix = "task-result://"
        if not isinstance(result_ref, str) or not result_ref.startswith(prefix):
            raise ValueError("task result reference is invalid")
        identity, separator, attempt_value = result_ref[len(prefix):].partition("?attempt=")
        parts = identity.split("/", 1)
        if len(parts) != 2 or not all(parts):
            raise ValueError("task result reference is invalid")
        if not separator:
            attempt = 0
        else:
            try:
                attempt = int(attempt_value)
            except (TypeError, ValueError):
                raise ValueError("task result reference attempt is invalid")
            if attempt < 0:
                raise ValueError("task result reference attempt is invalid")
        return parts[0], parts[1], attempt

    @property
    def outputs(self):
        return dict(self._outputs)


_UNAVAILABLE = object()


def _json_value(value):
    if isinstance(value, Mapping):
        result = {}
        for key, item in value.items():
            if not isinstance(key, str):
                return _UNAVAILABLE
            normalized = _json_value(item)
            if normalized is _UNAVAILABLE:
                return _UNAVAILABLE
            result[key] = normalized
        return result
    if isinstance(value, (list, tuple)):
        result = [_json_value(item) for item in value]
        return _UNAVAILABLE if any(item is _UNAVAILABLE for item in result) else result
    if value is None or isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return value
    return _UNAVAILABLE



def _clone(value):
    if isinstance(value, Mapping):
        return {key: _clone(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clone(item) for item in value]
    return value
