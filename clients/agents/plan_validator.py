from collections.abc import Mapping
from typing import Any

from clients.agents.execution_policy import client_capability_allowed, is_client_only_task
from domain.runtime.task_dag import AgentTask, AgentTaskDAG, TaskRetryPolicy


AGENT_NAMES = {
    "llm": "task_llm",
    "rag": "task_rag",
    "mcp": "task_mcp",
    "rest": "task_figma",
    "skill": "task_skill",
}
SCHEMA_TYPES = {"object", "array", "string", "number", "integer", "boolean", "null"}


class PlanValidationError(ValueError):
    pass


class AgentPlanValidator:
    def __init__(self, policy: Mapping[str, Any] | None = None):
        self.policy = self._normalize_policy(policy or {})

    def validate(self, plan_data: Mapping[str, Any], context: Mapping[str, Any], run_id: str) -> AgentTaskDAG:
        try:
            policy = self._normalize_policy({
                **self.policy,
                **(context.get("planning_policy") or {}),
            })
            tasks = self._validate_plan_shape(plan_data, policy)
            normalized = self._normalize_tasks(tasks, context, run_id, policy)
            dag = AgentTaskDAG(run_id, tuple(normalized))
            if not any(task.required for task in dag.tasks):
                raise PlanValidationError("plan must contain at least one required task")
            allowed = set(policy.get("allowed_agent_types") or AGENT_NAMES)
            dag.validate({AGENT_NAMES[item] for item in allowed if item in AGENT_NAMES}, self._validate_task_input)
            self._validate_budgets(dag, policy)
            return dag
        except PlanValidationError:
            raise
        except (TypeError, ValueError, KeyError) as error:
            raise PlanValidationError(str(error)) from error

    def _normalize_policy(self, policy):
        return {
            "max_tasks": int(policy.get("max_tasks", 12)),
            "max_dependencies": int(policy.get("max_dependencies", 36)),
            "max_dependency_depth": int(policy.get("max_dependency_depth", 8)),
            "max_total_timeout_seconds": float(policy.get("max_total_timeout_seconds", 1800)),
            "max_total_attempts": int(policy.get("max_total_attempts", 24)),
            "max_task_timeout_seconds": float(policy.get("max_task_timeout_seconds", 600)),
            "allowed_agent_types": tuple(policy.get("allowed_agent_types") or AGENT_NAMES),
        }

    def _validate_plan_shape(self, plan_data, policy):
        if not isinstance(plan_data, Mapping) or plan_data.get("completed") is not False:
            raise PlanValidationError("plan must be an object with completed=false")
        tasks = plan_data.get("plan")
        if not isinstance(tasks, list) or not tasks:
            raise PlanValidationError("plan must contain at least one task")
        if len(tasks) > policy["max_tasks"]:
            raise PlanValidationError("plan exceeds the task count limit")
        return tasks

    def _normalize_tasks(self, tasks, context, run_id, policy):
        capabilities = self._capability_map(context)
        normalized = []
        for item in tasks:
            normalized.append(self._normalize_task(item, capabilities, context, run_id, policy))
        return normalized

    def _normalize_task(self, item, capabilities, context, run_id, policy):
        if not isinstance(item, Mapping):
            raise PlanValidationError("each task must be an object")
        self._validate_task_fields(item)
        agent_type = str(item.get("agent_type") or "").lower()
        agent_name = AGENT_NAMES.get(agent_type)
        if not agent_name or agent_type not in policy["allowed_agent_types"]:
            raise PlanValidationError("task agent_type is not allowed")
        task_input = self._task_input(item, agent_type, capabilities, context)
        task_input["input_bindings"] = self._normalize_input_bindings(
            item.get("input_bindings"),
            item["dependencies"],
        )
        model_id = self._resolve_model_id(item.get("model_id"), context)
        if model_id:
            task_input["model_id"] = model_id
        retry = self._retry_policy(item.get("retry_policy") or {})
        required = item.get("required", True)
        if not isinstance(required, bool):
            raise PlanValidationError("task required must be a boolean")
        return AgentTask(
            task_id=item["task_id"],
            run_id=run_id,
            agent_name=agent_name,
            input=task_input,
            dependencies=tuple(item.get("dependencies") or ()),
            priority=item.get("priority", 0),
            timeout_seconds=item.get("timeout_seconds", 300),
            retry_policy=retry,
            resource_tags=tuple(item.get("resource_tags") or ()),
            input_schema=self._input_schema(agent_type),
            output_schema=self._output_schema(item["output_schema"]),
            model_id=model_id,
            required=required,
        )

    @staticmethod
    def _validate_task_fields(item):
        required = {"task_id", "description", "agent_type", "dependencies", "output_schema"}
        optional = {"tool_name", "skill_name", "execution_location", "arguments", "idempotency_key", "priority", "timeout_seconds", "retry_policy", "resource_tags", "model_id", "required", "input_bindings"}
        if not required.issubset(item):
            raise PlanValidationError("task is missing required fields")
        if set(item) - required - optional:
            raise PlanValidationError("task contains unsupported fields")
        if not isinstance(item["task_id"], str) or not item["task_id"].strip():
            raise PlanValidationError("task_id is required")
        if not isinstance(item["description"], str) or not item["description"].strip():
            raise PlanValidationError("task description is required")
        if not isinstance(item["dependencies"], list):
            raise PlanValidationError("task dependencies must be an array")

    def _task_input(self, item, agent_type, capabilities, context):
        task = dict(item)
        task["agent_type"] = agent_type
        task["execution_location"] = str(item.get("execution_location") or "server").lower()
        if task["execution_location"] not in {"server", "client"}:
            raise PlanValidationError("execution_location is invalid")
        if is_client_only_task(task, context):
            task["execution_location"] = "client"
        task_probe = {**task, "execution_location": "server"}
        client_only = is_client_only_task(task_probe, context)
        if client_only and task["execution_location"] != "client":
            raise PlanValidationError("local machine tasks must use client execution")
        if task["execution_location"] == "client" and not client_only:
            raise PlanValidationError("client execution is only allowed for local machine tasks")
        if task["execution_location"] == "client":
            task["effect"] = "non_idempotent_write"
        if task["execution_location"] == "client" and not client_capability_allowed(task, context):
            raise PlanValidationError("client capability is not authorized")
        if agent_type in {"mcp", "rest", "skill"} and task["execution_location"] != "client":
            self._validate_tool_capability(task, agent_type, capabilities)
        elif task.get("tool_name") and task["execution_location"] != "client":
            raise PlanValidationError("tool_name is only allowed for registered tool tasks")
        return task

    def _validate_tool_capability(self, task, agent_type, capabilities):
        name = task.get("tool_name")
        if not isinstance(name, str) or not name.strip():
            raise PlanValidationError("tool_name is required for registered tool tasks")
        capability = capabilities.get((agent_type, name))
        if capability is None:
            raise PlanValidationError("tool is not available in the registered capability set")
        if not capability.get("permission"):
            raise PlanValidationError("tool capability has no permission binding")
        arguments = task.get("arguments") or {}
        if not isinstance(arguments, dict):
            raise PlanValidationError("tool arguments must be an object")
        self._validate_json_schema(arguments, capability.get("input_schema") or {"type": "object"})
        task["arguments"] = arguments
        task["permission"] = capability["permission"]
        task["safety_level"] = capability.get("safety_level")
        task["effect"] = capability.get("effect") or "unknown"
        task["idempotency_key"] = (
            task.get("idempotency_key")
            or arguments.get("idempotency_key")
            or capability.get("idempotency_key")
        )
        task["requires_approval"] = bool(capability.get("requires_approval"))
        task["capability_id"] = capability.get("id")
        if agent_type == "skill":
            task["skill_name"] = capability.get("skill_name")
            if not task["skill_name"]:
                raise PlanValidationError("skill capability has no registered skill identity")

    @staticmethod
    def _capability_map(context):
        result = {}
        for capability in context.get("capabilities") or []:
            if not isinstance(capability, Mapping):
                continue
            kind = str(capability.get("kind") or "").lower()
            if kind in {"mcp", "rest", "skill"} and capability.get("name"):
                result[(kind, str(capability["name"]))] = capability
        return result

    @staticmethod
    def _resolve_model_id(model_id, context):
        policy = context.get("planning_policy") or {}
        allowed = set(policy.get("allowed_model_ids") or context.get("allowed_model_ids") or ())
        default = context.get("default_model_id")
        selected = model_id or default
        if selected is not None and selected not in allowed:
            raise PlanValidationError("model_id is not in the server allowlist")
        return selected

    @staticmethod
    def _normalize_input_bindings(bindings, dependencies):
        if bindings is None:
            return []
        if not isinstance(bindings, list) or len(bindings) > 32:
            raise PlanValidationError("input_bindings must be a bounded array")
        normalized = []
        for binding in bindings:
            if not isinstance(binding, Mapping) or set(binding) != {"target", "source_task_id", "source_path"}:
                raise PlanValidationError("each input binding must define target, source_task_id and source_path")
            target = binding.get("target")
            source_task_id = binding.get("source_task_id")
            source_path = binding.get("source_path")
            if not isinstance(target, str) or not target.startswith("arguments."):
                raise PlanValidationError("input binding target must be inside tool arguments")
            target_parts = target.split(".")
            if any(not part or part in {"__proto__", "prototype", "constructor"} for part in target_parts):
                raise PlanValidationError("input binding target path is invalid")
            if not isinstance(source_task_id, str) or source_task_id not in dependencies:
                raise PlanValidationError("input binding source must be a declared dependency")
            if not isinstance(source_path, str) or not source_path.startswith("/") or len(source_path) > 512:
                raise PlanValidationError("input binding source_path must be a JSON Pointer")
            pointer_parts = source_path.split("/")[1:]
            if any(part in {"__proto__", "prototype", "constructor"} for part in pointer_parts):
                raise PlanValidationError("input binding source path is invalid")
            normalized.append({
                "target": target,
                "source_task_id": source_task_id,
                "source_path": source_path,
            })
        return normalized

    def _retry_policy(self, value):
        if not isinstance(value, Mapping):
            raise PlanValidationError("retry_policy must be an object")
        return TaskRetryPolicy(
            max_attempts=value.get("max_attempts", 1),
            backoff_seconds=value.get("backoff_seconds", 0),
            max_backoff_seconds=value.get("max_backoff_seconds", 60),
        )

    @staticmethod
    def _input_schema(agent_type):
        properties = {
            "task_id": {"type": "string"},
            "description": {"type": "string"},
            "agent_type": {"type": "string"},
            "dependencies": {"type": "array"},
        }
        if agent_type in {"mcp", "rest"}:
            properties.update({"tool_name": {"type": "string"}, "arguments": {"type": "object"}})
        if agent_type == "skill":
            properties.update({
                "skill_name": {"type": "string"},
                "tool_name": {"type": "string"},
                "arguments": {"type": "object"},
            })
        return {"type": "object", "required": ["task_id", "description", "agent_type", "dependencies"], "properties": properties}

    @staticmethod
    def _output_schema(schema):
        if not isinstance(schema, Mapping) or schema.get("type") not in SCHEMA_TYPES:
            raise PlanValidationError("output_schema must declare a supported JSON Schema type")
        cls = AgentPlanValidator
        cls._validate_schema_definition(schema)
        return dict(schema)

    @classmethod
    def _validate_schema_definition(cls, schema):
        if not isinstance(schema, Mapping) or schema.get("type") not in SCHEMA_TYPES:
            raise PlanValidationError("JSON Schema definition is invalid")
        if schema.get("type") == "object":
            properties = schema.get("properties") or {}
            if not isinstance(properties, Mapping):
                raise PlanValidationError("JSON Schema properties must be an object")
            required = schema.get("required") or []
            if not isinstance(required, list) or any(item not in properties for item in required):
                raise PlanValidationError("JSON Schema required fields must exist in properties")
            for item in properties.values():
                cls._validate_schema_definition(item)
        if schema.get("type") == "array" and schema.get("items"):
            cls._validate_schema_definition(schema["items"])
        if "enum" in schema and not isinstance(schema["enum"], list):
            raise PlanValidationError("JSON Schema enum must be an array")

    def _validate_budgets(self, dag, policy):
        tasks = dag.tasks
        if sum(len(task.dependencies) for task in tasks) > policy["max_dependencies"]:
            raise PlanValidationError("plan exceeds the dependency limit")
        if sum(task.timeout_seconds for task in tasks) > policy["max_total_timeout_seconds"]:
            raise PlanValidationError("plan exceeds the total timeout budget")
        if any(task.timeout_seconds > policy["max_task_timeout_seconds"] for task in tasks):
            raise PlanValidationError("task timeout exceeds the per-task limit")
        if sum(task.retry_policy.max_attempts for task in tasks) > policy["max_total_attempts"]:
            raise PlanValidationError("plan exceeds the retry attempt budget")
        self._validate_dependency_depth(dag, policy["max_dependency_depth"])

    def _validate_dependency_depth(self, dag, max_depth):
        depths = {}
        for task in self._topological_tasks(dag):
            depths[task.task_id] = 1 + max((depths[item] for item in task.dependencies), default=0)
        if max(depths.values(), default=0) > max_depth:
            raise PlanValidationError("plan exceeds the dependency depth limit")

    @staticmethod
    def _topological_tasks(dag):
        tasks = dag.task_map
        remaining = {task.task_id: set(task.dependencies) for task in dag.tasks}
        ordered = []
        while remaining:
            ready = [task_id for task_id, dependencies in remaining.items() if not dependencies]
            for task_id in ready:
                ordered.append(tasks[task_id])
                remaining.pop(task_id)
            for dependencies in remaining.values():
                dependencies.difference_update(ready)
        return ordered

    def _validate_task_input(self, agent_name, value, schema):
        if not isinstance(value, dict) or not isinstance(schema, Mapping):
            return False
        if not all(isinstance(value.get(key), str) and value[key].strip() for key in schema.get("required", ()) if key in {"task_id", "description", "agent_type"}):
            return False
        return value.get("agent_type") in AGENT_NAMES and AGENT_NAMES[value["agent_type"]] == agent_name

    @classmethod
    def _validate_json_schema(cls, value, schema):
        if not isinstance(schema, Mapping):
            raise PlanValidationError("tool input schema is invalid")
        expected = schema.get("type")
        if expected and not cls._matches_type(value, expected):
            raise PlanValidationError("tool arguments do not match the registered input schema")
        if expected == "object":
            cls._validate_object(value, schema)
        if expected == "array":
            cls._validate_array(value, schema)
        if "enum" in schema and value not in schema["enum"]:
            raise PlanValidationError("tool argument is outside the allowed enum")

    @classmethod
    def _validate_object(cls, value, schema):
        required = schema.get("required") or []
        properties = schema.get("properties") or {}
        if any(key not in value for key in required):
            raise PlanValidationError("tool arguments are missing required fields")
        if schema.get("additionalProperties") is False and set(value) - set(properties):
            raise PlanValidationError("tool arguments contain unsupported fields")
        for key, item in value.items():
            if key in properties:
                cls._validate_json_schema(item, properties[key])

    @classmethod
    def _validate_array(cls, value, schema):
        item_schema = schema.get("items")
        if item_schema:
            for item in value:
                cls._validate_json_schema(item, item_schema)

    @staticmethod
    def _matches_type(value, expected):
        types = {
            "object": lambda item: isinstance(item, dict),
            "array": lambda item: isinstance(item, list),
            "string": lambda item: isinstance(item, str),
            "integer": lambda item: isinstance(item, int) and not isinstance(item, bool),
            "number": lambda item: isinstance(item, (int, float)) and not isinstance(item, bool),
            "boolean": lambda item: isinstance(item, bool),
            "null": lambda item: item is None,
        }
        return expected not in types or types[expected](value)
