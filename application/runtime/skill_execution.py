import asyncio
from collections.abc import Mapping
import inspect
import math
from typing import Any


class SkillExecutionError(RuntimeError):
    pass


class SkillExecutionService:
    def __init__(self, registry, require_run_identity=False, timeout_seconds=60):
        if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, (int, float)) or not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("skill execution timeout must be a positive finite number")
        self._registry = registry
        self._require_run_identity = require_run_identity
        self._timeout_seconds = float(timeout_seconds)

    async def execute(self, skill_name, tool_name, arguments, context):
        manifest, tool = self._resolve_tool(skill_name, tool_name)
        self._authorize(manifest, tool, context)
        if not tool.read_only and context.get("_approved_tool_execution") is not True:
            raise SkillExecutionError("skill_write_requires_operation_approval")
        self._validate_schema(arguments, tool.input_schema or {"type": "object", "properties": tool.parameters})
        instance = self._registry.get_skill_instance(skill_name)
        if instance is None:
            raise SkillExecutionError("skill_instance_unavailable")
        try:
            async with asyncio.timeout(self._timeout_seconds):
                result = await self._invoke(instance, tool_name, arguments, context)
        except TimeoutError as error:
            raise SkillExecutionError("skill_execution_timeout") from error
        if tool.output_schema:
            self._validate_schema(result, tool.output_schema)
        return result

    def _resolve_tool(self, skill_name, tool_name):
        manifest = self._registry.get_manifest(skill_name)
        if manifest is None:
            raise SkillExecutionError("skill_not_registered")
        tool = next((item for item in manifest.tools if item.name == tool_name), None)
        if tool is None:
            raise SkillExecutionError("skill_tool_not_registered")
        return manifest, tool

    def _authorize(self, manifest, tool, context):
        if self._require_run_identity:
            required = ("run_id", "session_id", "owner_id", "client_id")
            if any(not isinstance(context.get(key), str) or not context[key].strip() for key in required):
                raise SkillExecutionError("skill_run_identity_missing")
            if context["owner_id"] != context["client_id"] and context.get("client_role") != "admin":
                raise SkillExecutionError("skill_run_owner_mismatch")
        allowed = context.get("authorized_capabilities")
        if not isinstance(allowed, list):
            raise SkillExecutionError("skill_authorization_context_missing")
        if "*" in allowed:
            return
        required = set(manifest.required_permissions) | set(tool.required_permissions)
        capability_ids = {manifest.stable_id, f"{manifest.stable_id}.{tool.name}"}
        if required and not required.issubset(set(allowed)):
            raise SkillExecutionError("skill_capability_not_authorized")
        if not required and not capability_ids.intersection(allowed):
            raise SkillExecutionError("skill_capability_not_authorized")

    @staticmethod
    async def _invoke(instance, tool_name, arguments, context):
        method = getattr(instance, "execute_tool", None)
        if not callable(method):
            method = getattr(instance, tool_name, None)
            if not callable(method):
                raise SkillExecutionError("skill_executor_missing")
            if inspect.iscoroutinefunction(method):
                result = await method(**arguments)
            else:
                result = await asyncio.to_thread(method, **arguments)
        elif inspect.iscoroutinefunction(method):
            result = await method(tool_name, arguments)
        else:
            result = await asyncio.to_thread(method, tool_name, arguments)
        if inspect.isawaitable(result):
            result = await result
        return result

    @classmethod
    def _validate_schema(cls, value, schema):
        if not isinstance(schema, Mapping) or not cls._matches_type(value, schema.get("type")):
            raise SkillExecutionError("skill_schema_validation_failed")
        if schema.get("type") == "object":
            cls._validate_object(value, schema)
        if schema.get("type") == "array" and schema.get("items"):
            for item in value:
                cls._validate_schema(item, schema["items"])
        if "enum" in schema and value not in schema["enum"]:
            raise SkillExecutionError("skill_schema_validation_failed")

    @classmethod
    def _validate_object(cls, value, schema):
        properties = schema.get("properties") or {}
        if any(key not in value for key in schema.get("required") or []):
            raise SkillExecutionError("skill_schema_validation_failed")
        if schema.get("additionalProperties") is False and set(value) - set(properties):
            raise SkillExecutionError("skill_schema_validation_failed")
        for key, item in value.items():
            if key in properties:
                cls._validate_schema(item, properties[key])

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
