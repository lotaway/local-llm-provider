import asyncio
from collections.abc import Mapping
import inspect
import json
import math
import re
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
        if not isinstance(skill_name, str) or not skill_name.strip() or not isinstance(tool_name, str) or not tool_name.strip():
            raise SkillExecutionError("skill_tool_identity_invalid")
        if not isinstance(context, Mapping):
            raise SkillExecutionError("skill_execution_context_invalid")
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
        if not isinstance(allowed, list) or any(
            not isinstance(capability, str) or not capability.strip()
            for capability in allowed
        ):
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
        if not isinstance(schema, Mapping):
            raise SkillExecutionError("skill_schema_validation_failed")
        supported = {
            "type", "properties", "required", "additionalProperties", "items", "enum", "const",
            "anyOf", "oneOf", "allOf", "not",
            "minLength", "maxLength", "pattern", "minimum", "maximum", "exclusiveMinimum",
            "exclusiveMaximum", "multipleOf", "minItems", "maxItems", "uniqueItems",
            "minProperties", "maxProperties", "title", "description", "default", "examples",
            "deprecated", "readOnly", "writeOnly", "format", "$schema", "$id", "$comment",
        }
        if set(schema) - supported:
            raise SkillExecutionError("skill_schema_unsupported_keyword")
        for keyword in ("anyOf", "oneOf", "allOf"):
            branches = schema.get(keyword)
            if branches is None:
                continue
            if not isinstance(branches, list) or not branches:
                raise SkillExecutionError("skill_schema_validation_failed")
            matches = []
            for branch in branches:
                try:
                    cls._validate_schema(value, branch)
                    matches.append(True)
                except SkillExecutionError:
                    matches.append(False)
            if keyword == "anyOf" and not any(matches):
                raise SkillExecutionError("skill_schema_validation_failed")
            if keyword == "oneOf" and sum(matches) != 1:
                raise SkillExecutionError("skill_schema_validation_failed")
            if keyword == "allOf" and not all(matches):
                raise SkillExecutionError("skill_schema_validation_failed")
        if "not" in schema:
            try:
                cls._validate_schema(value, schema["not"])
            except SkillExecutionError:
                pass
            else:
                raise SkillExecutionError("skill_schema_validation_failed")
        expected = schema.get("type")
        if isinstance(expected, list):
            expected = next((item for item in expected if cls._matches_type(value, item)), None)
        if expected is not None and not cls._matches_type(value, expected):
            raise SkillExecutionError("skill_schema_validation_failed")
        if "enum" in schema:
            if not isinstance(schema["enum"], list) or not any(
                type(value) is type(candidate) and value == candidate for candidate in schema["enum"]
            ):
                raise SkillExecutionError("skill_schema_validation_failed")
        if "const" in schema and (type(value) is not type(schema["const"]) or value != schema["const"]):
            raise SkillExecutionError("skill_schema_validation_failed")
        if expected == "object":
            cls._validate_object(value, schema)
        elif expected == "array":
            cls._validate_array(value, schema)
        elif expected == "string":
            cls._validate_string(value, schema)
        elif expected in {"integer", "number"}:
            cls._validate_number(value, schema)

    @classmethod
    def _validate_object(cls, value, schema):
        properties = schema.get("properties") or {}
        required = schema.get("required") or []
        if not isinstance(properties, Mapping) or not isinstance(required, list) or any(
            not isinstance(key, str) for key in required
        ):
            raise SkillExecutionError("skill_schema_validation_failed")
        if any(key not in value for key in required):
            raise SkillExecutionError("skill_schema_validation_failed")
        if len(value) < SkillExecutionService._integer_bound(schema, "minProperties"):
            raise SkillExecutionError("skill_schema_validation_failed")
        if "maxProperties" in schema and len(value) > SkillExecutionService._integer_bound(schema, "maxProperties"):
            raise SkillExecutionError("skill_schema_validation_failed")
        additional = schema.get("additionalProperties", True)
        extras = set(value) - set(properties)
        if additional is False and extras:
            raise SkillExecutionError("skill_schema_validation_failed")
        if isinstance(additional, Mapping):
            for key in extras:
                cls._validate_schema(value[key], additional)
        elif not isinstance(additional, bool):
            raise SkillExecutionError("skill_schema_validation_failed")
        for key, item in value.items():
            if key in properties:
                cls._validate_schema(item, properties[key])

    @classmethod
    def _validate_array(cls, value, schema):
        if len(value) < SkillExecutionService._integer_bound(schema, "minItems"):
            raise SkillExecutionError("skill_schema_validation_failed")
        if "maxItems" in schema and len(value) > SkillExecutionService._integer_bound(schema, "maxItems"):
            raise SkillExecutionError("skill_schema_validation_failed")
        unique_items = schema.get("uniqueItems", False)
        if not isinstance(unique_items, bool):
            raise SkillExecutionError("skill_schema_validation_failed")
        if unique_items:
            try:
                fingerprints = [
                    json.dumps(item, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
                    for item in value
                ]
            except (TypeError, ValueError) as error:
                raise SkillExecutionError("skill_schema_validation_failed") from error
            if len(fingerprints) != len(set(fingerprints)):
                raise SkillExecutionError("skill_schema_validation_failed")
        items = schema.get("items")
        if isinstance(items, Mapping):
            for item in value:
                cls._validate_schema(item, items)
        elif items is False and value:
            raise SkillExecutionError("skill_schema_validation_failed")
        elif items is not None and items is not True:
            raise SkillExecutionError("skill_schema_validation_failed")

    @staticmethod
    def _validate_string(value, schema):
        if len(value) < SkillExecutionService._integer_bound(schema, "minLength"):
            raise SkillExecutionError("skill_schema_validation_failed")
        if "maxLength" in schema and len(value) > SkillExecutionService._integer_bound(schema, "maxLength"):
            raise SkillExecutionError("skill_schema_validation_failed")
        pattern = schema.get("pattern")
        if pattern is not None:
            if not isinstance(pattern, str):
                raise SkillExecutionError("skill_schema_validation_failed")
            try:
                if re.search(pattern, value) is None:
                    raise SkillExecutionError("skill_schema_validation_failed")
            except (re.error, TypeError) as error:
                raise SkillExecutionError("skill_schema_validation_failed") from error

    @staticmethod
    def _validate_number(value, schema):
        try:
            finite = math.isfinite(value)
        except OverflowError:
            finite = False
        if not finite:
            raise SkillExecutionError("skill_schema_validation_failed")
        for key, operator in (
            ("minimum", lambda left, right: left < right),
            ("maximum", lambda left, right: left > right),
            ("exclusiveMinimum", lambda left, right: left <= right),
            ("exclusiveMaximum", lambda left, right: left >= right),
        ):
            if key in schema and operator(value, SkillExecutionService._number_bound(schema, key)):
                raise SkillExecutionError("skill_schema_validation_failed")
        if "multipleOf" in schema:
            divisor = SkillExecutionService._number_bound(schema, "multipleOf")
            if divisor <= 0:
                raise SkillExecutionError("skill_schema_validation_failed")
            quotient = value / divisor
            if not math.isclose(quotient, round(quotient), rel_tol=1e-9, abs_tol=1e-9):
                raise SkillExecutionError("skill_schema_validation_failed")

    @staticmethod
    def _integer_bound(schema, key):
        value = schema.get(key, 0)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise SkillExecutionError("skill_schema_validation_failed")
        return value

    @staticmethod
    def _number_bound(schema, key):
        value = schema[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise SkillExecutionError("skill_schema_validation_failed")
        return value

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
        if isinstance(expected, list):
            return any(item in checks and checks[item](value) for item in expected)
        return expected in checks and checks[expected](value)
