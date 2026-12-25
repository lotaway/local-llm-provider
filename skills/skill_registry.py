import yaml
import logging
import copy
import math
import os
import re
import importlib.util
import inspect
import hashlib
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Type
from schemas.permission import normalize_safety_level
from constants import (
    LLP_SKILLS_DIRS,
    LLP_ENABLE_CLAUDE_GLOBAL,
    LLP_CLAUDE_SKILLS_DIR,
    LLP_ENABLE_OPENCLAW,
    LLP_OPENCLAW_ROOT,
)

logger = logging.getLogger(__name__)


@dataclass
class SkillTool:
    name: str
    description: str
    parameters: Dict[str, Any] = field(default_factory=dict)
    category: str = "general"
    read_only: bool = False
    safety_level: str = "LOW"
    effect: str = ""
    input_schema: Dict[str, Any] = field(default_factory=dict)
    output_schema: Dict[str, Any] = field(default_factory=dict)
    required_permissions: List[str] = field(default_factory=list)
    execution_mode: str = "normal"
    requires_wait: bool = False
    estimated_duration_seconds: Optional[float] = None

    def __post_init__(self):
        if not isinstance(self.name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", self.name):
            raise ValueError("skill tool name is invalid")
        if not isinstance(self.read_only, bool):
            raise ValueError("skill tool read_only must be a boolean")
        if not self.effect:
            self.effect = "read" if self.read_only else "non_idempotent_write"
        if self.effect not in {"read", "idempotent_write", "non_idempotent_write"}:
            raise ValueError("skill tool effect is invalid")
        if self.read_only and self.effect != "read":
            raise ValueError("read-only skill tools must use read effect")
        if self.effect == "read":
            self.read_only = True
        self.safety_level = normalize_safety_level(self.safety_level)
        if not isinstance(self.required_permissions, list) or any(
            not isinstance(permission, str) or not permission.strip()
            for permission in self.required_permissions
        ):
            raise ValueError("skill tool permissions must be non-empty strings")
        if not isinstance(self.parameters, dict) or not isinstance(self.input_schema, dict) or not isinstance(self.output_schema, dict):
            raise ValueError("skill tool schemas and parameters must be objects")
        if self.execution_mode not in {"normal", "long_running", "interactive"}:
            raise ValueError("skill tool execution_mode is invalid")
        if not isinstance(self.requires_wait, bool):
            raise ValueError("skill tool requires_wait must be a boolean")
        if self.estimated_duration_seconds is not None and (
            isinstance(self.estimated_duration_seconds, bool)
            or not isinstance(self.estimated_duration_seconds, (int, float))
            or not math.isfinite(self.estimated_duration_seconds)
            or self.estimated_duration_seconds <= 0
        ):
            raise ValueError("skill tool estimated duration must be positive and finite")

    def to_dict(self):
        return {
            "name": self.name,
            "description": self.description,
            "category": self.category,
            "read_only": self.read_only,
            "safety_level": self.safety_level,
            "effect": self.effect,
            "input_schema": copy.deepcopy(self.input_schema or {"type": "object", "properties": self.parameters}),
            "output_schema": copy.deepcopy(self.output_schema),
            "required_permissions": list(self.required_permissions),
            "execution_mode": self.execution_mode,
            "requires_wait": self.requires_wait,
            "estimated_duration_seconds": self.estimated_duration_seconds,
        }


@dataclass
class SkillManifest:
    name: str
    description: str
    version: str = "1.0.0"
    category: str = "general"
    tools: List[SkillTool] = field(default_factory=list)
    module_path: str = ""
    stable_id: str = ""
    source: str = ""
    required_permissions: List[str] = field(default_factory=list)
    input_schema: Dict[str, Any] = field(default_factory=dict)
    output_schema: Dict[str, Any] = field(default_factory=dict)
    schema_version: int = 1

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip() or len(self.name) > 128:
            raise ValueError("skill name is invalid")
        normalized_name = _skill_slug(self.name)
        self.stable_id = self.stable_id or f"skill.{normalized_name}"
        if not isinstance(self.stable_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,191}", self.stable_id):
            raise ValueError("skill stable_id is invalid")
        if not isinstance(self.version, str) or not self.version.strip():
            raise ValueError("skill version is required")
        if isinstance(self.schema_version, bool) or not isinstance(self.schema_version, int) or self.schema_version < 1:
            raise ValueError("skill schema_version must be a positive integer")
        if not isinstance(self.tools, list) or any(not isinstance(tool, SkillTool) for tool in self.tools):
            raise ValueError("skill tools must contain SkillTool values")
        tool_names = [tool.name for tool in self.tools]
        if len(tool_names) != len(set(tool_names)):
            raise ValueError("skill tool names must be unique")
        if not isinstance(self.required_permissions, list) or any(
            not isinstance(permission, str) or not permission.strip()
            for permission in self.required_permissions
        ):
            raise ValueError("skill permissions must be non-empty strings")
        if not isinstance(self.input_schema, dict) or not isinstance(self.output_schema, dict):
            raise ValueError("skill schemas must be objects")
        self.source = self.source or self.module_path or self.category

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.stable_id,
            "name": self.name,
            "description": self.description,
            "version": self.version,
            "category": self.category,
            "source": self.source,
            "required_permissions": list(self.required_permissions),
            "input_schema": copy.deepcopy(self.input_schema),
            "output_schema": copy.deepcopy(self.output_schema),
            "schema_version": self.schema_version,
            "tools": [tool.to_dict() for tool in self.tools],
        }


class SkillRegistry:
    def __init__(self):
        self._skills: Dict[str, SkillManifest] = {}
        self._skill_instances: Dict[str, Any] = {}
        self._skill_factories: Dict[str, Any] = {}
        self._load_errors: List[Dict[str, Any]] = []
        self._closed = False
        self._close_tasks = []

    def register(self, manifest: SkillManifest, instance: Any = None, instance_factory=None):
        if self._closed:
            raise RuntimeError("skill registry is closed")
        if not isinstance(manifest, SkillManifest):
            raise TypeError("manifest must be a SkillManifest")
        manifest = copy.deepcopy(manifest)
        if instance_factory is not None and not callable(instance_factory):
            raise TypeError("instance_factory must be callable")
        for existing in self._skills.values():
            if existing.name != manifest.name and existing.stable_id == manifest.stable_id:
                raise ValueError("skill stable_id is already registered")
        previous = self._skill_instances.pop(manifest.name, None)
        self._skill_factories.pop(manifest.name, None)
        if previous is not None and previous is not instance:
            self._close_instance(previous)
        self._skills[manifest.name] = manifest
        if instance is not None:
            self._skill_instances[manifest.name] = instance
        if instance_factory is not None:
            self._skill_factories[manifest.name] = instance_factory
        logger.info("Registered skill: %s v%s", manifest.name, manifest.version)

    def create_run_scope(self, authorized_capabilities=None):
        if self._closed:
            raise RuntimeError("skill registry is closed")
        if authorized_capabilities is not None and (
            not isinstance(authorized_capabilities, (list, tuple, set))
            or any(not isinstance(capability, str) or not capability.strip() for capability in authorized_capabilities)
        ):
            raise ValueError("authorized skill capabilities must be non-empty strings")
        scope = object.__new__(SkillRegistry)
        scope._skills, scope._skill_instances = {}, {}
        scope._skill_factories, scope._load_errors = {}, list(self._load_errors)
        scope._closed = False
        scope._close_tasks = []
        allowed = None if authorized_capabilities is None else set(authorized_capabilities)
        for manifest in self._skills.values():
            if manifest.schema_version != 1:
                scope._load_errors.append({"skill": manifest.name, "error_type": "schema_version_unsupported"})
                continue
            authorized_tools = self._authorized_tools(manifest, allowed)
            if not authorized_tools:
                continue
            scoped_manifest = copy.deepcopy(manifest)
            scoped_manifest.tools = authorized_tools
            self._register_run_skill(scope, scoped_manifest)
        return scope

    @staticmethod
    def _authorized_tools(manifest, allowed):
        if allowed is None or "*" in allowed:
            return list(manifest.tools)
        authorized = []
        for tool in manifest.tools:
            required = set(manifest.required_permissions) | set(tool.required_permissions)
            if required:
                if required.issubset(allowed):
                    authorized.append(tool)
            elif manifest.stable_id in allowed or f"{manifest.stable_id}.{tool.name}" in allowed:
                authorized.append(tool)
        return authorized

    @staticmethod
    def _authorized(manifest, allowed):
        return bool(SkillRegistry._authorized_tools(manifest, allowed))

    def _register_run_skill(self, scope, manifest):
        factory = self._skill_factories.get(manifest.name)
        if factory:
            try:
                instance = factory()
                if hasattr(instance, "__await__"):
                    close = getattr(instance, "close", None)
                    if callable(close):
                        close()
                    scope._load_errors.append({"skill": manifest.name, "error_type": "async_factory_unsupported"})
                    return
                if instance is None:
                    scope._load_errors.append({"skill": manifest.name, "error_type": "skill_instance_unavailable"})
                    return
                scope.register(manifest, instance=instance, instance_factory=factory)
            except Exception as error:
                scope._load_errors.append({"skill": manifest.name, "error_type": type(error).__name__})
            return
        if manifest.name in self._skill_instances:
            scope._load_errors.append({"skill": manifest.name, "error_type": "run_factory_missing"})
            return
        if manifest.tools:
            scope._load_errors.append({"skill": manifest.name, "error_type": "skill_instance_unavailable"})
            return
        scope.register(manifest)

    def get_manifest(self, skill_name: str) -> Optional[SkillManifest]:
        manifest = self._skills.get(skill_name)
        return copy.deepcopy(manifest) if manifest is not None else None

    def get_skill_instance(self, skill_name: str) -> Optional[Any]:
        return self._skill_instances.get(skill_name)

    def list_skills(self) -> List[SkillManifest]:
        return copy.deepcopy(list(self._skills.values()))

    def list_skill_summaries(self) -> List[Dict[str, str]]:
        return [
            {"name": s.name, "description": s.description}
            for s in self._skills.values()
        ]

    def list_all_tools(self) -> List[SkillTool]:
        tools = []
        for skill in self._skills.values():
            tools.extend(copy.deepcopy(skill.tools))
        return tools

    def find_skill_for_tool(self, tool_name: str) -> Optional[str]:
        for skill in self._skills.values():
            if any(t.name == tool_name for t in skill.tools):
                return skill.name
        return None

    def clear(self):
        self.close()
        self._skills = {}
        self._skill_instances = {}
        self._skill_factories = {}
        self._load_errors = []
        self._closed = False
        logger.info("Skill registry cleared")

    def load_errors(self):
        return tuple(self._load_errors)

    def close(self):
        import inspect
        if self._closed:
            return
        self._closed = True
        for instance in self._skill_instances.values():
            try:
                close = getattr(instance, "aclose", None) or getattr(instance, "close", None)
                if not callable(close):
                    continue
                result = close()
                if inspect.isawaitable(result):
                    self._schedule_close(result)
            except Exception as error:
                logger.error("Failed to close skill instance", extra={"error_type": type(error).__name__})

    def _close_instance(self, instance):
        import inspect
        try:
            close = getattr(instance, "aclose", None) or getattr(instance, "close", None)
            if callable(close):
                result = close()
                if inspect.isawaitable(result):
                    self._schedule_close(result)
        except Exception as error:
            logger.error("Failed to close replaced skill instance", extra={"error_type": type(error).__name__})

    def _schedule_close(self, awaitable):
        import asyncio
        try:
            self._close_tasks.append(asyncio.get_running_loop().create_task(awaitable))
        except RuntimeError:
            asyncio.run(awaitable)

    async def aclose(self):
        import asyncio
        if not self._closed:
            self._closed = True
            for instance in self._skill_instances.values():
                try:
                    close = getattr(instance, "aclose", None) or getattr(instance, "close", None)
                    if callable(close):
                        result = close()
                        if hasattr(result, "__await__"):
                            self._close_tasks.append(asyncio.create_task(result))
                except Exception as error:
                    logger.error("Failed to close skill instance", extra={"error_type": type(error).__name__})
        if self._close_tasks:
            await asyncio.gather(*self._close_tasks, return_exceptions=True)
            self._close_tasks.clear()


def _skill_slug(value):
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "-", value.strip()).strip("._-")
    return slug or hashlib.sha256(value.encode("utf-8")).hexdigest()[:12]


def parse_claude_skill(skill_path: str) -> Optional[SkillManifest]:
    skill_md_path = os.path.join(skill_path, "SKILL.md")
    if not os.path.exists(skill_md_path):
        return None

    try:
        with open(skill_md_path, "r", encoding="utf-8") as f:
            content = f.read()

        frontmatter_match = re.match(r"^---\s*\n(.*?)\n---\s*\n", content, re.DOTALL)
        if not frontmatter_match:
            logger.warning("No frontmatter found in skill file", extra={"file": os.path.basename(skill_md_path)})
            return None

        frontmatter_yaml = frontmatter_match.group(1)
        metadata = yaml.safe_load(frontmatter_yaml)

        name = metadata.get("name")
        description = metadata.get("description")
        version = metadata.get("version", "1.0.0")

        if not name or not description:
            logger.warning("Skill manifest is missing name or description", extra={"file": os.path.basename(skill_md_path)})
            return None

        tool_name = _skill_slug(name)
        tools = [
            SkillTool(
                name=tool_name,
                description=description,
                category="claude-skill",
            )
        ]

        return SkillManifest(
            name=name,
            description=description,
            version=version,
            category="claude-skill",
            tools=tools,
            module_path=skill_path,
            source=skill_path,
            required_permissions=list(metadata.get("permissions") or []),
            input_schema=dict(metadata.get("input_schema") or {}),
            output_schema=dict(metadata.get("output_schema") or {}),
        )
    except Exception as e:
        logger.error("Failed to parse Claude skill", extra={"file": os.path.basename(skill_path), "error_type": type(e).__name__})
        return None


def create_skill_manifest(
    name: str,
    description: str,
    version: str = "1.0.0",
    category: str = "general",
    tools: Optional[List[SkillTool]] = None,
    required_permissions: Optional[List[str]] = None,
    input_schema: Optional[Dict[str, Any]] = None,
    output_schema: Optional[Dict[str, Any]] = None,
    source: str = "project",
) -> SkillManifest:
    return SkillManifest(
        name=name,
        description=description,
        version=version,
        category=category,
        tools=tools or [],
        source=source,
        required_permissions=required_permissions or [],
        input_schema=input_schema or {},
        output_schema=output_schema or {},
    )


def register_skill(manifest: SkillManifest, instance: Any = None, registry_instance=None, instance_factory=None):
    target = registry_instance or registry
    target.register(manifest, instance, instance_factory)


def _invoke_registration_hook(hook, target, default_registry):
    parameters = inspect.signature(hook).parameters
    if "registry_instance" in parameters:
        return hook(registry_instance=target)
    if len(parameters) == 1:
        return hook(target)
    if target is default_registry:
        return hook()
    raise TypeError("custom register_skill hook must accept a registry instance")


def load_skills_from_directory(directory: str, registry_instance=None) -> List[SkillManifest]:
    target = registry_instance or registry
    manifests = []
    if not os.path.exists(directory):
        logger.warning("Skills directory not found", extra={"directory": os.path.basename(directory)})
        return manifests

    for filename in os.listdir(directory):
        if filename.startswith("_") or filename.startswith("."):
            continue

        module_path = os.path.join(directory, filename)
        if filename.endswith(".py"):
            module_name = filename[:-3]
        elif os.path.isdir(module_path):
            module_name = filename
        else:
            continue

        if module_name == "skill_registry":
            continue

        try:
            if filename.endswith(".py"):
                spec = importlib.util.spec_from_file_location(
                    module_name, os.path.join(directory, f"{module_name}.py")
                )
                if spec and spec.loader:
                    module = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(module)

                    if hasattr(module, "SKILL_MANIFEST"):
                        manifest = module.SKILL_MANIFEST
                        factory = getattr(module, "get_skill_instance", None)
                        register_skill(manifest, registry_instance=target, instance_factory=factory)
                        manifests.append(manifest)
                        logger.info(f"Loaded skill: {manifest.name}")

                    elif hasattr(module, "register_skill"):
                        _invoke_registration_hook(module.register_skill, target, registry)
                        logger.info(f"Registered skill from: {module_name}")

            elif os.path.isdir(module_path):
                manifest = parse_claude_skill(module_path)
                if manifest:
                    register_skill(manifest, registry_instance=target)
                    manifests.append(manifest)
                    logger.info(f"Loaded Claude skill: {manifest.name}")
                else:
                    try:
                        spec = importlib.util.spec_from_file_location(
                            module_name, os.path.join(module_path, "__init__.py")
                        )
                        if spec and spec.loader:
                            module = importlib.util.module_from_spec(spec)
                            spec.loader.exec_module(module)

                            if hasattr(module, "SKILL_MANIFEST"):
                                manifest = module.SKILL_MANIFEST
                                factory = getattr(module, "get_skill_instance", None)
                                register_skill(manifest, registry_instance=target, instance_factory=factory)
                                manifests.append(manifest)
                                logger.info(f"Loaded directory skill: {manifest.name}")
                            elif hasattr(module, "register_skill"):
                                _invoke_registration_hook(module.register_skill, target, registry)
                                logger.info(f"Registered skill from directory: {module_name}")
                    except Exception as e:
                        logger.debug(
                            f"Failed to load directory {module_name} as module: {e}"
                        )

        except Exception as e:
            target._load_errors.append({"source": filename, "error_type": type(e).__name__})
            logger.warning("Failed to load skill", extra={"file": os.path.basename(filename), "error_type": type(e).__name__})
            continue

    return manifests


registry = SkillRegistry()


def get_registry() -> SkillRegistry:
    return registry


def init_skills(force: bool = False, registry_instance=None):
    target = registry_instance or registry
    if force:
        target.clear()
    skills_dir = os.path.dirname(__file__)
    all_manifests: List[SkillManifest] = []
    loaded_names: set = set()
    project_manifests = load_skills_from_directory(skills_dir, target)
    for m in project_manifests:
        if m.name in loaded_names:
            logger.warning(f"Duplicate skill skipped: {m.name}")
            continue
        loaded_names.add(m.name)
        all_manifests.append(m)
    env_dirs = os.getenv("LLP_SKILLS_DIRS", LLP_SKILLS_DIRS)
    if env_dirs:
        for d in [p for p in env_dirs.split(":") if p]:
            env_manifests = load_skills_from_directory(d, target)
            for m in env_manifests:
                if m.name in loaded_names:
                    logger.warning(f"Duplicate skill skipped: {m.name}")
                    continue
                loaded_names.add(m.name)
                all_manifests.append(m)
    enable_claude = os.getenv("LLP_ENABLE_CLAUDE_GLOBAL", LLP_ENABLE_CLAUDE_GLOBAL)
    claude_root = os.getenv("LLP_CLAUDE_SKILLS_DIR", LLP_CLAUDE_SKILLS_DIR)
    if enable_claude == "1":
        if claude_root and os.path.exists(claude_root):
            claude_dir = claude_root
        else:
            claude_dir = os.path.join(skills_dir, "claude-skills", "skills")
        if os.path.exists(claude_dir):
            claude_manifests = load_skills_from_directory(claude_dir, target)
            for m in claude_manifests:
                if m.name in loaded_names:
                    logger.warning(f"Duplicate skill skipped: {m.name}")
                    continue
                loaded_names.add(m.name)
                all_manifests.append(m)

    enable_openclaw = os.getenv("LLP_ENABLE_OPENCLAW", LLP_ENABLE_OPENCLAW)
    openclaw_root = os.getenv("LLP_OPENCLAW_ROOT", LLP_OPENCLAW_ROOT)
    if enable_openclaw == "1" and openclaw_root:
        # Load both skills and extensions from OpenClaw
        for subdir in ["skills", "extensions"]:
            oc_dir = os.path.join(openclaw_root, subdir)
            if os.path.exists(oc_dir):
                oc_manifests = load_skills_from_directory(oc_dir, target)
                for m in oc_manifests:
                    if m.name in loaded_names:
                        logger.warning(f"Duplicate OpenClaw skill skipped: {m.name}")
                        continue
                    loaded_names.add(m.name)
                    all_manifests.append(m)

    return all_manifests
