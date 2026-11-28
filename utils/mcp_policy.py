import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from schemas.permission import SAFETY_LEVEL_NAMES, PermissionNames

WRITE_PATTERN = re.compile(
    r"(create|update|delete|remove|push|write|edit|set|merge|close|reopen|comment|assign|label)",
    re.IGNORECASE,
)


@dataclass
class ToolPolicy:
    safety: Optional[str] = None
    read_only: bool = False
    requires_human: Optional[bool] = None
    allow: bool = True


def parse_tool_policies(items: Any) -> Dict[str, ToolPolicy]:
    policies: Dict[str, ToolPolicy] = {}
    for item in items or []:
        if isinstance(item, str):
            policies[item] = ToolPolicy()
            continue
        if not isinstance(item, dict):
            continue
        name = item.get("name") or item.get("tool")
        if name:
            policies[str(name)] = _policy_from_dict(item)
    return policies


def _policy_from_dict(item: Dict[str, Any]) -> ToolPolicy:
    safety = str(item.get("safety") or "").upper() or None
    if safety and safety not in SAFETY_LEVEL_NAMES:
        safety = None
    requires_human = item.get("requires_human")
    return ToolPolicy(
        safety=safety,
        read_only=bool(item.get("read_only", False)),
        requires_human=None if requires_human is None else bool(requires_human),
        allow=bool(item.get("allow", True)),
    )


def is_write_tool(spec: Any) -> bool:
    annotations = getattr(spec, "annotations", {}) or {}
    if annotations.get("readOnlyHint") is True or annotations.get("read_only_hint") is True:
        return False
    description = str(getattr(spec, "description", "") or "").lower()
    return bool(WRITE_PATTERN.search(spec.name)) or "write" in description


def filter_specs(
    specs: Dict[str, Any],
    policies: Dict[str, ToolPolicy],
    read_only: bool = False,
    allowlist: Optional[set] = None,
) -> Dict[str, Any]:
    selected = {}
    for name, spec in specs.items():
        policy = policies.get(name, ToolPolicy())
        if not policy.allow or (allowlist is not None and name not in allowlist):
            continue
        if (read_only or policy.read_only) and is_write_tool(spec):
            continue
        selected[name] = spec
    return selected


def permission_for(
    spec: Any, policies: Dict[str, ToolPolicy], default_safety: str = "MEDIUM"
) -> tuple:
    policy = policies.get(spec.name, ToolPolicy())
    write = is_write_tool(spec)
    safety = policy.safety or default_safety
    if write and safety not in ("HIGH", "CRITICAL"):
        safety = "HIGH"
    human = policy.requires_human if policy.requires_human is not None else write
    return PermissionNames.from_tool_name(spec.name), safety, human
