import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from schemas.permission import SAFETY_LEVEL_NAMES, PermissionNames

# Name/description hints are only a fallback. Explicit tool policy is preferred.
DANGEROUS_PATTERN = re.compile(
    r"(create|update|delete|remove|push|write|edit|set|merge|close|reopen|comment|assign|label|run|exec|execute|shell|command|cmd|bash|deploy|upload|send|publish|install|eval|script|sql|mutate|transfer|payment|charge)",
    re.IGNORECASE,
)
WRITE_PATTERN = DANGEROUS_PATTERN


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


def _annotations(spec: Any) -> Dict[str, Any]:
    return getattr(spec, "annotations", {}) or {}


def _is_read_only_hint(spec: Any) -> bool:
    a = _annotations(spec)
    return a.get("readOnlyHint") is True or a.get("read_only_hint") is True


def is_dangerous_tool(spec: Any) -> bool:
    annotations = _annotations(spec)
    if annotations.get("destructiveHint") is True or annotations.get("destructive_hint") is True:
        return True
    if annotations.get("openWorldHint") is True or annotations.get("open_world_hint") is True:
        # external side effects/network actions are treated conservatively
        return True
    if _is_read_only_hint(spec):
        # still allow explicit dangerous names/descriptions? keep conservative only when clearly dangerous
        pass
    description = str(getattr(spec, "description", "") or "").lower()
    name = str(getattr(spec, "name", "") or "")
    text = f"{name} {description}"
    return bool(DANGEROUS_PATTERN.search(text)) or "write" in description


def is_write_tool(spec: Any) -> bool:
    # Backward-compat name; used by filters. Read-only hints suppress write filtering only when not dangerous.
    if _is_read_only_hint(spec) and not is_dangerous_tool(spec):
        return False
    return is_dangerous_tool(spec)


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
    dangerous = is_dangerous_tool(spec)
    read_only = _is_read_only_hint(spec) and not dangerous
    safety = policy.safety or ("LOW" if read_only else ("HIGH" if dangerous else default_safety))
    if dangerous and safety not in ("HIGH", "CRITICAL"):
        safety = "HIGH"
    if policy.requires_human is not None:
        human = policy.requires_human
    else:
        # Conservative default: unknown/non-read-only tools require human approval unless explicitly configured.
        human = True if not read_only else False
        if dangerous:
            human = True
    return PermissionNames.from_tool_name(spec.name), safety, human
