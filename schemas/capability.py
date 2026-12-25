from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Any, Dict, List, Optional

from schemas.permission import SafetyLevel


class CapabilityKind(Enum):
    SKILL = "SKILL"
    MCP = "MCP"
    REST = "REST"


class ExecutionLocation(Enum):
    SERVER = "server"
    CLIENT = "client"


@dataclass
class Capability:
    id: str
    kind: CapabilityKind
    name: str
    description: str
    input_schema: Dict[str, Any] = field(default_factory=dict)
    output_schema: Dict[str, Any] = field(default_factory=dict)
    safety_level: str = SafetyLevel.LOW.name
    permission: Optional[str] = None
    cost_hint: Optional[str] = None
    latency_hint: Optional[str] = None
    when_to_use: Optional[str] = None
    requires_approval: bool = False
    execution_location: str = ExecutionLocation.SERVER.value
    capability_aliases: List[str] = field(default_factory=list)
    execution_mode: str = "normal"
    requires_wait: bool = False
    estimated_duration_seconds: Optional[float] = None

    def __post_init__(self) -> None:
        if self.execution_mode not in {"normal", "long_running", "interactive"}:
            raise ValueError("capability execution_mode is invalid")
        if not isinstance(self.requires_wait, bool):
            raise ValueError("capability requires_wait must be a boolean")
        if self.estimated_duration_seconds is not None and (
            isinstance(self.estimated_duration_seconds, bool)
            or not isinstance(self.estimated_duration_seconds, (int, float))
            or not math.isfinite(self.estimated_duration_seconds)
            or self.estimated_duration_seconds <= 0
        ):
            raise ValueError("capability estimated duration must be positive and finite")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind.value,
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_schema,
            "output_schema": self.output_schema,
            "safety_level": self.safety_level,
            "permission": self.permission,
            "capability_aliases": list(self.capability_aliases),
            "execution_mode": self.execution_mode,
            "requires_wait": self.requires_wait,
            "estimated_duration_seconds": self.estimated_duration_seconds,
            "cost_hint": self.cost_hint,
            "latency_hint": self.latency_hint,
            "when_to_use": self.when_to_use,
            "requires_approval": self.requires_approval,
            "execution_location": self.execution_location,
        }
