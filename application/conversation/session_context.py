from typing import Any, Protocol


class SessionContextService(Protocol):
    def assemble(
        self, session_id: str, run_id: str, current_input: Any,
        runtime_policy: dict[str, Any],
    ) -> dict[str, Any]:
        ...
