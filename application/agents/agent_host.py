from typing import Any, Dict, Protocol, runtime_checkable, runtime_checkable


@runtime_checkable
class AgentHost(Protocol):
    async def start_run(self, request: Any, client_id: str, client_identity: Dict[str, Any] | None = None, before_start=None) -> Dict[str, Any]:
        ...

    async def decide(self, run_id: str, client_id: str, request: Any) -> Dict[str, Any]:
        ...

    async def submit_client_result(self, run_id: str, client_id: str, request: Any) -> Dict[str, Any]:
        ...

    async def cancel_run(self, run_id: str, client_id: str) -> Dict[str, Any]:
        ...

    def get_run(self, run_id: str, client_id: str) -> Dict[str, Any]:
        ...

    def get_context_metadata(self, run_id: str, client_id: str) -> Dict[str, Any]:
        ...
