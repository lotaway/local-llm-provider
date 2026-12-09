import logging
import asyncio
import time
import uuid
from typing import Dict, Any, List, Optional

from infrastructure.external_auth.audit import emit
from .agent_base import BaseAgent, AgentResult, AgentStatus
from .context_storage import ContextStorage
from .runtime_state import RuntimeState, RuntimeStatus

PRESERVED_CONTEXT_KEYS = (
    "mcp_registry",
    "available_mcp_tools",
    "available_skills",
    "capabilities",
    "planning_hints",
)


class AgentRuntime:
    def __init__(
        self,
        llm_model,
        max_iterations: int,
        context_storage: ContextStorage = None,
        session_id: str = None,
        feedback_judge=None,
        evolution_dispatcher=None,
    ):
        self.llm = llm_model
        self.agents: Dict[str, BaseAgent] = {}
        self.state = RuntimeState(max_iterations=max_iterations)
        self.logger = logging.getLogger("agent.runtime")
        self.context_storage = context_storage
        self.session_id = session_id
        self.feedback_judge = feedback_judge
        self.evolution_dispatcher = evolution_dispatcher
        self.trace_collector = None
        self.human_callback = None

        if self.session_id and self.context_storage:
            self._load_saved_state()

    def set_trace_collector(self, collector):
        self.trace_collector = collector

    def set_human_callback(self, callback):
        self.human_callback = callback

    def register_agent(self, name: str, agent: BaseAgent):
        self.agents[name] = agent

    def get_state(self) -> RuntimeState:
        return self.state

    def reset(self):
        self.state = RuntimeState(max_iterations=self.state.max_iterations)

    async def execute(
        self,
        initial_input: Any,
        start_agent: str = "qa",
        stream_callback=None,
        initial_context: Dict[str, Any] = None,
    ) -> RuntimeState:
        preserved = self._preserved_context()
        self.state = RuntimeState(max_iterations=self.state.max_iterations)
        self.state.context.update(preserved, initial_input=initial_input)
        self.state.context.update(initial_context or {})
        self.state.current_agent = start_agent

        if self.trace_collector:
            self.trace_collector.start_workflow(self.session_id or "default", str(initial_input))

        result = await self._run_loop(initial_input, stream_callback)
        self._save_current_state()
        return result

    async def _run_loop(self, current_input: Any, stream_callback=None) -> RuntimeState:
        while self.state.status == RuntimeStatus.RUNNING:
            if self.state.iteration_count >= self.state.max_iterations:
                self._handle_iteration_limit()
                break

            self.state.iteration_count += 1
            agent = self.agents.get(self.state.current_agent)
            
            if not agent:
                self._handle_missing_agent(self.state.current_agent)
                break

            result = await self._step_agent(agent, current_input, stream_callback)
            current_input = await self._process_result(result)
            
        return self.state

    async def _step_agent(self, agent, current_input, stream_callback) -> AgentResult:
        private = self.state.private_contexts.get(agent.name, {})
        result = await agent.execute(
            current_input, self.state.context, private, stream_callback
        )

        if result.private_data:
            self.state.private_contexts.setdefault(agent.name, {}).update(result.private_data)

        if result.status == AgentStatus.NEEDS_HUMAN:
            self.state.context["pending_human_tool"] = self._pending_payload(agent.name, result)
        if result.status == AgentStatus.NEEDS_CLIENT_EXECUTION:
            self.state.context["pending_client_execution"] = self._client_pending_payload(agent.name, result)
        self.state.add_to_history(agent.name, result)
        self._notify_trace_collector(agent.name, current_input, result)
        return result

    def _preserved_context(self) -> Dict[str, Any]:
        return {
            key: value
            for key, value in self.state.context.items()
            if key in PRESERVED_CONTEXT_KEYS
        }

    def _pending_payload(self, name, result) -> Dict[str, Any]:
        data = result.data if isinstance(result.data, dict) else {}
        payload = {
            "pending_id": str(uuid.uuid4()),
            "agent": name,
            "tool": data.get("tool", ""),
            "task": data.get("task", ""),
            "arguments": data.get("arguments", {}),
            "original_query": self.state.context.get("original_query", ""),
            "kind": data.get("kind") or data.get("action") or "tool_approval",
            "status": "pending",
            "expires_at": None,
            "resume_strategy": "resume_after_decision",
        }
        for key in ("action", "provider", "resource_metadata", "safety", "scopes", "authorize_url", "state", "redirect_uri"):
            if key in data and data.get(key) not in (None, ""):
                payload[key] = data[key]
        return payload

    def _client_pending_payload(self, name, result) -> Dict[str, Any]:
        data = result.data if isinstance(result.data, dict) else {}
        pending_id = str(uuid.uuid4())
        payload = {
            "pending_id": pending_id, "execution_id": pending_id, "agent": name,
            "tool": data.get("tool") or data.get("tool_name") or "",
            "task": data.get("task") or data.get("description") or "",
            "arguments": data.get("arguments") or {"description": data.get("description", "")},
            "original_query": self.state.context.get("original_query", ""),
            "kind": data.get("kind") or "client_execution_required",
            "action": data.get("action") or "client_execution_required",
            "execution_location": "client",
            "client_capabilities": list(self.state.context.get("client_capabilities") or []),
            "status": "pending", "expires_at": None, "resume_strategy": "resume_after_client_result",
        }
        self._copy_optional(data, payload, ("backend_available", "reason", "required_capability"))
        return payload

    @staticmethod
    def _copy_optional(data: Dict[str, Any], payload: Dict[str, Any], keys: tuple[str, ...]) -> None:
        for key in keys:
            if key in data and data.get(key) not in (None, ""):
                payload[key] = data[key]

    def _notify_trace_collector(self, name, input_pay, result):
        if not self.trace_collector:
            return
            
        from schemas.evolution_trace import AgentExecutionTrace, TraceStatus
        self.trace_collector.record_agent_execution(AgentExecutionTrace(
            agent_name=name,
            input_payload=input_pay,
            output_message=result.message,
            status=TraceStatus.SUCCESS if result.status != AgentStatus.FAILURE else TraceStatus.FAILURE,
            thought_process=result.thought_process,
            tool_calls=result.tool_calls
        ))

    async def _process_result(self, result: AgentResult) -> Any:
        handlers = {
            AgentStatus.COMPLETE: self._on_complete,
            AgentStatus.NEEDS_HUMAN: self._on_human_required,
            AgentStatus.NEEDS_CLIENT_EXECUTION: self._on_client_execution_required,
            AgentStatus.FAILURE: self._on_failure,
            AgentStatus.NEEDS_RETRY: self._on_retry,
            AgentStatus.SUCCESS: self._on_continue,
            AgentStatus.CONTINUE: self._on_continue,
        }
        handler = handlers.get(result.status)
        if handler:
            return await handler(result)
        return result.data

    async def _on_complete(self, result: AgentResult) -> Any:
        self.state.status = RuntimeStatus.COMPLETED
        self.state.final_result = result.data
        if self.trace_collector:
            self.trace_collector.persist_workflow(str(result.data))
        return result.data

    async def _on_failure(self, result: AgentResult) -> Any:
        self.state.status = RuntimeStatus.FAILED
        self.state.error_message = result.message
        return result.data

    async def _on_human_required(self, result: AgentResult) -> Any:
        self.state.status = RuntimeStatus.WAITING_HUMAN
        self.state.current_agent = result.next_agent or "planning"
        return result.data

    async def _on_client_execution_required(self, result: AgentResult) -> Any:
        self.state.status = RuntimeStatus.WAITING_CLIENT
        self.state.current_agent = result.next_agent or self.state.current_agent
        return result.data

    async def _on_retry(self, result: AgentResult) -> Any:
        return result.data

    async def _on_continue(self, result: AgentResult) -> Any:
        if result.next_agent:
            self.state.current_agent = result.next_agent
        return result.data

    def _handle_iteration_limit(self):
        self.state.status = RuntimeStatus.MAX_ITERATIONS
        self.state.iteration_count_round += 1
        self.state.error_message = "IterationLimitReached"

    def _handle_missing_agent(self, name):
        self.state.status = RuntimeStatus.FAILED
        self.state.error_message = f"AgentNotFound: {name}"

    def _load_saved_state(self):
        saved = self.context_storage.load(self.session_id)
        if saved:
            self.state = RuntimeState.from_dict(saved)

    def _save_current_state(self):
        if not (self.session_id and self.context_storage):
            return
        try:
            data = self.state.to_dict()
            ctx = data.get("context")
            if isinstance(ctx, dict):
                ctx.pop("mcp_registry", None)
            data = self._json_safe_snapshot(data)
            self.context_storage.save(self.session_id, data)
        except Exception:
            self.logger.exception("Failed to save runtime state")

    @staticmethod
    def _json_safe_snapshot(value: Any, depth: int = 0) -> Any:
        if depth > 6:
            return str(value)
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        if isinstance(value, dict):
            out = {}
            for k, v in value.items():
                key = str(k)
                if key in {"mcp_registry", "registry", "transport", "process", "client"} and not isinstance(v, (str, int, float, bool, list, dict)):
                    continue
                out[key] = AgentRuntime._json_safe_snapshot(v, depth + 1)
            return out
        if isinstance(value, (list, tuple, set)):
            return [AgentRuntime._json_safe_snapshot(v, depth + 1) for v in list(value)]
        try:
            import json as _json
            _json.dumps(value)
            return value
        except Exception:
            return str(value)

    ALLOWED_DECISIONS = {"approve", "reject", "authorization_completed", "cancel"}

    async def handle_decision(
        self, approved: bool = False, feedback: str = "", data: Any = None,
        decision: str = "", pending_id: str = "",
    ) -> RuntimeState:
        pending = self.state.context.get("pending_human_tool", {})
        action = self._normalize_decision(decision, approved)
        if action not in self.ALLOWED_DECISIONS:
            raise ValueError(f"invalid decision: {action}")
        idem = self._idempotent_decision(pending_id, pending, action)
        if idem is not None:
            return idem
        if self.state.status != RuntimeStatus.WAITING_HUMAN:
            raise Exception("Agent is not waiting for human decision")
        self._assert_pending(pending_id, pending)
        if action not in self.ALLOWED_DECISIONS:
            raise ValueError(f"invalid decision: {action}")
        # Validate authorization BEFORE consuming pending to avoid losing pending on auth failure.
        if action == "authorization_completed":
            self._assert_authorized(pending)
        self._record_decision(pending, action, feedback, data)
        self.state.context.pop("pending_human_tool", None)
        current_input = await self._resolve_decision(action, pending, feedback, data)
        if self.state.status != RuntimeStatus.FAILED:
            self.state.status = RuntimeStatus.RUNNING
        result = await self._run_loop(current_input)
        self._save_current_state()
        return result

    def _idempotent_decision(self, pending_id: str, pending: Dict[str, Any], action: str = ""):
        current = str(pending.get("pending_id") or "")
        decided = self.state.context.get("decided_pending_ids", {})
        prev = decided.get(pending_id)
        if pending_id and prev and pending_id != current:
            if action and prev.get("decision") and prev.get("decision") != action:
                raise ValueError("decision conflicts with previous submission")
            return self.state
        return None

    def _assert_pending(self, pending_id: str, pending: Dict[str, Any]) -> None:
        current = str(pending.get("pending_id") or "")
        decided = self.state.context.get("decided_pending_ids", {})
        if not pending_id:
            raise ValueError("pending_id is required")
        if not current:
            raise ValueError("no pending action")
        if pending_id != current:
            if pending_id in decided:
                raise ValueError("pending action already decided")
            raise ValueError("pending_id does not match current pending action")
        if current in decided:
            raise ValueError("pending action already decided")

    @staticmethod
    def _normalize_decision(decision: str, approved: bool) -> str:
        if decision:
            return decision
        return "approve" if approved else "reject"

    def _record_decision(self, pending, action, feedback, data) -> None:
        pid = str(pending.get("pending_id") or "")
        decided = self.state.context.setdefault("decided_pending_ids", {})
        if pid:
            decided[pid] = {"decision": action, "at": time.time()}
        self.state.context["human_decision"] = {
            "approved": action in {"approve", "authorization_completed"},
            "decision": action, "feedback": feedback, "data": data,
        }

    async def _resolve_decision(self, action, pending, feedback, data) -> Any:
        if action in {"reject", "cancel"}:
            return feedback or f"User {action}ed the previous step."
        if action == "authorization_completed":
            # already validated before consuming pending
            return await self._replay_approved(pending, data)
        if action == "approve":
            return await self._replay_approved(pending, data)
        raise ValueError(f"invalid decision: {action}")

    def _assert_authorized(self, pending: Dict[str, Any]) -> None:
        provider = str(pending.get("provider") or "")
        if not provider:
            return
        from infrastructure.mcp_transport.headers import AuthHeaders

        status = str(AuthHeaders(provider).token_info().get("status") or "missing")
        if status != "connected":
            raise ValueError(f"provider {provider} is not authorized: {status}")

    async def _replay_approved(self, pending: Dict[str, Any], data: Any) -> Any:
        tool = pending.get("tool", "")
        agent = self.agents.get(pending.get("agent", ""))
        replay = getattr(agent, "execute_approved", None)
        if not tool or not callable(replay):
            emit("replay_failed", tool=tool, reason="missing_replay_handler")
            return self._fallback_input(data)
        result = await replay(tool, pending.get("task", ""), self._replay_context(pending))
        self.state.add_to_history(pending.get("agent", "task_mcp"), result)
        event = "replay_succeeded" if result.status != AgentStatus.FAILURE else "replay_failed"
        emit(event, tool=tool, agent=pending.get("agent", ""), status=result.status.value)
        return self._after_replay(result, data)

    def _replay_context(self, pending: Dict[str, Any]) -> Dict[str, Any]:
        context = dict(self.state.context)
        context["tool_arguments"] = pending.get("arguments") or {"description": pending.get("task", "")}
        context["original_query"] = pending.get("original_query", "")
        return context

    def _after_replay(self, result, data: Any) -> Any:
        if result.next_agent:
            self.state.current_agent = result.next_agent
        if result.status == AgentStatus.FAILURE:
            self.state.status = RuntimeStatus.FAILED
            self.state.error_message = result.message
        return result.data if result.data is not None else self._fallback_input(data)

    def _fallback_input(self, data: Any) -> Any:
        if data is not None:
            return data
        return self.state.history[-1]["data"] if self.state.history else None

    async def handle_client_result(
        self,
        result_data: Any,
        success: bool = True,
        error: str = "",
        execution_id: str = "",
        session_id: str = "",
    ) -> RuntimeState:
        pending = self.state.context.get("pending_client_execution", {})
        exec_id = str(execution_id or "")
        if not exec_id:
            raise ValueError("execution_id is required")
        self._assert_client_session(session_id)
        if self._is_duplicate_client_result(exec_id, pending, success, result_data, error):
            return self.state
        if self.state.status != RuntimeStatus.WAITING_CLIENT:
            raise Exception("Agent is not waiting for client execution result")
        self._assert_client_execution(exec_id, session_id, pending)
        self._validate_client_result(pending, success, result_data, error)
        self._store_client_result(exec_id, result_data, success, error)
        current_input = result_data if success else f"Error from client: {error}"
        self.state.status = RuntimeStatus.RUNNING
        result = await self._run_loop(current_input)
        self._save_current_state()
        return result

    def _client_result_fingerprint(self, success: bool, result_data: Any, error: str) -> str:
        import hashlib, json
        try:
            payload = json.dumps({"success": success, "data": result_data, "error": error}, sort_keys=True, default=str)
        except Exception:
            payload = repr({"success": success, "data": result_data, "error": error})
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _is_duplicate_client_result(self, exec_id: str, pending: Dict[str, Any], success: bool, result_data: Any, error: str) -> bool:
        decided = self.state.context.setdefault("decided_client_execution_ids", {})
        prev = decided.get(exec_id)
        if not prev:
            return False
        # if it's the current pending, don't treat as duplicate (should not happen normally)
        current = str(pending.get("execution_id") or pending.get("pending_id") or "")
        if current and exec_id == current:
            return False
        fp = self._client_result_fingerprint(success, result_data, error)
        if prev.get("fingerprint") and prev.get("fingerprint") != fp:
            raise ValueError("client execution result conflicts with previous submission")
        return True

    def _store_client_result(self, exec_id: str, result_data: Any, success: bool, error: str) -> None:
        decided = self.state.context.setdefault("decided_client_execution_ids", {})
        self.state.context["last_client_execution"] = {
            "success": success, "data": result_data, "error": error, "timestamp": time.time(), "execution_id": exec_id,
        }
        if exec_id:
            decided[exec_id] = {"success": success, "at": time.time(), "fingerprint": self._client_result_fingerprint(success, result_data, error)}
        self.state.context.pop("pending_client_execution", None)

    def _assert_client_session(self, session_id: str) -> None:
        if not session_id:
            raise ValueError("session_id is required")
        expected_session = str(self.session_id or "")
        if expected_session and session_id != expected_session:
            raise ValueError("session_id does not match runtime session")

    def _assert_client_execution(self, execution_id: str, session_id: str, pending: Dict[str, Any]) -> None:
        current = str(pending.get("execution_id") or pending.get("pending_id") or "")
        if not current:
            raise ValueError("no pending client execution")
        if execution_id != current:
            raise ValueError("execution_id does not match current pending client execution")
        self._assert_client_session(session_id)

    def _validate_client_result(self, pending: Dict[str, Any], success: bool, result_data: Any, error: str) -> None:
        if not success and not str(error or "").strip():
            raise RuntimeError("error is required when client execution fails")
        required = str(pending.get("required_capability") or "")
        if required:
            allowed = set(str(x) for x in (self.state.context.get("client_capabilities") or []))
            if required not in allowed:
                raise RuntimeError(f"client capability not allowed for pending execution: {required}")
        if required == "shell" and success and not isinstance(result_data, dict):
            raise RuntimeError("shell execution result must be an object")
        if required == "filesystem" and success and result_data is None:
            raise RuntimeError("filesystem execution result must include data")
