import logging
import asyncio
import time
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
            "agent": name,
            "tool": data.get("tool", ""),
            "task": data.get("task", ""),
            "arguments": data.get("arguments", {}),
            "original_query": self.state.context.get("original_query", ""),
            "kind": data.get("kind") or data.get("action") or "tool_approval",
        }
        for key in ("action", "provider", "resource_metadata", "safety", "scopes", "authorize_url", "state", "redirect_uri"):
            if key in data and data.get(key) not in (None, ""):
                payload[key] = data[key]
        return payload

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
        if self.session_id and self.context_storage:
            self.context_storage.save(self.session_id, self.state.to_dict())

    async def handle_decision(self, approved: bool, feedback: str, data: Any = None) -> RuntimeState:
        if self.state.status != RuntimeStatus.WAITING_HUMAN:
            raise Exception("Agent is not waiting for human decision")

        pending = self.state.context.pop("pending_human_tool", {})
        self.state.context["human_decision"] = {
            "approved": approved,
            "feedback": feedback,
            "data": data,
        }

        if not approved:
            current_input = feedback or "User rejected the previous step."
        else:
            current_input = await self._replay_approved(pending, data)

        if self.state.status != RuntimeStatus.FAILED:
            self.state.status = RuntimeStatus.RUNNING
        return await self._run_loop(current_input)

    async def _replay_approved(self, pending: Dict[str, Any], data: Any) -> Any:
        tool = pending.get("tool", "")
        agent = self.agents.get(pending.get("agent", ""))
        replay = getattr(agent, "execute_approved", None)
        if not tool or not callable(replay):
            emit("replay_failed", tool=tool, reason="missing_replay_handler")
            return self._fallback_input(data)
        context = dict(self.state.context)
        context["tool_arguments"] = pending.get("arguments") or {
            "description": pending.get("task", "")
        }
        context["original_query"] = pending.get("original_query", "")
        result = await replay(tool, pending.get("task", ""), context)
        self.state.add_to_history(pending.get("agent", "task_mcp"), result)
        event = "replay_succeeded" if result.status != AgentStatus.FAILURE else "replay_failed"
        emit(event, tool=tool, agent=pending.get("agent", ""), status=result.status.value)
        return self._after_replay(result, data)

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

    async def handle_client_result(self, result_data: Any, success: bool = True, error: str = "") -> RuntimeState:
        if self.state.status != RuntimeStatus.WAITING_CLIENT:
            raise Exception("Agent is not waiting for client execution result")

        self.state.context["last_client_execution"] = {
            "success": success,
            "data": result_data,
            "error": error,
            "timestamp": time.time() if hasattr(time, "time") else 0
        }

        current_input = result_data if success else f"Error from client: {error}"
        self.state.status = RuntimeStatus.RUNNING
        return await self._run_loop(current_input)
