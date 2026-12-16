from datetime import datetime
from typing import Dict, List, Optional, Any
from schemas.evolution_trace import WorkflowTrace, AgentExecutionTrace, TraceStatus
from services.interfaces.trace_collector import TraceCollector
from dataclasses import replace
from domain.sensitive_data import redact_persisted_data, redact_persisted_text

class MoltTraceCollector(TraceCollector):
    def __init__(self, repository: Any):
        self._repository = repository
        self._current_workflow: Optional[Dict] = None

    def start_workflow(self, session_id: str, query: str) -> None:
        self._current_workflow = {
            "session_id": session_id,
            "initial_query": redact_persisted_text(query),
            "steps": [],
            "start_time": datetime.now()
        }

    def record_agent_execution(self, trace: AgentExecutionTrace) -> None:
        if self._is_workflow_active():
            self._current_workflow["steps"].append(
                replace(
                    trace,
                    input_payload=redact_persisted_data(trace.input_payload),
                    output_message=redact_persisted_text(trace.output_message),
                    thought_process=(
                        redact_persisted_text(trace.thought_process)
                        if trace.thought_process is not None
                        else None
                    ),
                    tool_calls=[
                        replace(
                            tool,
                            arguments=redact_persisted_data(tool.arguments),
                            raw_observation=redact_persisted_data(tool.raw_observation),
                        )
                        for tool in trace.tool_calls
                    ],
                )
            )

    def persist_workflow(self, final_answer: str) -> None:
        if not self._is_workflow_active():
            raise RuntimeError("WorkflowNotStarted")
        
        workflow = self._extract_workflow_trace(redact_persisted_text(final_answer))
        self._repository.save_trace(workflow)
        self._current_workflow = None

    def _is_workflow_active(self) -> bool:
        return self._current_workflow is not None

    def _extract_workflow_trace(self, final_answer: str) -> WorkflowTrace:
        start_time = self._current_workflow["start_time"]
        duration = datetime.now() - start_time
        return WorkflowTrace(
            session_id=self._current_workflow["session_id"],
            initial_query=self._current_workflow["initial_query"],
            execution_steps=self._current_workflow["steps"],
            final_answer=final_answer,
            total_latency_ms=duration.total_seconds() * 1000
        )
