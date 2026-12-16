from datetime import datetime, timezone
from unittest.mock import Mock

from schemas.evolution_trace import AgentExecutionTrace, ToolCallTrace, TraceStatus
from services.molt_trace_collector import MoltTraceCollector


def test_trace_collector_redacts_secrets_and_local_paths_before_persistence():
    repository = Mock()
    collector = MoltTraceCollector(repository)
    collector.start_workflow("session-1", "use apiKey=raw-key at /Users/developer/private/config.json")
    collector.record_agent_execution(AgentExecutionTrace(
        agent_name="mcp",
        input_payload={"accessToken": "input-secret", "path": r"C:\Users\developer\private\file.txt"},
        output_message="token=output-secret",
        status=TraceStatus.SUCCESS,
        thought_process="read /home/developer/.ssh/id_rsa",
        tool_calls=[
            ToolCallTrace(
                tool_name="write_file",
                arguments={"apiKey": "argument-secret"},
                raw_observation={"refreshToken": "tool-secret"},
                latency_ms=1,
            )
        ],
    ))

    collector.persist_workflow("completed with secret=final-secret")

    trace = repository.save_trace.call_args.args[0]

    assert "raw-key" not in trace.initial_query
    assert "/Users/developer" not in trace.initial_query
    step = trace.execution_steps[0]
    assert step.input_payload["accessToken"] == "[REDACTED]"
    assert "[LOCAL_PATH]" in step.input_payload["path"]
    assert "output-secret" not in step.output_message
    assert "[LOCAL_PATH]" in step.thought_process
    assert step.tool_calls[0].arguments["apiKey"] == "[REDACTED]"
    assert step.tool_calls[0].raw_observation["refreshToken"] == "[REDACTED]"
    assert "final-secret" not in trace.final_answer
