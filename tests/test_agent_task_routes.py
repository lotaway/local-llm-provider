import asyncio
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from clients.agents.agent_runtime import AgentRuntime
from domain.runtime.task_dag import AgentTask, AgentTaskDAG
from interfaces.http.routes.agent_routes import AgentRunManager


def test_run_task_status_and_events_are_owner_scoped_and_redacted():
    runtime = AgentRuntime(None, max_iterations=2, session_id="session-1")
    runtime.register_agent("qa", SimpleNamespace(name="qa"))
    runtime.initialize_run(
        "run-1",
        "inspect task execution",
        start_agent="qa",
        initial_context={"session_id": "session-1", "client_id": "client-1", "owner_id": "client-1"},
    )
    dag = AgentTaskDAG("run-1", (
        AgentTask(
            task_id="task-1",
            run_id="run-1",
            agent_name="task_llm",
            input={"description": "safe task"},
            input_schema={"type": "object"},
        ),
    ))
    runtime.orchestrator = SimpleNamespace(dag=dag)
    manager = AgentRunManager()
    manager.runs["run-1"] = manager._record(
        "run-1",
        "session-1",
        runtime,
        runtime.get_state(),
        client_id="client-1",
        owner_id="client-1",
    )

    async def emit():
        await runtime.task_observability.emit_run_event(
            "run-1",
            "session-1",
            "plan_created",
            plan_version=1,
            task_count=1,
            private_prompt="hidden",
        )

    asyncio.run(emit())
    status = manager.get_task_status("run-1", client_id="client-1")
    events = manager.get_task_events("run-1", client_id="client-1")

    assert status["tasks"][0]["task_id"] == "task-1"
    assert status["tasks"][0]["agent_name"] == "task_llm"
    assert events["events"][0]["event_type"] == "plan_created"
    assert "private_prompt" not in events["events"][0]["metadata"]
    with pytest.raises(HTTPException) as error:
        manager.get_task_status("run-1", client_id="another-client")
    assert error.value.status_code == 403
