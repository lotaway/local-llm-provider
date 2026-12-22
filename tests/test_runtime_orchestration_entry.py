import asyncio

from application.orchestration.orchestrator import MultiAgentOrchestrator, OrchestrationPolicy
from application.orchestration.planning import PlanOutput
from application.orchestration.task_dispatcher import AgentTaskDispatcher
from application.runtime.task_result_aggregator import TaskResultAggregator
from clients.agents.agent_base import AgentResult, AgentStatus
from clients.agents.agent_runtime import AgentRuntime
from clients.agents.runtime_state import RuntimeStatus


class FakeAgent:
    name = "task_llm"

    def __init__(self, name, answer):
        self.name = name
        self.answer = answer

    async def execute(self, input_data, context, private_context, stream_callback=None):
        return AgentResult(AgentStatus.SUCCESS, self.answer, metadata={"quality_score": 1.0})


def test_runtime_uses_orchestrator_when_explicitly_enabled():
    runtime = AgentRuntime(None, max_iterations=3)
    runtime.register_agent("qa", FakeAgent("qa", "qa"))
    runtime.register_agent("task_llm", FakeAgent("task_llm", "llm-answer"))
    runtime.register_agent("task_rag", FakeAgent("task_rag", "rag-answer"))
    runtime.initialize({
        "enable_multi_agent_orchestration": True,
        "orchestration_policy": {"enabled": True, "require_parallel_benefit": True},
        "session_id": "sess-1",
    })
    runtime.initialize_run("run-1", "compare two sources", start_agent="qa", initial_context={"session_id": "sess-1"})
    dispatcher = AgentTaskDispatcher("run-1", {"task_llm": runtime.agents["task_llm"], "task_rag": runtime.agents["task_rag"]}, session_id="sess-1", runtime_context=dict(runtime.state.context))
    runtime.orchestrator = MultiAgentOrchestrator(
        OrchestrationPolicy(),
        planner=lambda req: PlanOutput({"completed": False, "plan": [
            {"task_id": "T1", "description": "llm", "agent_type": "llm", "dependencies": [], "timeout_seconds": 60, "output_schema": {"type": "string"}},
            {"task_id": "T2", "description": "rag", "agent_type": "rag", "dependencies": [], "timeout_seconds": 60, "output_schema": {"type": "string"}},
        ]}),
        dispatcher=dispatcher,
        session_id="sess-1",
    )
    runtime.orchestration_dispatcher = dispatcher
    runtime.orchestration_result_aggregator = TaskResultAggregator(dispatcher.result_loader())

    state = asyncio.run(runtime.execute("compare two sources", start_agent="qa"))

    assert state.status == RuntimeStatus.COMPLETED
    assert "llm-answer" in state.final_result
    assert "rag-answer" in state.final_result
    assert state.final_meta["orchestrated"] is True
    assert any(d["mode"] == "multi_agent_completed" for d in state.context["orchestration_decisions"])


def test_runtime_falls_back_to_normal_path_when_orchestration_disabled():
    class QA:
        name = "qa"
        async def execute(self, input_data, context, private_context, stream_callback=None):
            return AgentResult(AgentStatus.COMPLETE, "normal")

    runtime = AgentRuntime(None, max_iterations=3)
    runtime.register_agent("qa", QA())
    runtime.initialize()
    state = asyncio.run(runtime.execute("hello", start_agent="qa"))
    assert state.status == RuntimeStatus.COMPLETED
    assert state.final_result == "normal"


def test_runtime_does_not_use_multi_agent_when_policy_disallows():
    class QA:
        name = "qa"
        async def execute(self, input_data, context, private_context, stream_callback=None):
            return AgentResult(AgentStatus.COMPLETE, "normal")

    runtime = AgentRuntime(None, max_iterations=3)
    runtime.register_agent("qa", QA())
    runtime.register_agent("task_llm", FakeAgent("task_llm", "llm-answer"))
    runtime.register_agent("task_rag", FakeAgent("task_rag", "rag-answer"))
    runtime.initialize({
        "enable_multi_agent_orchestration": True,
        "orchestration_policy": {"enabled": False},
        "session_id": "sess-1",
    })
    runtime.initialize_run("run-1", "hello", start_agent="qa", initial_context={"session_id": "sess-1"})
    dispatcher = AgentTaskDispatcher("run-1", {"task_llm": runtime.agents["task_llm"], "task_rag": runtime.agents["task_rag"]}, session_id="sess-1", runtime_context=dict(runtime.state.context))
    runtime.orchestrator = MultiAgentOrchestrator(OrchestrationPolicy(enabled=False), planner=lambda req: (_ for _ in ()).throw(AssertionError("planner should not run")), dispatcher=dispatcher, session_id="sess-1")
    runtime.orchestration_dispatcher = dispatcher
    runtime.orchestration_result_aggregator = TaskResultAggregator(dispatcher.result_loader())

    state = asyncio.run(runtime.execute("hello", start_agent="qa"))
    assert state.status == RuntimeStatus.COMPLETED
    assert state.final_result == "normal"
    assert any(d["reason"] == "policy_or_availability" for d in state.context.get("orchestration_decisions", []))


def test_runtime_falls_back_when_planner_returns_no_plan():
    class QA:
        name = "qa"
        async def execute(self, input_data, context, private_context, stream_callback=None):
            return AgentResult(AgentStatus.COMPLETE, "normal")

    runtime = AgentRuntime(None, max_iterations=3)
    runtime.register_agent("qa", QA())
    runtime.register_agent("task_llm", FakeAgent("task_llm", "llm-answer"))
    runtime.register_agent("task_rag", FakeAgent("task_rag", "rag-answer"))
    runtime.initialize({
        "enable_multi_agent_orchestration": True,
        "orchestration_policy": {"enabled": True, "require_parallel_benefit": True},
        "session_id": "sess-1",
    })
    runtime.initialize_run("run-1", "hello", start_agent="qa", initial_context={"session_id": "sess-1"})
    dispatcher = AgentTaskDispatcher("run-1", {"task_llm": runtime.agents["task_llm"], "task_rag": runtime.agents["task_rag"]}, session_id="sess-1", runtime_context=dict(runtime.state.context))
    runtime.orchestrator = MultiAgentOrchestrator(
        OrchestrationPolicy(),
        planner=lambda req: PlanOutput({"completed": True, "answer": "just answer"}),
        dispatcher=dispatcher,
        session_id="sess-1",
    )
    runtime.orchestration_dispatcher = dispatcher
    runtime.orchestration_result_aggregator = TaskResultAggregator(dispatcher.result_loader())

    state = asyncio.run(runtime.execute("hello", start_agent="qa"))
    assert state.status == RuntimeStatus.COMPLETED
    assert state.final_result == "normal"
    assert any(d["mode"] == "single_agent" for d in state.context.get("orchestration_decisions", []))


def test_runtime_orchestration_uses_original_query_and_records_audit():
    captured = {}

    class QA:
        name = "qa"
        async def execute(self, input_data, context, private_context, stream_callback=None):
            return AgentResult(AgentStatus.COMPLETE, "normal")

    runtime = AgentRuntime(None, max_iterations=3)
    runtime.register_agent("qa", QA())
    runtime.register_agent("task_llm", FakeAgent("task_llm", "llm-answer"))
    runtime.register_agent("task_rag", FakeAgent("task_rag", "rag-answer"))
    runtime.initialize({
        "enable_multi_agent_orchestration": True,
        "orchestration_policy": {"enabled": True, "require_parallel_benefit": True},
        "session_id": "sess-1",
    })
    runtime.initialize_run("run-1", "original goal", start_agent="qa", initial_context={"session_id": "sess-1"})

    def planner(req):
        captured["original_query"] = req.original_query
        captured["session_id"] = req.session_id
        return PlanOutput({"completed": False, "plan": [
            {"task_id": "T1", "description": "llm", "agent_type": "llm", "dependencies": [], "timeout_seconds": 60, "output_schema": {"type": "string"}},
            {"task_id": "T2", "description": "rag", "agent_type": "rag", "dependencies": [], "timeout_seconds": 60, "output_schema": {"type": "string"}},
        ]})

    dispatcher = AgentTaskDispatcher("run-1", {"task_llm": runtime.agents["task_llm"], "task_rag": runtime.agents["task_rag"]}, session_id="sess-1", runtime_context=dict(runtime.state.context))
    runtime.orchestrator = MultiAgentOrchestrator(OrchestrationPolicy(), planner=planner, dispatcher=dispatcher, session_id="sess-1")
    runtime.orchestration_dispatcher = dispatcher
    runtime.orchestration_result_aggregator = TaskResultAggregator(dispatcher.result_loader())

    state = asyncio.run(runtime.execute("original goal", start_agent="qa"))

    assert captured["original_query"] == "original goal"
    assert captured["session_id"] == "sess-1"
    assert state.status == RuntimeStatus.COMPLETED
    assert state.context["orchestration_decisions"][0]["reason"] == "policy_allows"


def test_runtime_orchestration_waits_and_resumes_single_human_task():
    class HumanThenSuccess:
        name = "task_rag"
        def __init__(self):
            self.calls = 0
        async def execute(self, input_data, context, private_context, stream_callback=None):
            self.calls += 1
            if context.get("human_decision", {}).get("approved"):
                return AgentResult(AgentStatus.SUCCESS, "rag-approved", metadata={"quality_score": 1.0})
            return AgentResult(
                AgentStatus.NEEDS_HUMAN,
                {"kind": "tool_approval", "tool": "rag.search", "task": "search", "arguments": {"q": "x"}},
                metadata={"quality_score": 0.0},
            )

    runtime = AgentRuntime(None, max_iterations=3)
    runtime.register_agent("qa", FakeAgent("qa", "qa"))
    runtime.register_agent("task_llm", FakeAgent("task_llm", "llm-answer"))
    rag = HumanThenSuccess()
    runtime.register_agent("task_rag", rag)
    runtime.initialize({
        "enable_multi_agent_orchestration": True,
        "orchestration_policy": {"enabled": True, "require_parallel_benefit": False},
        "session_id": "sess-1",
    })
    runtime.initialize_run("run-1", "goal", start_agent="qa", initial_context={"session_id": "sess-1"})
    dispatcher = AgentTaskDispatcher("run-1", {"task_llm": runtime.agents["task_llm"], "task_rag": runtime.agents["task_rag"]}, session_id="sess-1", runtime_context=dict(runtime.state.context))
    runtime.orchestrator = MultiAgentOrchestrator(
        OrchestrationPolicy(require_parallel_benefit=False),
        planner=lambda req: PlanOutput({"completed": False, "plan": [
            {"task_id": "T1", "description": "llm", "agent_type": "llm", "dependencies": [], "timeout_seconds": 60, "output_schema": {"type": "string"}},
            {"task_id": "T2", "description": "rag", "agent_type": "rag", "dependencies": ["T1"], "timeout_seconds": 60, "output_schema": {"type": "string"}},
        ]}),
        dispatcher=dispatcher,
        session_id="sess-1",
    )
    runtime.orchestration_dispatcher = dispatcher
    runtime.orchestration_result_aggregator = TaskResultAggregator(dispatcher.result_loader())

    state = asyncio.run(runtime.execute("goal", start_agent="qa"))
    assert state.status == RuntimeStatus.WAITING_HUMAN
    pending = state.context.get("pending_human_tool")
    assert pending["orchestration"] is True
    assert pending["orchestration_task_id"] == "T2"

    resumed = asyncio.run(runtime.handle_decision(True, "ok", pending_id=pending["pending_id"]))
    assert resumed.status == RuntimeStatus.COMPLETED
    assert "rag-approved" in str(resumed.final_result)


def test_runtime_does_not_fallback_after_dispatch_side_effects():
    class QA:
        name = "qa"
        async def execute(self, input_data, context, private_context, stream_callback=None):
            return AgentResult(AgentStatus.COMPLETE, "should-not-run")

    class BadAgent:
        name = "task_rag"
        async def execute(self, input_data, context, private_context, stream_callback=None):
            return AgentResult(AgentStatus.FAILURE, "boom", error_code="bad")

    runtime = AgentRuntime(None, max_iterations=3)
    runtime.register_agent("qa", QA())
    runtime.register_agent("task_llm", FakeAgent("task_llm", "llm-answer"))
    runtime.register_agent("task_rag", BadAgent())
    runtime.initialize({
        "enable_multi_agent_orchestration": True,
        "orchestration_policy": {"enabled": True, "require_parallel_benefit": True, "allow_single_agent_fallback": True},
        "session_id": "sess-1",
    })
    runtime.initialize_run("run-1", "goal", start_agent="qa", initial_context={"session_id": "sess-1"})
    dispatcher = AgentTaskDispatcher("run-1", {"task_llm": runtime.agents["task_llm"], "task_rag": runtime.agents["task_rag"]}, session_id="sess-1", runtime_context=dict(runtime.state.context))
    runtime.orchestrator = MultiAgentOrchestrator(
        OrchestrationPolicy(),
        planner=lambda req: PlanOutput({"completed": False, "plan": [
            {"task_id": "T1", "description": "llm", "agent_type": "llm", "dependencies": [], "timeout_seconds": 60, "output_schema": {"type": "string"}},
            {"task_id": "T2", "description": "rag", "agent_type": "rag", "dependencies": [], "timeout_seconds": 60, "output_schema": {"type": "string"}},
        ]}),
        dispatcher=dispatcher,
        session_id="sess-1",
    )
    runtime.orchestration_dispatcher = dispatcher
    runtime.orchestration_result_aggregator = TaskResultAggregator(dispatcher.result_loader())

    state = asyncio.run(runtime.execute("goal", start_agent="qa"))
    assert state.status == RuntimeStatus.FAILED
    assert state.final_result is None
    assert any(d["mode"] == "multi_agent_failed" for d in state.context.get("orchestration_decisions", []))


def test_orchestration_agent_allowlist_is_independent_from_tool_capabilities():
    class NonDelegableAgent(FakeAgent):
        delegable = False

    class UnavailableAgent(FakeAgent):
        available = False

    runtime = AgentRuntime(None, max_iterations=3)
    runtime.register_agent("qa", FakeAgent("qa", "qa"))
    runtime.register_agent("task_llm", FakeAgent("task_llm", "llm"))
    runtime.register_agent("task_rag", FakeAgent("task_rag", "rag"))
    runtime.register_agent("task_mcp", NonDelegableAgent("task_mcp", "mcp"))
    runtime.register_agent("task_skill", UnavailableAgent("task_skill", "skill"))
    runtime.initialize({
        "authorized_capabilities": ["shell"],
        "orchestration_policy": {"enabled": True},
        "session_id": "sess-allowlist",
    })
    runtime.initialize_run(
        "run-allowlist",
        "goal",
        start_agent="qa",
        initial_context={"authorized_capabilities": ["shell"], "session_id": "sess-allowlist"},
    )

    orchestration_input = runtime._build_orchestration_input("goal")

    assert orchestration_input.allowed_agent_names == ("task_llm", "task_rag")


def test_runtime_resumes_multiple_client_pending_tasks_independently():
    class ClientAgent(FakeAgent):
        async def execute(self, input_data, context, private_context, stream_callback=None):
            client_result = context.get("last_client_execution")
            if isinstance(client_result, dict):
                return AgentResult(
                    AgentStatus.SUCCESS,
                    f"{self.name}:{client_result.get('data')}",
                    metadata={"quality_score": 1.0},
                )
            return AgentResult(
                AgentStatus.NEEDS_CLIENT_EXECUTION,
                {"kind": "client_execution_required", "task": self.name},
                "client execution is required",
            )

    runtime = AgentRuntime(None, max_iterations=3, session_id="sess-multi-pending")
    runtime.register_agent("qa", FakeAgent("qa", "qa"))
    runtime.register_agent("task_llm", ClientAgent("task_llm", ""))
    runtime.register_agent("task_rag", ClientAgent("task_rag", ""))
    runtime.initialize({
        "enable_multi_agent_orchestration": True,
        "orchestration_policy": {"enabled": True, "require_parallel_benefit": True},
        "session_id": "sess-multi-pending",
    })
    runtime.initialize_run(
        "run-multi-pending",
        "complete two client tasks",
        start_agent="qa",
        initial_context={
            "session_id": "sess-multi-pending",
            "owner_id": "owner-1",
            "client_id": "client-1",
        },
    )
    dispatcher = AgentTaskDispatcher(
        "run-multi-pending",
        {
            "task_llm": runtime.agents["task_llm"],
            "task_rag": runtime.agents["task_rag"],
        },
        session_id="sess-multi-pending",
        runtime_context=dict(runtime.state.context),
        private_contexts=runtime.state.private_contexts,
    )
    runtime.orchestrator = MultiAgentOrchestrator(
        OrchestrationPolicy(require_parallel_benefit=True),
        planner=lambda req: PlanOutput({"completed": False, "plan": [
            {"task_id": "T1", "description": "client llm", "agent_type": "llm", "dependencies": [], "timeout_seconds": 60, "output_schema": {"type": "string"}},
            {"task_id": "T2", "description": "client rag", "agent_type": "rag", "dependencies": [], "timeout_seconds": 60, "output_schema": {"type": "string"}},
        ]}),
        dispatcher=dispatcher,
        pending_registry=runtime.task_pending_registry,
        session_id="sess-multi-pending",
    )
    runtime.orchestration_dispatcher = dispatcher
    runtime.orchestration_result_aggregator = TaskResultAggregator(dispatcher.result_loader())

    state = asyncio.run(runtime.execute("complete two client tasks", start_agent="qa"))

    assert state.status == RuntimeStatus.WAITING_CLIENT
    pending = list(state.context["pending_tasks"])
    assert len(pending) == 2

    first = asyncio.run(runtime.handle_client_result(
        {"value": "first"},
        success=True,
        execution_id=pending[0]["execution_id"],
        session_id="sess-multi-pending",
    ))
    assert first.status == RuntimeStatus.WAITING_CLIENT
    assert len(first.context["pending_tasks"]) == 1

    second_pending = first.context["pending_tasks"][0]
    completed = asyncio.run(runtime.handle_client_result(
        {"value": "second"},
        success=True,
        execution_id=second_pending["execution_id"],
        session_id="sess-multi-pending",
    ))

    assert completed.status == RuntimeStatus.COMPLETED
    assert "first" in completed.final_result
    assert "second" in completed.final_result


def test_runtime_cancel_propagates_to_orchestration_pending_tasks():
    class WaitingAgent(FakeAgent):
        async def execute(self, input_data, context, private_context, stream_callback=None):
            return AgentResult(
                AgentStatus.NEEDS_CLIENT_EXECUTION,
                {"kind": "client_execution_required", "task": self.name},
                "client execution is required",
            )

    runtime = AgentRuntime(None, max_iterations=3, session_id="sess-cancel")
    runtime.register_agent("qa", FakeAgent("qa", "qa"))
    runtime.register_agent("task_llm", WaitingAgent("task_llm", ""))
    runtime.register_agent("task_rag", FakeAgent("task_rag", "rag"))
    runtime.initialize({
        "enable_multi_agent_orchestration": True,
        "orchestration_policy": {"enabled": True, "require_parallel_benefit": True},
        "session_id": "sess-cancel",
    })
    runtime.initialize_run(
        "run-cancel",
        "cancel this run",
        start_agent="qa",
        initial_context={"session_id": "sess-cancel", "owner_id": "owner-1", "client_id": "client-1"},
    )
    dispatcher = AgentTaskDispatcher(
        "run-cancel",
        {"task_llm": runtime.agents["task_llm"], "task_rag": runtime.agents["task_rag"]},
        session_id="sess-cancel",
        runtime_context=dict(runtime.state.context),
        private_contexts=runtime.state.private_contexts,
    )
    runtime.orchestrator = MultiAgentOrchestrator(
        OrchestrationPolicy(),
        planner=lambda req: PlanOutput({"completed": False, "plan": [
            {"task_id": "T1", "description": "client", "agent_type": "llm", "dependencies": [], "timeout_seconds": 60, "output_schema": {"type": "string"}},
            {"task_id": "T2", "description": "rag", "agent_type": "rag", "dependencies": [], "timeout_seconds": 60, "output_schema": {"type": "string"}},
        ]}),
        dispatcher=dispatcher,
        pending_registry=runtime.task_pending_registry,
        session_id="sess-cancel",
    )
    runtime.orchestration_dispatcher = dispatcher
    runtime.orchestration_result_aggregator = TaskResultAggregator(dispatcher.result_loader())

    waiting = asyncio.run(runtime.execute("cancel this run", start_agent="qa"))
    assert waiting.status == RuntimeStatus.WAITING_CLIENT

    cancelled = asyncio.run(runtime.cancel())

    assert cancelled.status == RuntimeStatus.CANCELLED
    assert cancelled.context["pending_tasks"] == []
    assert asyncio.run(runtime.task_pending_registry.list_pending("run-cancel")) == ()


def test_runtime_streams_safe_task_lifecycle_events_through_existing_callback():
    import json

    runtime = AgentRuntime(None, max_iterations=3)
    runtime.register_agent("qa", FakeAgent("qa", "qa"))
    runtime.register_agent("task_llm", FakeAgent("task_llm", "llm-answer"))
    runtime.register_agent("task_rag", FakeAgent("task_rag", "rag-answer"))
    runtime.initialize({
        "enable_multi_agent_orchestration": True,
        "orchestration_policy": {"enabled": True},
        "session_id": "sess-stream",
    })
    runtime.initialize_run("run-stream", "compare sources", start_agent="qa", initial_context={"session_id": "sess-stream"})
    dispatcher = AgentTaskDispatcher(
        "run-stream",
        {"task_llm": runtime.agents["task_llm"], "task_rag": runtime.agents["task_rag"]},
        session_id="sess-stream",
        runtime_context=dict(runtime.state.context),
    )
    runtime.orchestrator = MultiAgentOrchestrator(
        OrchestrationPolicy(),
        planner=lambda req: PlanOutput({"completed": False, "plan": [
            {"task_id": "T1", "description": "llm", "agent_type": "llm", "dependencies": [], "timeout_seconds": 60, "output_schema": {"type": "string"}},
            {"task_id": "T2", "description": "rag", "agent_type": "rag", "dependencies": [], "timeout_seconds": 60, "output_schema": {"type": "string"}},
        ]}),
        dispatcher=dispatcher,
        observability=runtime.task_observability,
        session_id="sess-stream",
    )
    runtime.orchestration_dispatcher = dispatcher
    runtime.orchestration_result_aggregator = TaskResultAggregator(dispatcher.result_loader())
    streamed = []

    state = asyncio.run(runtime.execute(
        "compare sources",
        start_agent="qa",
        stream_callback=lambda value: streamed.append(json.loads(value)),
    ))

    task_events = [item for item in streamed if item.get("type") == "agent_task_event"]
    assert state.status == RuntimeStatus.COMPLETED
    assert any(item["event_type"] == "task_started" for item in task_events)
    assert any(item["event_type"] == "task_completed" for item in task_events)
    assert all("thought_process" not in item and "prompt" not in item for item in task_events)


def test_runtime_enforces_orchestration_deadline_and_cancels_running_tasks():
    class SlowAgent(FakeAgent):
        async def execute(self, input_data, context, private_context, stream_callback=None):
            await asyncio.sleep(1)
            return AgentResult(AgentStatus.SUCCESS, "late")

    runtime = AgentRuntime(None, max_iterations=3)
    runtime.register_agent("qa", FakeAgent("qa", "qa"))
    runtime.register_agent("task_llm", SlowAgent("task_llm", ""))
    runtime.register_agent("task_rag", FakeAgent("task_rag", "rag-answer"))
    runtime.initialize({
        "enable_multi_agent_orchestration": True,
        "orchestration_policy": {
            "enabled": True,
            "total_timeout_seconds": 0.05,
            "max_parallel_tasks": 2,
        },
        "session_id": "sess-timeout",
    })
    runtime.initialize_run("run-timeout", "slow comparison", start_agent="qa", initial_context={"session_id": "sess-timeout"})
    dispatcher = AgentTaskDispatcher(
        "run-timeout",
        {"task_llm": runtime.agents["task_llm"], "task_rag": runtime.agents["task_rag"]},
        session_id="sess-timeout",
        runtime_context=dict(runtime.state.context),
    )
    runtime.orchestrator = MultiAgentOrchestrator(
        OrchestrationPolicy(total_timeout_seconds=0.05),
        planner=lambda req: PlanOutput({"completed": False, "plan": [
            {"task_id": "T1", "description": "slow", "agent_type": "llm", "dependencies": [], "timeout_seconds": 60, "output_schema": {"type": "string"}},
            {"task_id": "T2", "description": "fast", "agent_type": "rag", "dependencies": [], "timeout_seconds": 60, "output_schema": {"type": "string"}},
        ]}),
        dispatcher=dispatcher,
        session_id="sess-timeout",
    )
    runtime.orchestration_dispatcher = dispatcher
    runtime.orchestration_result_aggregator = TaskResultAggregator(dispatcher.result_loader())

    state = asyncio.run(runtime.execute("slow comparison", start_agent="qa"))

    assert state.status == RuntimeStatus.FAILED
    assert state.error_message == "orchestration_timeout"
    assert state.context["orchestration_status"] == "timed_out"
    assert runtime.orchestrator.phase.value == "cancelled"


def test_runtime_replans_failed_tasks_without_repeating_completed_tasks():
    class FailOnceAgent(FakeAgent):
        def __init__(self):
            super().__init__("recovered")
            self.calls = 0

        async def execute(self, input_data, context, private_context, stream_callback=None):
            self.calls += 1
            if self.calls == 1:
                return AgentResult(AgentStatus.FAILURE, "temporary failure", error_code="temporary_failure")
            assert context["completed_task_results"]["T2"] == "preserved"
            return AgentResult(AgentStatus.SUCCESS, "recovered", metadata={"quality_score": 1.0})

    llm = FailOnceAgent()
    rag = FakeAgent("task_rag", "preserved")
    runtime = AgentRuntime(None, max_iterations=3)
    runtime.register_agent("qa", FakeAgent("qa", "qa"))
    runtime.register_agent("task_llm", llm)
    runtime.register_agent("task_rag", rag)
    runtime.initialize({
        "enable_multi_agent_orchestration": True,
        "orchestration_policy": {
            "enabled": True,
            "max_replans": 1,
            "require_parallel_benefit": True,
        },
        "session_id": "sess-replan",
    })
    runtime.initialize_run("run-replan", "recover failed work", start_agent="qa", initial_context={"session_id": "sess-replan"})
    dispatcher = AgentTaskDispatcher(
        "run-replan",
        {"task_llm": llm, "task_rag": rag},
        session_id="sess-replan",
        runtime_context=dict(runtime.state.context),
    )
    calls = {"count": 0}

    def planner(request):
        calls["count"] += 1
        if calls["count"] == 1:
            return PlanOutput({"completed": False, "plan": [
                {"task_id": "T1", "description": "fragile", "agent_type": "llm", "dependencies": [], "timeout_seconds": 60, "output_schema": {"type": "string"}},
                {"task_id": "T2", "description": "stable", "agent_type": "rag", "dependencies": [], "timeout_seconds": 60, "output_schema": {"type": "string"}},
            ]})
        assert request.feedback
        assert request.previous_plan
        assert request.runtime_context["completed_task_results"]["T2"] == "preserved"
        return PlanOutput({"completed": False, "plan": [
            {"task_id": "T3", "description": "replacement", "agent_type": "llm", "dependencies": [], "timeout_seconds": 60, "output_schema": {"type": "string"}},
        ]})

    runtime.orchestrator = MultiAgentOrchestrator(
        OrchestrationPolicy(max_replans=1),
        planner=planner,
        dispatcher=dispatcher,
        session_id="sess-replan",
    )
    runtime.orchestration_dispatcher = dispatcher
    runtime.orchestration_result_aggregator = TaskResultAggregator(dispatcher.result_loader(), max_replans=1)

    state = asyncio.run(runtime.execute("recover failed work", start_agent="qa"))

    assert state.status == RuntimeStatus.COMPLETED
    assert calls["count"] == 2
    assert llm.calls == 2
    assert len(rag.calls) == 1
    assert runtime.orchestrator.phase.value == "complete"
    assert len(runtime.orchestrator.replan_records) == 1
    assert "preserved" in state.final_result
    assert "recovered" in state.final_result


def test_runtime_recovers_completed_dependency_output_before_resuming_pending_task():
    class ClientAgent(FakeAgent):
        async def execute(self, input_data, context, private_context, stream_callback=None):
            client_result = context.get("last_client_execution")
            if isinstance(client_result, dict):
                self.calls.append((input_data, context, private_context, stream_callback))
                return AgentResult(
                    AgentStatus.SUCCESS,
                    {"answer": "client-complete", "upstream": context["upstream_task_results"]["T1"]["value"]},
                    metadata={"quality_score": 1.0},
                )
            return AgentResult(
                AgentStatus.NEEDS_CLIENT_EXECUTION,
                {"kind": "client_execution_required", "task": "client step"},
                "client execution is required",
            )

    def configure_runtime(runtime, llm, client):
        runtime.register_agent("qa", FakeAgent("qa", "qa"))
        runtime.register_agent("task_llm", llm)
        runtime.register_agent("task_rag", client)
        runtime.initialize({
            "enable_multi_agent_orchestration": True,
            "orchestration_policy": {"enabled": True, "require_parallel_benefit": False},
            "session_id": "sess-recovery",
        })
        runtime.initialize_run(
            "run-recovery",
            "complete dependent tasks",
            start_agent="qa",
            initial_context={
                "session_id": "sess-recovery",
                "owner_id": "owner-1",
                "client_id": "client-1",
            },
        )
        dispatcher = AgentTaskDispatcher(
            "run-recovery",
            {"task_llm": llm, "task_rag": client},
            session_id="sess-recovery",
            runtime_context=dict(runtime.state.context),
            private_contexts=runtime.state.private_contexts,
            pending_resumer=runtime._resume_orchestration_task,
        )
        runtime.orchestrator = MultiAgentOrchestrator(
            OrchestrationPolicy(require_parallel_benefit=False),
            planner=lambda req: PlanOutput({"completed": False, "plan": [
                {"task_id": "T1", "description": "upstream", "agent_type": "llm", "dependencies": [], "timeout_seconds": 60, "output_schema": {"type": "object", "required": ["answer"], "properties": {"answer": {"type": "string"}}}},
                {"task_id": "T2", "description": "client", "agent_type": "rag", "dependencies": ["T1"], "timeout_seconds": 60, "output_schema": {"type": "object", "required": ["answer", "upstream"], "properties": {"answer": {"type": "string"}, "upstream": {"type": "object"}}}},
            ]}),
            dispatcher=dispatcher,
            pending_registry=runtime.task_pending_registry,
            session_id="sess-recovery",
        )
        runtime.orchestration_dispatcher = dispatcher
        runtime.orchestration_result_aggregator = TaskResultAggregator(dispatcher.result_loader())

    first_runtime = AgentRuntime(None, max_iterations=3, session_id="sess-recovery")
    first_client = ClientAgent("task_rag", "")
    configure_runtime(first_runtime, FakeAgent("task_llm", {"answer": "upstream-value"}), first_client)
    waiting = asyncio.run(first_runtime.execute("complete dependent tasks", start_agent="qa"))
    assert waiting.status == RuntimeStatus.WAITING_CLIENT
    pending = waiting.context["pending_client_execution"]
    recovery_snapshot = waiting.context["orchestration_resume_snapshot"]

    recovered_runtime = AgentRuntime(None, max_iterations=3, session_id="sess-recovery")
    recovered_client = ClientAgent("task_rag", "")
    configure_runtime(recovered_runtime, FakeAgent("task_llm", "should-not-run"), recovered_client)
    recovered_runtime.state.context["orchestration_resume_snapshot"] = recovery_snapshot
    recovered_runtime.state.context["pending_client_execution"] = pending
    recovered_runtime.state.context["pending_tasks"] = waiting.context["pending_tasks"]
    recovered_runtime.state.status = RuntimeStatus.WAITING_CLIENT

    result = asyncio.run(recovered_runtime.handle_client_result(
        {"value": "client-data"},
        success=True,
        execution_id=pending["execution_id"],
        session_id="sess-recovery",
    ))

    assert result.status == RuntimeStatus.COMPLETED
    assert recovered_client.calls[0][1]["upstream_task_results"]["T1"]["value"] == {"answer": "upstream-value"}
    assert "upstream-value" in str(result.final_result)
    assert recovered_runtime.agents["task_llm"].calls == []


def test_runtime_does_not_fallback_after_planner_agent_allowlist_violation():
    class QA:
        name = "qa"

        def __init__(self):
            self.calls = 0

        async def execute(self, input_data, context, private_context, stream_callback=None):
            self.calls += 1
            return AgentResult(AgentStatus.COMPLETE, "unsafe fallback")

    qa = QA()
    runtime = AgentRuntime(None, max_iterations=3)
    runtime.register_agent("qa", qa)
    runtime.register_agent("task_llm", FakeAgent("task_llm", "llm"))
    runtime.register_agent("task_rag", FakeAgent("task_rag", "rag"))
    runtime.initialize({
        "enable_multi_agent_orchestration": True,
        "orchestration_policy": {"enabled": True, "allow_single_agent_fallback": True},
        "session_id": "sess-denied",
    })
    runtime.initialize_run("run-denied", "goal", start_agent="qa", initial_context={"session_id": "sess-denied"})
    dispatcher = AgentTaskDispatcher(
        "run-denied",
        {"task_llm": runtime.agents["task_llm"], "task_rag": runtime.agents["task_rag"]},
        session_id="sess-denied",
        runtime_context=dict(runtime.state.context),
    )
    runtime.orchestrator = MultiAgentOrchestrator(
        OrchestrationPolicy(),
        planner=lambda req: PlanOutput({"completed": False, "plan": [
            {"task_id": "T1", "description": "allowed", "agent_type": "llm", "dependencies": [], "timeout_seconds": 60, "output_schema": {"type": "string"}},
            {"task_id": "T2", "description": "not allowed", "agent_type": "figma", "dependencies": [], "timeout_seconds": 60, "output_schema": {"type": "string"}},
        ]}),
        dispatcher=dispatcher,
        session_id="sess-denied",
    )
    runtime.orchestration_dispatcher = dispatcher
    runtime.orchestration_result_aggregator = TaskResultAggregator(dispatcher.result_loader())

    state = asyncio.run(runtime.execute("goal", start_agent="qa"))

    assert state.status == RuntimeStatus.FAILED
    assert state.error_message == "orchestration_plan_authorization_failed"
    assert qa.calls == 0


def test_runtime_handles_human_and_client_pending_tasks_in_one_run():
    class HumanAgent(FakeAgent):
        async def execute(self, input_data, context, private_context, stream_callback=None):
            if context.get("human_decision", {}).get("approved"):
                return AgentResult(AgentStatus.SUCCESS, "human-approved")
            return AgentResult(
                AgentStatus.NEEDS_HUMAN,
                {"kind": "tool_approval", "task": "human approval"},
                "approval required",
            )

    class ClientAgent(FakeAgent):
        async def execute(self, input_data, context, private_context, stream_callback=None):
            if context.get("last_client_execution"):
                return AgentResult(AgentStatus.SUCCESS, "client-completed")
            return AgentResult(
                AgentStatus.NEEDS_CLIENT_EXECUTION,
                {"kind": "client_execution_required", "task": "client action"},
                "client execution required",
            )

    runtime = AgentRuntime(None, max_iterations=3, session_id="sess-mixed-pending")
    runtime.register_agent("qa", FakeAgent("qa", "qa"))
    runtime.register_agent("task_llm", HumanAgent("task_llm", ""))
    runtime.register_agent("task_rag", ClientAgent("task_rag", ""))
    runtime.initialize({
        "enable_multi_agent_orchestration": True,
        "orchestration_policy": {"enabled": True, "require_parallel_benefit": True},
        "session_id": "sess-mixed-pending",
    })
    runtime.initialize_run(
        "run-mixed-pending",
        "perform two independent tasks",
        start_agent="qa",
        initial_context={
            "session_id": "sess-mixed-pending",
            "owner_id": "owner-1",
            "client_id": "client-1",
        },
    )
    dispatcher = AgentTaskDispatcher(
        "run-mixed-pending",
        {"task_llm": runtime.agents["task_llm"], "task_rag": runtime.agents["task_rag"]},
        session_id="sess-mixed-pending",
        runtime_context=dict(runtime.state.context),
        private_contexts=runtime.state.private_contexts,
    )
    runtime.orchestrator = MultiAgentOrchestrator(
        OrchestrationPolicy(),
        planner=lambda req: PlanOutput({"completed": False, "plan": [
            {"task_id": "T1", "description": "human", "agent_type": "llm", "dependencies": [], "timeout_seconds": 60, "output_schema": {"type": "string"}},
            {"task_id": "T2", "description": "client", "agent_type": "rag", "dependencies": [], "timeout_seconds": 60, "output_schema": {"type": "string"}},
        ]}),
        dispatcher=dispatcher,
        pending_registry=runtime.task_pending_registry,
        session_id="sess-mixed-pending",
    )
    runtime.orchestration_dispatcher = dispatcher
    runtime.orchestration_result_aggregator = TaskResultAggregator(dispatcher.result_loader())

    waiting = asyncio.run(runtime.execute("perform two independent tasks", start_agent="qa"))
    assert waiting.status == RuntimeStatus.WAITING_HUMAN
    assert len(waiting.context["pending_tasks"]) == 2
    human = waiting.context["pending_human_tool"]
    client = waiting.context["pending_client_execution"]

    after_human = asyncio.run(runtime.handle_decision(True, "approved", pending_id=human["pending_id"]))
    assert after_human.status == RuntimeStatus.WAITING_CLIENT
    assert len(after_human.context["pending_tasks"]) == 1
    assert after_human.context["pending_tasks"][0]["pending_id"] == client["pending_id"]

    completed = asyncio.run(runtime.handle_client_result(
        {"result": "done"},
        success=True,
        execution_id=client["execution_id"],
        session_id="sess-mixed-pending",
    ))

    assert completed.status == RuntimeStatus.COMPLETED
    assert "human-approved" in completed.final_result
    assert "client-completed" in completed.final_result


def test_runtime_verifies_only_task_outputs_marked_for_verification():
    class Verifier:
        name = "verification"

        def __init__(self):
            self.calls = []

        async def execute(self, input_data, context, private_context, stream_callback=None):
            self.calls.append((input_data, context))
            assert context["completed_task_results"] == {
                "T1": "llm-answer",
                "T2": "rag-answer",
            }
            return AgentResult(AgentStatus.SUCCESS, f"{input_data} [verified]")

    runtime = AgentRuntime(None, max_iterations=3)
    runtime.register_agent("qa", FakeAgent("qa", "qa"))
    runtime.register_agent("task_llm", FakeAgent("task_llm", "llm-answer"))
    runtime.register_agent("task_rag", FakeAgent("task_rag", "rag-answer"))
    verifier = Verifier()
    runtime.register_agent("verification", verifier)
    runtime.initialize({
        "enable_multi_agent_orchestration": True,
        "orchestration_policy": {"enabled": True, "require_parallel_benefit": True},
        "session_id": "sess-verify",
    })
    runtime.initialize_run("run-verify", "compare two sources", start_agent="qa", initial_context={"session_id": "sess-verify"})
    dispatcher = AgentTaskDispatcher(
        "run-verify",
        {"task_llm": runtime.agents["task_llm"], "task_rag": runtime.agents["task_rag"]},
        session_id="sess-verify",
        runtime_context=dict(runtime.state.context),
    )
    runtime.orchestrator = MultiAgentOrchestrator(
        OrchestrationPolicy(),
        planner=lambda req: PlanOutput({"completed": False, "plan": [
            {"task_id": "T1", "description": "llm", "agent_type": "llm", "dependencies": [], "timeout_seconds": 60, "output_schema": {"type": "string"}, "verify_output": True},
            {"task_id": "T2", "description": "rag", "agent_type": "rag", "dependencies": [], "timeout_seconds": 60, "output_schema": {"type": "string"}},
        ]}),
        dispatcher=dispatcher,
        session_id="sess-verify",
    )
    runtime.orchestration_dispatcher = dispatcher
    runtime.orchestration_result_aggregator = TaskResultAggregator(dispatcher.result_loader())

    state = asyncio.run(runtime.execute("compare two sources", start_agent="qa"))

    assert state.status == RuntimeStatus.COMPLETED
    assert len(verifier.calls) == 1
    assert state.final_result.endswith("[verified]")


def test_runtime_fails_closed_when_required_verification_is_unavailable():
    runtime = AgentRuntime(None, max_iterations=3)
    runtime.register_agent("qa", FakeAgent("qa", "qa"))
    runtime.register_agent("task_llm", FakeAgent("task_llm", "llm-answer"))
    runtime.register_agent("task_rag", FakeAgent("task_rag", "rag-answer"))
    runtime.initialize({
        "enable_multi_agent_orchestration": True,
        "orchestration_policy": {"enabled": True, "require_parallel_benefit": True},
        "session_id": "sess-verify-missing",
    })
    runtime.initialize_run("run-verify-missing", "compare two sources", start_agent="qa", initial_context={"session_id": "sess-verify-missing"})
    dispatcher = AgentTaskDispatcher(
        "run-verify-missing",
        {"task_llm": runtime.agents["task_llm"], "task_rag": runtime.agents["task_rag"]},
        session_id="sess-verify-missing",
        runtime_context=dict(runtime.state.context),
    )
    runtime.orchestrator = MultiAgentOrchestrator(
        OrchestrationPolicy(),
        planner=lambda req: PlanOutput({"completed": False, "plan": [
            {"task_id": "T1", "description": "llm", "agent_type": "llm", "dependencies": [], "timeout_seconds": 60, "output_schema": {"type": "string"}, "verify_output": True},
            {"task_id": "T2", "description": "rag", "agent_type": "rag", "dependencies": [], "timeout_seconds": 60, "output_schema": {"type": "string"}},
        ]}),
        dispatcher=dispatcher,
        session_id="sess-verify-missing",
    )
    runtime.orchestration_dispatcher = dispatcher
    runtime.orchestration_result_aggregator = TaskResultAggregator(dispatcher.result_loader())

    state = asyncio.run(runtime.execute("compare two sources", start_agent="qa"))

    assert state.status == RuntimeStatus.FAILED
    assert state.error_message == "orchestration_error:RuntimeError"
    assert runtime.orchestrator.phase.value == "fail"
