import asyncio

import pytest

from application.runtime.llm_budget import LLMBudgetExceededError, LLMCallBudget
from application.runtime.llm_model_router import LLMModelRouter


class Counter:
    def count_messages(self, messages, model_id=None):
        return sum(len(item["content"]) for item in messages)

    def count_text(self, value, model_id=None):
        return len(value)


def test_budget_enforces_request_and_token_limits():
    budget = LLMCallBudget(Counter(), max_requests=1, max_total_tokens=20, max_output_tokens=5)
    messages = [{"role": "user", "content": "hello"}]

    result = asyncio.run(budget.execute(messages, lambda: _value("answer"), "model-a"))

    assert result == "answer"
    assert budget.snapshot()["used_tokens"] == 11
    with pytest.raises(LLMBudgetExceededError, match="request budget"):
        asyncio.run(budget.execute(messages, lambda: _value("answer"), "model-a"))


def test_budget_reserves_output_tokens_before_concurrent_calls():
    budget = LLMCallBudget(Counter(), max_total_tokens=15, max_output_tokens=10)
    messages = [{"role": "user", "content": "hello"}]

    async def run():
        await budget.execute(messages, lambda: _value("a"), "model-a")
        with pytest.raises(LLMBudgetExceededError, match="token budget"):
            await budget.execute(messages, lambda: _value("b"), "model-a")

    asyncio.run(run())


def test_budget_enforces_model_allowlist_and_timeout():
    budget = LLMCallBudget(Counter(), allowed_model_ids=["model-a"], timeout_seconds=0.01)
    messages = [{"role": "user", "content": "hello"}]

    with pytest.raises(LLMBudgetExceededError, match="allowlist"):
        asyncio.run(budget.execute(messages, lambda: _value("answer"), "model-b"))
    with pytest.raises(TimeoutError):
        asyncio.run(budget.execute(messages, _slow_value, "model-a"))

    assert budget.snapshot()["metrics"][-1].error_type == "TimeoutError"


def test_budget_records_failure_without_prompt_content():
    budget = LLMCallBudget(Counter())
    messages = [{"role": "user", "content": "private prompt"}]

    async def fail():
        raise RuntimeError("provider unavailable")

    with pytest.raises(RuntimeError):
        asyncio.run(budget.execute(messages, fail, "model-a"))

    snapshot = budget.snapshot()
    assert snapshot["requests"] == 1
    assert snapshot["metrics"][0].status == "failed"
    assert snapshot["metrics"][0].error_type == "RuntimeError"
    assert not hasattr(snapshot["metrics"][0], "prompt")


def test_budget_applies_concurrency_limit():
    budget = LLMCallBudget(Counter(), max_concurrency=1)
    active = 0
    peak = 0

    async def invoke():
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.01)
        active -= 1
        return "ok"

    async def run():
        messages = [{"role": "user", "content": "x"}]
        await asyncio.gather(
            budget.execute(messages, invoke, "model-a"),
            budget.execute(messages, invoke, "model-a"),
        )

    asyncio.run(run())

    assert peak == 1


def test_cost_budget_requires_provider_pricing_and_is_enforced():
    budget = LLMCallBudget(Counter(), max_cost=0.001, cost_per_1k_tokens={"model-a": 0.1})
    messages = [{"role": "user", "content": "hello"}]

    with pytest.raises(LLMBudgetExceededError, match="cost budget"):
        asyncio.run(budget.execute(messages, lambda: _value("answer"), "model-a"))


def test_model_router_only_resolves_registered_models():
    router = LLMModelRouter({"model-a": object(), "model-b": object()}, "model-a")

    assert router.resolve_id() == "model-a"
    assert router.resolve_id("model-b") == "model-b"
    with pytest.raises(ValueError, match="allowlist"):
        router.resolve("model-c")


async def _value(value):
    return value


async def _slow_value():
    await asyncio.sleep(0.05)
    return "late"



def test_budget_reports_cost_when_pricing_is_known_without_a_cost_cap():
    budget = LLMCallBudget(
        Counter(),
        cost_per_1k_tokens={"model-a": 0.1},
    )

    asyncio.run(budget.execute(
        [{"role": "user", "content": "hello"}],
        lambda: _value("answer"),
        "model-a",
    ))

    assert budget.snapshot()["estimated_cost"] > 0


def test_base_agent_uses_task_selected_allowlisted_model_and_budget():
    from clients.agents.agent_base import BaseAgent
    from clients.agents.agent_base import AgentResult, AgentStatus

    class Model:
        def __init__(self, value):
            self.value = value
            self.calls = 0

        async def chat_at_once(self, messages, **kwargs):
            self.calls += 1
            return self.value

        def extract_after_think(self, value):
            return value

        def extract_thought(self, value):
            return ""

    class Agent(BaseAgent):
        async def execute(self, input_data, context, private_context, stream_callback=None):
            return AgentResult(AgentStatus.SUCCESS, None)

    first = Model("first")
    second = Model("second")
    router = LLMModelRouter({"first": first, "second": second}, "first")
    budget = LLMCallBudget(Counter(), allowed_model_ids=router.allowed_model_ids)
    agent = Agent(first)
    agent.model_router = router
    agent.llm_budget = budget

    result = asyncio.run(agent._call_llm(
        [{"role": "user", "content": "hello"}],
        model_id="second",
    ))

    assert result["response"] == "second"
    assert first.calls == 0
    assert second.calls == 1


def test_runtime_factory_llm_quota_environment_is_bounded(monkeypatch):
    from clients.agents.runtime_factory import RuntimeFactory

    monkeypatch.setenv("MAX_LLM_REQUESTS_PER_RUN", "0")
    monkeypatch.setenv("MAX_LLM_TOKENS_PER_RUN", "9999999")
    monkeypatch.setenv("MAX_LLM_CONCURRENCY_PER_RUN", "8")
    monkeypatch.setenv("LLM_CALL_TIMEOUT_SECONDS", "9999")

    assert RuntimeFactory._bounded_env_int("MAX_LLM_REQUESTS_PER_RUN", 40, 1000) == 1
    assert RuntimeFactory._bounded_env_int("MAX_LLM_TOKENS_PER_RUN", 32768, 131072) == 131072
    assert RuntimeFactory._bounded_env_int("MAX_LLM_CONCURRENCY_PER_RUN", 4, 64) == 8
    assert RuntimeFactory._bounded_env_float("LLM_CALL_TIMEOUT_SECONDS", 120.0, 600.0) == 120.0


def test_global_llm_limiter_reports_queue_wait_and_releases_capacity():
    from application.runtime.llm_budget import AsyncGlobalLimiter

    limiter = AsyncGlobalLimiter(1)
    waits = []
    first_entered = asyncio.Event()
    release_first = asyncio.Event()

    first_budget = LLMCallBudget(Counter(), global_limiter=limiter)
    second_budget = LLMCallBudget(
        Counter(),
        global_limiter=limiter,
        wait_sink=lambda reason_code, event_type="llm_waiting", wait_ms=None: waits.append((reason_code, event_type, wait_ms)),
    )

    async def first_invoke():
        first_entered.set()
        await release_first.wait()
        return "first"

    async def run():
        first = asyncio.create_task(first_budget.execute(
            [{"role": "user", "content": "a"}],
            first_invoke,
            "model-a",
        ))
        await first_entered.wait()
        second = asyncio.create_task(second_budget.execute(
            [{"role": "user", "content": "b"}],
            lambda: _value("second"),
            "model-a",
        ))
        await asyncio.sleep(0.03)
        release_first.set()
        await asyncio.gather(first, second)

    asyncio.run(run())

    assert waits[0][:2] == ("global_llm_concurrency", "llm_waiting")
    assert waits[1][:2] == ("global_llm_concurrency", "llm_wait_completed")
    assert waits[1][2] > 0
    assert first_budget.snapshot()["active_calls"] == 0
    assert second_budget.snapshot()["active_calls"] == 0


def test_global_llm_concurrency_configuration_is_bounded(monkeypatch):
    from application.runtime.llm_budget import _global_llm_concurrency

    monkeypatch.delenv("MAX_LLM_CONCURRENCY_GLOBAL", raising=False)
    assert _global_llm_concurrency() == 2

    monkeypatch.setenv("MAX_LLM_CONCURRENCY_GLOBAL", "0")
    assert _global_llm_concurrency() == 1

    monkeypatch.setenv("MAX_LLM_CONCURRENCY_GLOBAL", "999")
    assert _global_llm_concurrency() == 256

    monkeypatch.setenv("MAX_LLM_CONCURRENCY_GLOBAL", "invalid")
    assert _global_llm_concurrency() == 2
