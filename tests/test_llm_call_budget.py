import asyncio

import pytest

from application.runtime.llm_budget import LLMBudgetExceededError, LLMCallBudget


class TokenCounter:
    def count_messages(self, messages, model_id=None):
        return 5

    def count_text(self, value, model_id=None):
        return 4


def make_budget(**overrides):
    values = {
        "max_requests": 10,
        "max_total_tokens": 100,
        "max_concurrency": 2,
        "max_output_tokens": 10,
        "timeout_seconds": 2,
        "allowed_model_ids": ["model"],
    }
    values.update(overrides)
    return LLMCallBudget(TokenCounter(), **values)


def test_llm_request_budget_counts_failed_provider_calls():
    async def run():
        budget = make_budget(max_requests=1)

        async def disconnected():
            raise ConnectionError("provider disconnected")

        with pytest.raises(ConnectionError):
            await budget.execute([{"role": "user", "content": "prompt"}], disconnected, "model")

        snapshot = budget.snapshot()
        assert snapshot["requests"] == 1
        assert snapshot["used_tokens"] == 0
        assert snapshot["reserved_tokens"] == 0

        async def invoke():
            return "reply"

        with pytest.raises(LLMBudgetExceededError, match="request budget exhausted"):
            await budget.execute([{"role": "user", "content": "prompt"}], invoke, "model")

    asyncio.run(run())


def test_llm_token_budget_is_shared_across_successful_calls():
    async def run():
        budget = make_budget(max_total_tokens=20)

        async def invoke():
            return "reply"

        await budget.execute([{"role": "user", "content": "prompt"}], invoke, "model")

        with pytest.raises(LLMBudgetExceededError, match="token budget exhausted"):
            await budget.execute([{"role": "user", "content": "prompt"}], invoke, "model")

        assert budget.snapshot()["used_tokens"] == 9
        assert budget.snapshot()["requests"] == 1

    asyncio.run(run())


def test_llm_cost_budget_requires_pricing_and_reserves_before_provider_call():
    async def run():
        budget = make_budget(max_cost=0.01, cost_per_1k_tokens={"model": 1.0})
        calls = []

        async def invoke():
            calls.append(True)
            return "reply"

        with pytest.raises(LLMBudgetExceededError, match="cost budget exhausted"):
            await budget.execute([{"role": "user", "content": "prompt"}], invoke, "model")

        assert calls == []
        assert budget.snapshot()["requests"] == 0

        unpriced = make_budget(max_cost=1.0)
        with pytest.raises(LLMBudgetExceededError, match="pricing is required"):
            await unpriced.execute([{"role": "user", "content": "prompt"}], invoke, "model")

    asyncio.run(run())


def test_llm_budget_rejects_models_outside_the_run_allowlist():
    async def run():
        budget = make_budget()

        async def invoke():
            return "reply"

        with pytest.raises(ValueError, match="not allowed"):
            await budget.execute([{"role": "user", "content": "prompt"}], invoke, "other-model")

        assert budget.snapshot()["requests"] == 0

    asyncio.run(run())
