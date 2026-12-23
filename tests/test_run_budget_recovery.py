import pytest

from application.runtime.llm_budget import LLMCallBudget
from application.runtime.tool_call_budget import ToolCallBudget


class TokenCounter:
    def count_messages(self, messages, model_id=None):
        return 5

    def count_text(self, value, model_id=None):
        return 4


def make_llm_budget(max_requests=10):
    return LLMCallBudget(
        TokenCounter(),
        max_requests=max_requests,
        max_total_tokens=1000,
        max_concurrency=2,
        max_output_tokens=10,
        timeout_seconds=2,
    )


def test_tool_call_budget_restores_usage_and_rejects_policy_mismatch():
    source = ToolCallBudget(10)
    assert source.reserve(3)

    recovered = ToolCallBudget(10)
    recovered.restore(source.snapshot())

    assert recovered.used == 3
    assert recovered.remaining == 7

    with pytest.raises(ValueError, match="limit does not match"):
        ToolCallBudget(5).restore(source.snapshot())


def test_llm_call_budget_restores_usage_and_rejects_policy_mismatch():
    async def run():
        source = make_llm_budget()

        async def invoke():
            return "reply"

        await source.execute([{"role": "user", "content": "prompt"}], invoke, "model")
        snapshot = source.snapshot()

        recovered = make_llm_budget()
        recovered.restore(snapshot)

        assert recovered.snapshot()["requests"] == 1
        assert recovered.snapshot()["used_tokens"] == 9

        with pytest.raises(ValueError, match="limit does not match"):
            make_llm_budget(5).restore(snapshot)

    import asyncio
    asyncio.run(run())
