import asyncio

import pytest

from application.runtime.llm_budget import LLMBudgetExceededError, LLMCallBudget
from application.runtime.quota_ledger import (
    InMemoryQuotaLedger,
    QuotaLimits,
    QuotaScope,
    RedisQuotaLedger,
    build_quota_scopes,
)
from application.runtime.tool_call_budget import ToolCallBudget


class FixedTokenCounter:
    def count_messages(self, messages, model_id=None):
        return 5

    def count_text(self, value, model_id=None):
        return 5


def test_scoped_quota_reservation_is_atomic_across_user_and_session():
    ledger = InMemoryQuotaLedger(60)
    first_user = QuotaScope("user", "user-1", QuotaLimits(requests=1))
    second_user = QuotaScope("user", "user-2", QuotaLimits(requests=1))
    session = QuotaScope("session", "session-1", QuotaLimits(requests=1))

    assert ledger.reserve((first_user, session), {"requests": 1}) is not None
    assert ledger.reserve((second_user, session), {"requests": 1}) is None
    assert ledger.snapshot("user", "user-2") == {}
    assert ledger.snapshot("session", "session-1")["requests"] == 1


def test_scoped_quota_settlement_releases_unused_reservations():
    ledger = InMemoryQuotaLedger(60)
    scope = QuotaScope(
        "user",
        "user-1",
        QuotaLimits(requests=2, tokens=20, cost=0.02),
    )
    reservation = ledger.reserve(
        (scope,),
        {"requests": 1, "tokens": 15, "cost": 0.015},
    )

    ledger.settle(
        reservation,
        {"requests": 1, "tokens": 10, "cost": 0.01},
    )

    usage = ledger.snapshot("user", "user-1")
    assert usage["requests"] == 1
    assert usage["tokens"] == 10
    assert usage["cost"] == pytest.approx(0.01)


def test_llm_budget_enforces_and_settles_user_and_session_quotas():
    ledger = InMemoryQuotaLedger(60)
    scopes = (
        QuotaScope("user", "user-1", QuotaLimits(requests=1, tokens=20, cost=0.02)),
        QuotaScope("session", "session-1", QuotaLimits(requests=1, tokens=20, cost=0.02)),
    )
    budget = LLMCallBudget(
        FixedTokenCounter(),
        max_requests=4,
        max_total_tokens=100,
        max_concurrency=1,
        max_output_tokens=10,
        cost_per_1k_tokens={"model": 1.0},
        quota_ledger=ledger,
    )
    budget.set_quota_scopes(scopes)

    async def invoke():
        return "12345"

    async def run():
        await budget.execute([{"role": "user", "content": "hello"}], invoke, "model")
        with pytest.raises(LLMBudgetExceededError, match="quota exhausted"):
            await budget.execute([{"role": "user", "content": "hello"}], invoke, "model")

    asyncio.run(run())

    user_usage = ledger.snapshot("user", "user-1")
    session_usage = ledger.snapshot("session", "session-1")
    assert user_usage["requests"] == 1
    assert user_usage["tokens"] == 10
    assert user_usage["cost"] == pytest.approx(0.01)
    assert session_usage == user_usage


def test_failed_llm_request_charges_prompt_tokens_and_releases_output_reservation():
    ledger = InMemoryQuotaLedger(60)
    scope = QuotaScope("user", "user-1", QuotaLimits(requests=2, tokens=20, cost=0.02))
    budget = LLMCallBudget(
        FixedTokenCounter(),
        max_requests=4,
        max_total_tokens=100,
        max_concurrency=1,
        max_output_tokens=10,
        cost_per_1k_tokens={"model": 1.0},
        quota_ledger=ledger,
    )
    budget.set_quota_scopes((scope,))

    async def invoke():
        raise RuntimeError("provider unavailable")

    async def run():
        with pytest.raises(RuntimeError, match="provider unavailable"):
            await budget.execute([{"role": "user", "content": "hello"}], invoke, "model")

    asyncio.run(run())

    usage = ledger.snapshot("user", "user-1")
    assert usage["requests"] == 1
    assert usage["tokens"] == 5
    assert usage["cost"] == pytest.approx(0.005)


def test_tool_call_budget_enforces_user_and_session_quotas():
    ledger = InMemoryQuotaLedger(60)
    scopes = (
        QuotaScope("user", "user-1", QuotaLimits(tool_calls=1)),
        QuotaScope("session", "session-1", QuotaLimits(tool_calls=1)),
    )
    budget = ToolCallBudget(max_calls=10, quota_ledger=ledger)
    budget.set_quota_scopes(scopes)

    assert budget.reserve() is True
    assert budget.reserve() is False
    assert budget.used == 1
    assert ledger.snapshot("user", "user-1")["tool_calls"] == 1
    assert ledger.snapshot("session", "session-1")["tool_calls"] == 1


def test_quota_scope_builder_reads_user_and_session_limits(monkeypatch):
    monkeypatch.setenv("MAX_LLM_REQUESTS_PER_USER", "8")
    monkeypatch.setenv("MAX_LLM_COST_USD_PER_SESSION", "0.25")
    scopes = build_quota_scopes("owner-1", "session-1")

    assert len(scopes) == 2
    assert scopes[0].scope_type == "user"
    assert scopes[0].limits.requests == 8
    assert scopes[1].scope_type == "session"
    assert scopes[1].limits.cost == 0.25


def test_redis_quota_ledger_uses_atomic_multi_scope_scripts_and_hashed_subjects():
    class RedisStub:
        def __init__(self):
            self.calls = []

        def eval(self, script, key_count, *values):
            self.calls.append((script, key_count, values))
            return 0

    redis = RedisStub()
    ledger = RedisQuotaLedger(redis, window_seconds=60, key_prefix="test:")
    scopes = (
        QuotaScope("user", "private-user-id", QuotaLimits(requests=2)),
        QuotaScope("session", "private-session-id", QuotaLimits(requests=1)),
    )

    reservation = ledger.reserve(scopes, {"requests": 1})
    ledger.settle(reservation, {"requests": 1})

    assert len(redis.calls) == 2
    assert redis.calls[0][1] == 2
    assert "private-user-id" not in redis.calls[0][2][0]
    assert "private-session-id" not in redis.calls[0][2][1]
    assert "HINCRBYFLOAT" in redis.calls[0][0]
    assert "HINCRBYFLOAT" in redis.calls[1][0]



def test_scoped_cost_quota_fails_closed_without_model_pricing():
    ledger = InMemoryQuotaLedger(60)
    scope = QuotaScope("user", "user-1", QuotaLimits(cost=0.1))
    budget = LLMCallBudget(
        FixedTokenCounter(),
        max_requests=4,
        max_total_tokens=100,
        max_concurrency=1,
        max_output_tokens=10,
        quota_ledger=ledger,
    )
    budget.set_quota_scopes((scope,))
    invoked = False

    async def invoke():
        nonlocal invoked
        invoked = True
        return "12345"

    async def run():
        with pytest.raises(LLMBudgetExceededError, match="requires model token pricing"):
            await budget.execute([{"role": "user", "content": "hello"}], invoke, "unpriced-model")

    asyncio.run(run())

    assert invoked is False
    assert ledger.snapshot("user", "user-1") == {}



def test_quota_settlement_rejects_usage_above_reservation_without_mutating_usage():
    ledger = InMemoryQuotaLedger(60)
    scope = QuotaScope("user", "user-overrun", QuotaLimits(tokens=20))
    reservation = ledger.reserve((scope,), {"tokens": 10})

    with pytest.raises(ValueError, match="exceeds its reservation"):
        ledger.settle(reservation, {"tokens": 11})

    assert ledger.snapshot("user", "user-overrun")["tokens"] == 10


def test_quota_reservation_is_atomic_under_concurrent_threads():
    import threading

    ledger = InMemoryQuotaLedger(60)
    scope = QuotaScope("user", "user-concurrent", QuotaLimits(requests=1))
    barrier = threading.Barrier(8)
    results = []

    def reserve():
        barrier.wait()
        results.append(ledger.reserve((scope,), {"requests": 1}) is not None)

    threads = [threading.Thread(target=reserve) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert sum(results) == 1
    assert ledger.snapshot("user", "user-concurrent")["requests"] == 1



def test_user_and_session_quotas_are_shared_across_independent_run_budgets():
    ledger = InMemoryQuotaLedger(60)
    scopes = (
        QuotaScope("user", "shared-user", QuotaLimits(requests=2, tokens=30, tool_calls=2)),
        QuotaScope("session", "shared-session", QuotaLimits(requests=2, tokens=30, tool_calls=2)),
    )
    first_llm = LLMCallBudget(
        FixedTokenCounter(),
        max_requests=4,
        max_total_tokens=100,
        max_concurrency=1,
        max_output_tokens=10,
        quota_ledger=ledger,
    )
    second_llm = LLMCallBudget(
        FixedTokenCounter(),
        max_requests=4,
        max_total_tokens=100,
        max_concurrency=1,
        max_output_tokens=10,
        quota_ledger=ledger,
    )
    first_tool = ToolCallBudget(10, quota_ledger=ledger)
    second_tool = ToolCallBudget(10, quota_ledger=ledger)
    for budget in (first_llm, second_llm, first_tool, second_tool):
        budget.set_quota_scopes(scopes)

    async def invoke():
        return "12345"

    async def run():
        await first_llm.execute([{"role": "user", "content": "hello"}], invoke, "model")
        await second_llm.execute([{"role": "user", "content": "hello"}], invoke, "model")

    asyncio.run(run())

    assert first_tool.reserve() is True
    assert second_tool.reserve() is True
    assert first_tool.reserve() is False
    assert second_tool.reserve() is False
    assert ledger.snapshot("user", "shared-user")["requests"] == 2
    assert ledger.snapshot("user", "shared-user")["tokens"] == 20
    assert ledger.snapshot("user", "shared-user")["tool_calls"] == 2
    assert ledger.snapshot("session", "shared-session") == ledger.snapshot("user", "shared-user")


def test_concurrent_runs_cannot_overbook_shared_user_request_quota():
    ledger = InMemoryQuotaLedger(60)
    scope = QuotaScope("user", "concurrent-user", QuotaLimits(requests=1, tokens=20))
    budgets = [
        LLMCallBudget(
            FixedTokenCounter(),
            max_requests=4,
            max_total_tokens=100,
            max_concurrency=1,
            max_output_tokens=10,
            quota_ledger=ledger,
        )
        for _ in range(12)
    ]
    for budget in budgets:
        budget.set_quota_scopes((scope,))

    async def invoke():
        await asyncio.sleep(0.001)
        return "12345"

    async def execute(budget):
        try:
            await budget.execute([{"role": "user", "content": "hello"}], invoke, "model")
            return True
        except LLMBudgetExceededError:
            return False

    async def run():
        return await asyncio.gather(*(execute(budget) for budget in budgets))

    results = asyncio.run(run())

    assert sum(results) == 1
    assert ledger.snapshot("user", "concurrent-user")["requests"] == 1


def test_redis_quota_ledger_shares_limits_across_independent_instances():
    class SharedRedis:
        def __init__(self):
            self.hashes = {}

        def eval(self, script, key_count, *values):
            keys = values[:key_count]
            args = values[key_count:]
            if "local base = (i - 1) * 9" in script:
                for index, key in enumerate(keys):
                    base = index * 9
                    current = self.hashes.setdefault(key, {})
                    for metric_index, metric in enumerate(("requests", "tokens", "cost", "tool_calls")):
                        amount = float(args[base + metric_index])
                        limit = float(args[base + metric_index + 4])
                        if limit > 0 and current.get(metric, 0) + amount > limit:
                            return index + 1
                for index, key in enumerate(keys):
                    base = index * 9
                    current = self.hashes.setdefault(key, {})
                    for metric_index, metric in enumerate(("requests", "tokens", "cost", "tool_calls")):
                        current[metric] = current.get(metric, 0) + float(args[base + metric_index])
                return 0
            for index, key in enumerate(keys):
                base = index * 5
                current = self.hashes.setdefault(key, {})
                for metric_index, metric in enumerate(("requests", "tokens", "cost", "tool_calls")):
                    current[metric] = max(0, current.get(metric, 0) + float(args[base + metric_index]))
            return 1

    redis = SharedRedis()
    first = RedisQuotaLedger(redis, window_seconds=60)
    second = RedisQuotaLedger(redis, window_seconds=60)
    scope = QuotaScope("user", "shared-owner", QuotaLimits(requests=1, tokens=20))

    first_reservation = first.reserve((scope,), {"requests": 1, "tokens": 5})
    second_reservation = second.reserve((scope,), {"requests": 1, "tokens": 5})

    assert first_reservation is not None
    assert second_reservation is None
    first.settle(first_reservation, {"requests": 1, "tokens": 3})
    next_reservation = second.reserve((scope,), {"requests": 0, "tokens": 2})

    assert next_reservation is not None
