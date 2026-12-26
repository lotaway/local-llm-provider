import asyncio
import math
import logging
import os
import time
import threading
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Callable


logger = logging.getLogger(__name__)


class LLMBudgetExceededError(RuntimeError):
    pass


class AsyncGlobalLimiter:
    def __init__(self, max_concurrency=2):
        if isinstance(max_concurrency, bool) or not isinstance(max_concurrency, int) or max_concurrency < 1:
            raise ValueError("global concurrency must be a positive integer")
        self._semaphore = threading.BoundedSemaphore(max_concurrency)

    async def acquire_with_wait(self, on_wait=None):
        waiting_since = None
        while not self._semaphore.acquire(blocking=False):
            if waiting_since is None:
                waiting_since = time.perf_counter()
                if callable(on_wait):
                    result = on_wait()
                    if asyncio.iscoroutine(result):
                        await result
            await asyncio.sleep(0.01)
        return (time.perf_counter() - waiting_since) * 1000 if waiting_since is not None else 0.0

    def release_acquired(self):
        self._semaphore.release()

    @asynccontextmanager
    async def hold(self, on_wait=None, on_acquired=None):
        wait_ms = await self.acquire_with_wait(on_wait)
        try:
            if wait_ms > 0 and callable(on_acquired):
                result = on_acquired(wait_ms)
                if asyncio.iscoroutine(result):
                    await result
            yield self
        finally:
            self.release_acquired()

    async def __aenter__(self):
        await self.acquire_with_wait()
        return self

    async def __aexit__(self, exc_type, exc_value, traceback):
        self.release_acquired()


def _global_llm_concurrency() -> int:
    try:
        value = int(os.getenv("MAX_LLM_CONCURRENCY_GLOBAL", "2"))
    except (TypeError, ValueError):
        value = 2
    return min(max(value, 1), 256)


def _global_limiter(scope: str, limit: int):
    backend = os.getenv("GLOBAL_CONCURRENCY_BACKEND", "memory").strip().lower()
    if backend == "redis":
        from application.runtime.distributed_semaphore import get_redis_global_limiter
        return get_redis_global_limiter(scope, limit)
    if backend != "memory":
        raise RuntimeError("GLOBAL_CONCURRENCY_BACKEND must be memory or redis")
    return AsyncGlobalLimiter(limit)


GLOBAL_LLM_LIMITER = _global_limiter("llm", _global_llm_concurrency())


@dataclass(frozen=True, slots=True)
class LLMCallMetric:
    model_id: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    duration_ms: float
    status: str
    error_type: str | None
    estimated_cost: float | None
    run_id: str | None
    task_id: str | None
    session_id: str | None
    agent_name: str | None


class AdaptiveTokenCounter:
    def __init__(self, model_router):
        self._router = model_router
        self._counters = {}

    def count_messages(self, messages, model_id=None):
        try:
            return self._counter(model_id).count_messages(messages)
        except Exception:
            return sum(len(str(item.get("content") or "")) + 4 for item in messages)

    def count_text(self, value, model_id=None):
        try:
            return self._counter(model_id).count_text(value)
        except Exception:
            return len(value)

    def _counter(self, model_id):
        from application.conversation.token_counter import ModelTokenCounter
        selected = self._router.resolve_id(model_id)
        if selected not in self._counters:
            self._counters[selected] = ModelTokenCounter(self._router.resolve(selected))
        return self._counters[selected]


class LLMCallBudget:
    def __init__(
        self,
        token_counter,
        max_requests=40,
        max_total_tokens=32768,
        max_concurrency=4,
        max_output_tokens=2048,
        timeout_seconds=120,
        allowed_model_ids=(),
        max_cost=None,
        cost_per_1k_tokens=None,
        global_limiter=GLOBAL_LLM_LIMITER,
        metric_sink=None,
        quota_ledger=None,
        wait_sink=None,
    ):
        self._validate_limits(max_requests, max_total_tokens, max_concurrency, max_output_tokens, timeout_seconds)
        self._validate_cost(max_cost, cost_per_1k_tokens)
        self._counter = token_counter
        self._global_limiter = global_limiter
        self._metric_sink = metric_sink
        self._quota_ledger = quota_ledger
        self._wait_sink = wait_sink
        self._quota_scopes = ()
        self.max_output_tokens = max_output_tokens
        self._max_requests = max_requests
        self._max_total_tokens = max_total_tokens
        self._timeout_seconds = timeout_seconds
        self._allowed_models = frozenset(allowed_model_ids)
        self._max_cost = max_cost
        self._cost_per_1k = cost_per_1k_tokens
        self._lock = asyncio.Lock()
        self._semaphore = asyncio.Semaphore(max_concurrency)
        self.reset()

    def reset(self):
        if getattr(self, "_active_calls", 0):
            raise RuntimeError("Cannot reset an active LLM budget")
        self._requests = 0
        self._used_tokens = 0
        self._reserved_tokens = 0
        self._estimated_cost = 0.0
        self._reserved_cost = 0.0
        self._active_calls = 0
        self._metrics = []
        self._unpriced_calls = 0

    def snapshot(self):
        return {
            "max_requests": self._max_requests,
            "max_total_tokens": self._max_total_tokens,
            "max_cost": self._max_cost,
            "max_output_tokens": self.max_output_tokens,
            "allowed_model_ids": sorted(self._allowed_models),
            "cost_per_1k_tokens": dict(self._cost_per_1k) if self._cost_per_1k is not None else None,
            "requests": self._requests,
            "used_tokens": self._used_tokens,
            "reserved_tokens": self._reserved_tokens,
            "estimated_cost": self._estimated_cost,
            "reserved_cost": self._reserved_cost,
            "active_calls": self._active_calls,
            "unpriced_calls": self._unpriced_calls,
            "metrics": tuple(self._metrics),
        }

    def restore(self, snapshot):
        if not isinstance(snapshot, dict):
            raise ValueError("LLM budget snapshot must be a mapping")
        if self._active_calls:
            raise RuntimeError("Cannot restore an active LLM budget")
        max_requests = snapshot.get("max_requests")
        max_total_tokens = snapshot.get("max_total_tokens")
        max_output_tokens = snapshot.get("max_output_tokens")
        if any(isinstance(value, bool) or not isinstance(value, int) for value in (max_requests, max_total_tokens, max_output_tokens)):
            raise ValueError("LLM budget snapshot limits are invalid")
        if max_requests != self._max_requests:
            raise ValueError("LLM request budget snapshot limit does not match the Run policy")
        if max_total_tokens != self._max_total_tokens:
            raise ValueError("LLM token budget snapshot limit does not match the Run policy")
        if snapshot.get("max_cost") != self._max_cost:
            raise ValueError("LLM cost budget snapshot limit does not match the Run policy")
        if max_output_tokens != self.max_output_tokens:
            raise ValueError("LLM output token limit does not match the Run policy")
        if set(snapshot.get("allowed_model_ids") or ()) != set(self._allowed_models):
            raise ValueError("LLM model allowlist does not match the Run policy")
        snapshot_rates = snapshot.get("cost_per_1k_tokens")
        current_rates = dict(self._cost_per_1k) if self._cost_per_1k is not None else None
        if snapshot_rates != current_rates:
            raise ValueError("LLM cost rates do not match the Run policy")
        requests = snapshot.get("requests")
        used_tokens = snapshot.get("used_tokens")
        reserved_tokens = snapshot.get("reserved_tokens", 0)
        estimated_cost = snapshot.get("estimated_cost", 0.0)
        reserved_cost = snapshot.get("reserved_cost", 0.0)
        active_calls = snapshot.get("active_calls", 0)
        unpriced_calls = snapshot.get("unpriced_calls", 0)
        for name, value, maximum in (
            ("requests", requests, self._max_requests),
            ("used_tokens", used_tokens, self._max_total_tokens),
            ("unpriced_calls", unpriced_calls, 1000000),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= maximum:
                raise ValueError(f"LLM budget snapshot {name} is invalid")
        if any(isinstance(value, bool) for value in (reserved_tokens, reserved_cost, active_calls)):
            raise ValueError("LLM budget snapshot in-flight counters are invalid")
        if reserved_tokens != 0 or reserved_cost != 0 or active_calls != 0:
            raise ValueError("LLM budget snapshot contains in-flight calls")
        if unpriced_calls > requests:
            raise ValueError("LLM budget snapshot unpriced call count is invalid")
        if isinstance(estimated_cost, bool) or not isinstance(estimated_cost, (int, float)) or not math.isfinite(estimated_cost) or estimated_cost < 0:
            raise ValueError("LLM budget snapshot estimated cost is invalid")
        if self._max_cost is not None and estimated_cost > self._max_cost:
            raise ValueError("LLM budget snapshot exceeds the configured cost limit")
        self._requests = requests
        self._used_tokens = used_tokens
        self._reserved_tokens = 0
        self._estimated_cost = float(estimated_cost)
        self._reserved_cost = 0.0
        self._active_calls = 0
        self._unpriced_calls = unpriced_calls
        self._metrics = []

    def set_quota_scopes(self, scopes) -> None:
        if self._active_calls or self._requests or self._used_tokens:
            raise RuntimeError("Cannot change quota scope after LLM usage has started")
        self._quota_scopes = tuple(scopes or ())

    async def execute(self, messages, invoke: Callable, model_id: str):
        self._validate_model(model_id)
        prompt_tokens = self._counter.count_messages(messages, model_id)
        reservation = prompt_tokens + self.max_output_tokens
        quota_reservation = await self._reserve(reservation, model_id)
        started = time.perf_counter()
        try:
            result = await self._invoke(invoke)
            completion_tokens = self._counter.count_text(self._response_text(result), model_id)
            await self._settle(
                reservation,
                prompt_tokens,
                completion_tokens,
                model_id,
                started,
                quota_reservation,
            )
            return result
        except BaseException as error:
            await self._release(
                reservation,
                model_id,
                prompt_tokens,
                started,
                error,
                quota_reservation,
            )
            raise

    async def _invoke(self, invoke):
        run_wait_started = time.perf_counter() if self._semaphore.locked() else None
        if run_wait_started is not None and callable(self._wait_sink):
            result = self._wait_sink("run_llm_concurrency", "llm_waiting")
            if asyncio.iscoroutine(result):
                await result
        async with self._semaphore:
            if run_wait_started is not None and callable(self._wait_sink):
                result = self._wait_sink(
                    "run_llm_concurrency",
                    "llm_wait_completed",
                    (time.perf_counter() - run_wait_started) * 1000,
                )
                if asyncio.iscoroutine(result):
                    await result
            wait_callback = None
            acquired_callback = None
            if callable(self._wait_sink):
                wait_callback = lambda: self._wait_sink(
                    "global_llm_concurrency", "llm_waiting"
                )
                acquired_callback = lambda wait_ms: self._wait_sink(
                    "global_llm_concurrency", "llm_wait_completed", wait_ms
                )
            hold = getattr(self._global_limiter, "hold", None)
            if callable(hold):
                async with hold(wait_callback, acquired_callback):
                    async with asyncio.timeout(self._timeout_seconds):
                        return await invoke()
            async with self._global_limiter:
                async with asyncio.timeout(self._timeout_seconds):
                    return await invoke()

    async def _reserve(self, tokens, model_id):
        async with self._lock:
            self._assert_request_budget()
            self._assert_token_budget(tokens)
            self._assert_cost_budget(tokens, model_id)
            estimated_cost = self._cost(tokens, model_id)
            if self._quota_ledger is not None and self._quota_scopes:
                if any(scope.limits.cost > 0 for scope in self._quota_scopes) and not self._has_pricing(model_id):
                    raise LLMBudgetExceededError("Scoped LLM cost quota requires model token pricing")
                try:
                    quota_reservation = self._quota_ledger.reserve(
                        self._quota_scopes,
                        {"requests": 1, "tokens": tokens, "cost": estimated_cost},
                    )
                except Exception as error:
                    raise LLMBudgetExceededError("Scoped quota backend is unavailable") from error
                if quota_reservation is None:
                    raise LLMBudgetExceededError("User or Session LLM quota exhausted")
            else:
                quota_reservation = None
            self._requests += 1
            self._reserved_tokens += tokens
            self._active_calls += 1
            self._reserved_cost += estimated_cost
            return quota_reservation

    def _assert_request_budget(self):
        if self._requests >= self._max_requests:
            raise LLMBudgetExceededError("Run LLM request budget exhausted")

    def _assert_token_budget(self, tokens):
        if self._used_tokens + self._reserved_tokens + tokens > self._max_total_tokens:
            raise LLMBudgetExceededError("Run LLM token budget exhausted")

    def _assert_cost_budget(self, tokens, model_id):
        if self._max_cost is None:
            return
        if not self._has_pricing(model_id):
            raise LLMBudgetExceededError("Provider token pricing is required for a cost-capped Run")
        if self._estimated_cost + self._reserved_cost + self._cost(tokens, model_id) > self._max_cost:
            raise LLMBudgetExceededError("Run LLM cost budget exhausted")

    async def _settle(
        self,
        reservation,
        prompt_tokens,
        completion_tokens,
        model_id,
        started,
        quota_reservation=None,
    ):
        total = prompt_tokens + completion_tokens
        async with self._lock:
            self._reserved_tokens -= reservation
            self._used_tokens += total
            self._reserved_cost -= self._cost(reservation, model_id)
            priced = self._has_pricing(model_id)
            cost = self._cost(total, model_id)
            self._estimated_cost += cost
            self._unpriced_calls += 0 if priced else 1
            self._active_calls -= 1
            self._append_metric(model_id, prompt_tokens, completion_tokens, started, "success", None, cost if priced else None)
        if quota_reservation is not None:
            try:
                self._quota_ledger.settle(
                    quota_reservation,
                    {"requests": 1, "tokens": total, "cost": cost},
                )
            except Exception:
                logger.exception("Failed to settle scoped LLM quota; reserved usage remains charged")

    async def _release(
        self,
        reservation,
        model_id,
        prompt_tokens,
        started,
        error,
        quota_reservation=None,
    ):
        async with self._lock:
            self._reserved_tokens -= reservation
            self._reserved_cost -= self._cost(reservation, model_id)
            self._active_calls -= 1
            self._append_metric(model_id, prompt_tokens, 0, started, "failed", type(error).__name__, None)
        if quota_reservation is not None:
            try:
                self._quota_ledger.settle(
                    quota_reservation,
                    {"requests": 1, "tokens": prompt_tokens, "cost": self._cost(prompt_tokens, model_id)},
                )
            except Exception:
                logger.exception("Failed to release unused scoped LLM quota; reserved usage remains charged")

    def _append_metric(self, model_id, prompt, completion, started, status, error, cost):
        from application.runtime.task_observability import TASK_TRACE_CONTEXT
        context = TASK_TRACE_CONTEXT.get()
        metric = LLMCallMetric(
            model_id=model_id,
            prompt_tokens=prompt,
            completion_tokens=completion,
            total_tokens=prompt + completion,
            duration_ms=(time.perf_counter() - started) * 1000,
            status=status,
            error_type=error,
            estimated_cost=cost,
            run_id=context.get("run_id"),
            task_id=context.get("task_id"),
            session_id=context.get("session_id"),
            agent_name=context.get("agent_name"),
        )
        self._metrics.append(metric)
        if callable(self._metric_sink):
            self._metric_sink(metric)

    def _cost(self, tokens, model_id):
        rate = self._cost_per_1k.get(model_id) if isinstance(self._cost_per_1k, dict) else self._cost_per_1k
        return tokens * rate / 1000 if rate is not None else 0.0

    def _has_pricing(self, model_id):
        if isinstance(self._cost_per_1k, dict):
            return model_id in self._cost_per_1k
        return self._cost_per_1k is not None

    def _validate_model(self, model_id):
        if self._allowed_models and model_id not in self._allowed_models:
            raise LLMBudgetExceededError("Model is not in the Run allowlist")

    @staticmethod
    def _response_text(result):
        if isinstance(result, dict):
            return str(result.get("response") or result.get("answer") or "")
        return str(result or "")

    @staticmethod
    def _validate_limits(requests, tokens, concurrency, output_tokens, timeout):
        values = (requests, tokens, concurrency, output_tokens)
        if any(isinstance(value, bool) or not isinstance(value, int) or value < 1 for value in values):
            raise ValueError("LLM budget limits must be positive integers")
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0:
            raise ValueError("LLM timeout must be positive")

    @staticmethod
    def _validate_cost(max_cost, rate):
        if max_cost is not None and rate is None:
            raise ValueError("provider pricing is required for a cost-capped Run")
        if max_cost is not None and max_cost <= 0:
            raise ValueError("LLM cost limit must be positive")
        rates = rate.values() if isinstance(rate, dict) else (() if rate is None else (rate,))
        if any(isinstance(item, bool) or not isinstance(item, (int, float)) or item <= 0 for item in rates):
            raise ValueError("LLM cost rates must be positive")
