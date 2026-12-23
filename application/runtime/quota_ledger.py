from __future__ import annotations

import hashlib
import math
import os
import threading
import time
from dataclasses import dataclass
from typing import Any, Mapping, Sequence


_METRICS = ("requests", "tokens", "cost", "tool_calls")
_RESERVE_SCRIPT = """
local fields = {"requests", "tokens", "cost", "tool_calls"}
for i, key in ipairs(KEYS) do
    local base = (i - 1) * 9
    for j = 1, 4 do
        local current = tonumber(redis.call("HGET", key, fields[j]) or "0")
        local amount = tonumber(ARGV[base + j])
        local limit = tonumber(ARGV[base + j + 4])
        if limit > 0 and current + amount > limit then
            return i
        end
    end
end
for i, key in ipairs(KEYS) do
    local base = (i - 1) * 9
    for j = 1, 4 do
        local amount = tonumber(ARGV[base + j])
        if amount ~= 0 then
            redis.call("HINCRBYFLOAT", key, fields[j], amount)
        end
    end
    redis.call("EXPIRE", key, tonumber(ARGV[base + 9]))
end
return 0
"""
_ADJUST_SCRIPT = """
local fields = {"requests", "tokens", "cost", "tool_calls"}
for i, key in ipairs(KEYS) do
    local base = (i - 1) * 5
    for j = 1, 4 do
        local delta = tonumber(ARGV[base + j])
        if delta ~= 0 then
            local current = tonumber(redis.call("HGET", key, fields[j]) or "0")
            if current + delta < 0 then
                delta = -current
            end
            if delta ~= 0 then
                redis.call("HINCRBYFLOAT", key, fields[j], delta)
            end
        end
    end
    redis.call("EXPIRE", key, tonumber(ARGV[base + 5]))
end
return 1
"""


@dataclass(frozen=True)
class QuotaLimits:
    requests: float = 0
    tokens: float = 0
    cost: float = 0
    tool_calls: float = 0

    def __post_init__(self):
        for metric in _METRICS:
            value = getattr(self, metric)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{metric} quota limit must be finite and non-negative")


@dataclass(frozen=True)
class QuotaScope:
    scope_type: str
    subject: str
    limits: QuotaLimits

    def __post_init__(self):
        if self.scope_type not in {"user", "session"}:
            raise ValueError("quota scope type must be user or session")
        if not isinstance(self.subject, str) or not self.subject.strip():
            raise ValueError("quota scope subject must be non-empty")
        if not isinstance(self.limits, QuotaLimits):
            raise TypeError("quota scope limits must be QuotaLimits")


@dataclass(frozen=True)
class QuotaReservation:
    scopes: tuple[QuotaScope, ...]
    window_ids: tuple[int, ...]
    reserved: Mapping[str, float]
    redis_keys: tuple[str, ...] = ()
    ttl_seconds: int = 0


def _normalize_usage(usage: Mapping[str, Any]) -> dict[str, float]:
    normalized = {}
    for metric in _METRICS:
        raw = usage.get(metric, 0)
        if raw is None:
            raw = 0
        if isinstance(raw, bool):
            raise ValueError(f"{metric} usage must be finite and non-negative")
        value = float(raw)
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{metric} usage must be finite and non-negative")
        normalized[metric] = value
    return normalized


class InMemoryQuotaLedger:
    def __init__(self, window_seconds: int = 86400):
        if window_seconds < 60:
            raise ValueError("window_seconds must be at least 60")
        self.window_seconds = window_seconds
        self._usage: dict[tuple[str, str, int], dict[str, float]] = {}
        self._current_window = None
        self._lock = threading.RLock()

    def reserve(
        self,
        scopes: Sequence[QuotaScope],
        usage: Mapping[str, Any],
    ) -> QuotaReservation | None:
        normalized = _normalize_usage(usage)
        now = time.time()
        window_id = int(now // self.window_seconds)
        scope_items = tuple(scopes)
        keys = tuple((scope.scope_type, scope.subject, window_id) for scope in scope_items)
        with self._lock:
            if self._current_window != window_id:
                self._remove_expired_windows(window_id)
                self._current_window = window_id
            for scope, key in zip(scope_items, keys):
                current = self._usage.get(key, {})
                for metric in _METRICS:
                    limit = float(getattr(scope.limits, metric))
                    if limit > 0 and current.get(metric, 0) + normalized[metric] > limit + 1e-9:
                        return None
            for key in keys:
                current = self._usage.setdefault(key, {})
                for metric in _METRICS:
                    current[metric] = current.get(metric, 0) + normalized[metric]
        return QuotaReservation(
            scopes=scope_items,
            window_ids=tuple(window_id for _ in scope_items),
            reserved=normalized,
        )

    def settle(
        self,
        reservation: QuotaReservation,
        actual_usage: Mapping[str, Any],
    ) -> None:
        actual = _normalize_usage(actual_usage)
        release = self._release_amounts(reservation.reserved, actual)
        with self._lock:
            for scope, window_id in zip(reservation.scopes, reservation.window_ids):
                key = (scope.scope_type, scope.subject, window_id)
                current = self._usage.get(key)
                if current is None:
                    continue
                for metric in _METRICS:
                    current[metric] = max(0, current.get(metric, 0) - release[metric])

    def snapshot(self, scope_type: str, subject: str) -> dict[str, float]:
        window_id = int(time.time() // self.window_seconds)
        with self._lock:
            return dict(self._usage.get((scope_type, subject, window_id), {}))

    def _remove_expired_windows(self, current_window: int) -> None:
        expired = [key for key in self._usage if key[2] < current_window]
        for key in expired:
            self._usage.pop(key, None)

    @staticmethod
    def _release_amounts(
        reserved: Mapping[str, float],
        actual: Mapping[str, float],
    ) -> dict[str, float]:
        release = {}
        for metric in _METRICS:
            difference = float(reserved.get(metric, 0)) - actual[metric]
            if difference < -1e-9:
                raise ValueError(f"settled {metric} usage exceeds its reservation")
            release[metric] = max(0, difference)
        return release


class RedisQuotaLedger:
    def __init__(
        self,
        client: Any,
        window_seconds: int = 86400,
        key_prefix: str = "agent_quota:",
    ):
        if window_seconds < 60:
            raise ValueError("window_seconds must be at least 60")
        self.client = client
        self.window_seconds = window_seconds
        self.key_prefix = key_prefix

    def reserve(
        self,
        scopes: Sequence[QuotaScope],
        usage: Mapping[str, Any],
    ) -> QuotaReservation | None:
        normalized = _normalize_usage(usage)
        now = time.time()
        window_id = int(now // self.window_seconds)
        ttl = max(1, (window_id + 1) * self.window_seconds - int(now) + 60)
        scope_items = tuple(scopes)
        keys = tuple(self._key(scope, window_id) for scope in scope_items)
        if not keys:
            return QuotaReservation((), (), normalized, (), ttl)
        args = []
        for scope in scope_items:
            args.extend(normalized[metric] for metric in _METRICS)
            args.extend(float(getattr(scope.limits, metric)) for metric in _METRICS)
            args.append(ttl)
        result = self.client.eval(_RESERVE_SCRIPT, len(keys), *keys, *args)
        if int(result) != 0:
            return None
        return QuotaReservation(
            scopes=scope_items,
            window_ids=tuple(window_id for _ in scope_items),
            reserved=normalized,
            redis_keys=keys,
            ttl_seconds=ttl,
        )

    def settle(
        self,
        reservation: QuotaReservation,
        actual_usage: Mapping[str, Any],
    ) -> None:
        actual = _normalize_usage(actual_usage)
        release = InMemoryQuotaLedger._release_amounts(reservation.reserved, actual)
        if not reservation.redis_keys:
            return
        args = []
        for _ in reservation.redis_keys:
            args.extend(-release[metric] for metric in _METRICS)
            args.append(reservation.ttl_seconds)
        self.client.eval(_ADJUST_SCRIPT, len(reservation.redis_keys), *reservation.redis_keys, *args)

    def _key(self, scope: QuotaScope, window_id: int) -> str:
        digest = hashlib.sha256(scope.subject.encode("utf-8")).hexdigest()
        return f"{self.key_prefix}{{quota}}:{scope.scope_type}:{digest}:{window_id}"


_LEDGER_CACHE: dict[tuple[str, str, str, int], Any] = {}
_LEDGER_CACHE_LOCK = threading.Lock()


def get_quota_ledger() -> InMemoryQuotaLedger | RedisQuotaLedger:
    backend = os.getenv("RUN_QUOTA_BACKEND", "memory").strip().lower()
    redis_url = os.getenv("REDIS_URL", "").strip()
    prefix = os.getenv("RUN_QUOTA_REDIS_PREFIX", "agent_quota:").strip() or "agent_quota:"
    window_seconds = _env_int("RUN_QUOTA_WINDOW_SECONDS", 86400, minimum=60, maximum=604800)
    cache_key = (backend, redis_url, prefix, window_seconds)
    with _LEDGER_CACHE_LOCK:
        cached = _LEDGER_CACHE.get(cache_key)
        if cached is not None:
            return cached
        if backend == "memory":
            ledger = InMemoryQuotaLedger(window_seconds)
        elif backend == "redis":
            if not redis_url:
                raise RuntimeError("REDIS_URL is required when RUN_QUOTA_BACKEND=redis")
            try:
                import redis
            except ImportError as error:
                raise RuntimeError("redis package is required when RUN_QUOTA_BACKEND=redis") from error
            client = redis.Redis.from_url(
                redis_url,
                decode_responses=True,
                socket_connect_timeout=2,
                socket_timeout=2,
            )
            client.ping()
            ledger = RedisQuotaLedger(client, window_seconds, prefix)
        else:
            raise ValueError("RUN_QUOTA_BACKEND must be memory or redis")
        _LEDGER_CACHE[cache_key] = ledger
        return ledger


def build_quota_scopes(owner_id: str | None, session_id: str | None) -> tuple[QuotaScope, ...]:
    scopes = []
    if owner_id:
        scopes.append(QuotaScope(
            "user",
            str(owner_id),
            QuotaLimits(
                requests=_env_int("MAX_LLM_REQUESTS_PER_USER", 160),
                tokens=_env_int("MAX_LLM_TOKENS_PER_USER", 131072),
                cost=_env_float("MAX_LLM_COST_USD_PER_USER", 0),
                tool_calls=_env_int("MAX_TOOL_CALLS_PER_USER", 400),
            ),
        ))
    if session_id:
        scopes.append(QuotaScope(
            "session",
            str(session_id),
            QuotaLimits(
                requests=_env_int("MAX_LLM_REQUESTS_PER_SESSION", 40),
                tokens=_env_int("MAX_LLM_TOKENS_PER_SESSION", 32768),
                cost=_env_float("MAX_LLM_COST_USD_PER_SESSION", 0),
                tool_calls=_env_int("MAX_TOOL_CALLS_PER_SESSION", 100),
            ),
        ))
    return tuple(scopes)


def _env_int(
    name: str,
    default: int,
    minimum: int = 0,
    maximum: int = 1_000_000_000,
) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw)
    except ValueError as error:
        raise ValueError(f"{name} must be an integer") from error
    if value < minimum or value > maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}")
    return value


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw)
    except ValueError as error:
        raise ValueError(f"{name} must be a number") from error
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and non-negative")
    return value
