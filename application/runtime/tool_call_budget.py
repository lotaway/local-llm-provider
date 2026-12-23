import threading


class ToolCallBudget:
    def __init__(self, max_calls: int = 100, quota_ledger=None):
        if isinstance(max_calls, bool) or not isinstance(max_calls, int) or not 1 <= max_calls <= 10000:
            raise ValueError("max_calls must be between 1 and 10000")
        self._max_calls = max_calls
        self._used = 0
        self._quota_ledger = quota_ledger
        self._quota_scopes = ()
        self._lock = threading.Lock()

    @property
    def max_calls(self) -> int:
        return self._max_calls

    @property
    def used(self) -> int:
        with self._lock:
            return self._used

    @property
    def remaining(self) -> int:
        with self._lock:
            return max(0, self._max_calls - self._used)

    def set_quota_scopes(self, scopes) -> None:
        with self._lock:
            if self._used:
                raise RuntimeError("Cannot change quota scope after tool usage has started")
            self._quota_scopes = tuple(scopes or ())

    def reserve(self, count: int = 1) -> bool:
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise ValueError("reservation count must be a positive integer")
        with self._lock:
            if self._used + count > self._max_calls:
                return False
            if self._quota_ledger is not None and self._quota_scopes:
                try:
                    reservation = self._quota_ledger.reserve(
                        self._quota_scopes,
                        {"tool_calls": count},
                    )
                except Exception:
                    return False
                if reservation is None:
                    return False
            self._used += count
            return True

    def reset(self) -> None:
        with self._lock:
            self._used = 0

    def snapshot(self) -> dict[str, int]:
        with self._lock:
            return {
                "max_calls": self._max_calls,
                "used": self._used,
                "remaining": max(0, self._max_calls - self._used),
            }

    def restore(self, snapshot: dict) -> None:
        if not isinstance(snapshot, dict):
            raise ValueError("tool budget snapshot must be a mapping")
        max_calls = snapshot.get("max_calls")
        used = snapshot.get("used")
        if isinstance(max_calls, bool) or not isinstance(max_calls, int):
            raise ValueError("tool budget snapshot limit is invalid")
        remaining = snapshot.get("remaining")
        if max_calls != self._max_calls:
            raise ValueError("tool budget snapshot limit does not match the Run policy")
        if isinstance(used, bool) or not isinstance(used, int) or not 0 <= used <= self._max_calls:
            raise ValueError("tool budget snapshot usage is invalid")
        if remaining is not None and (
            isinstance(remaining, bool)
            or not isinstance(remaining, int)
            or remaining != self._max_calls - used
        ):
            raise ValueError("tool budget snapshot remaining count is inconsistent")
        with self._lock:
            self._used = used
