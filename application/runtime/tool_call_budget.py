import os
import threading


class RunToolCallBudget:
    def __init__(self, max_calls=None):
        self._max_calls = max_calls if max_calls is not None else self._configured_limit()
        if isinstance(self._max_calls, bool) or not isinstance(self._max_calls, int) or not 1 <= self._max_calls <= 10000:
            raise ValueError("max_calls must be between 1 and 10000")
        self._lock = threading.Lock()
        self._used = 0

    @staticmethod
    def _configured_limit():
        try:
            value = int(os.getenv("MAX_TOOL_CALLS_PER_RUN", "100"))
        except (TypeError, ValueError):
            value = 100
        return min(max(value, 1), 10000)

    def reserve(self):
        with self._lock:
            if self._used >= self._max_calls:
                return False
            self._used += 1
            return True

    @property
    def used(self):
        with self._lock:
            return self._used

    @property
    def remaining(self):
        with self._lock:
            return self._max_calls - self._used

    def reset(self):
        with self._lock:
            self._used = 0
