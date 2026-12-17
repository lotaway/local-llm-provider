import os
import threading


class RunToolCallBudget:
    def __init__(self, max_calls=None):
        self._max_calls = max_calls if max_calls is not None else self._configured_limit()
        if isinstance(self._max_calls, bool) or not isinstance(self._max_calls, int) or not 1 <= self._max_calls <= 10000:
            raise ValueError("max_calls must be between 1 and 10000")
        self._lock = threading.Lock()
        self._used = 0
        self._on_change = None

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
            callback = self._on_change
        if callable(callback):
            callback()
        return True

    def set_change_callback(self, callback):
        self._on_change = callback

    def snapshot(self):
        return {"used": self.used}

    def restore(self, snapshot):
        if not isinstance(snapshot, dict):
            raise ValueError("tool budget snapshot must be a mapping")
        used = snapshot.get("used", 0)
        if isinstance(used, bool) or not isinstance(used, int) or not 0 <= used <= self._max_calls:
            raise ValueError("persisted tool usage exceeds the configured Run budget")
        with self._lock:
            self._used = used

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
