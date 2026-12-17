import asyncio
import inspect
import logging
import time
import uuid
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime
from types import MappingProxyType
from typing import Any, Callable, Mapping

from domain.sensitive_data import redact_persisted_text


TASK_TRACE_CONTEXT = ContextVar("task_trace_context", default={})
logger = logging.getLogger("agent.task_observability")

SAFE_METADATA_KEYS = frozenset({
    "model_id", "tool_name", "error_code", "attempt", "dependency_count",
    "prompt_tokens", "completion_tokens", "total_tokens", "estimated_cost",
    "effect", "side_effect_state", "retry_count", "plan_version",
    "task_count", "replan_count", "reason_code", "execution_mode",
    "pending_count", "optional_failure_count",
})


@dataclass(frozen=True, slots=True)
class TaskTraceEvent:
    event_id: str
    run_id: str
    session_id: str
    task_id: str | None
    agent_name: str | None
    event_type: str
    timestamp: float
    status: str | None
    duration_ms: float | None
    queue_wait_ms: float | None
    error_code: str | None
    retry_count: int | None
    metadata: Mapping[str, Any]

    def __post_init__(self):
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))


class TaskObservability:
    def __init__(
        self,
        event_sink: Callable[[TaskTraceEvent], Any] | None = None,
        max_events: int = 10000,
        max_pending_sinks: int = 128,
    ):
        if isinstance(max_events, bool) or not isinstance(max_events, int) or max_events < 1:
            raise ValueError("max_events must be a positive integer")
        if isinstance(max_pending_sinks, bool) or not isinstance(max_pending_sinks, int) or max_pending_sinks < 1:
            raise ValueError("max_pending_sinks must be a positive integer")
        self._event_sink = event_sink
        self._max_events = max_events
        self._max_pending_sinks = max_pending_sinks
        self._events = []
        self._sink_tasks = set()
        self._last_timestamp_by_run = {}

    async def emit(self, event_type, task, session_id="", **metadata):
        event = self._task_event(event_type, task, session_id, metadata)
        event = self._record(event)
        self._send(event)
        return event

    async def emit_run_event(self, run_id, session_id, event_type, **metadata):
        safe = {key: value for key, value in metadata.items() if key in SAFE_METADATA_KEYS}
        event = TaskTraceEvent(
            str(uuid.uuid4()),
            run_id,
            session_id or "",
            None,
            None,
            event_type,
            time.time(),
            None,
            None,
            None,
            safe.get("reason_code"),
            None,
            safe,
        )
        event = self._record(event)
        self._send(event)
        return event

    def record_llm_metric(self, metric):
        context = TASK_TRACE_CONTEXT.get()
        metadata = {
            "model_id": metric.model_id,
            "prompt_tokens": metric.prompt_tokens,
            "completion_tokens": metric.completion_tokens,
            "total_tokens": metric.total_tokens,
            "estimated_cost": metric.estimated_cost,
        }
        event = self._llm_event(metric, context, metadata)
        self._record(event)
        self._send(event)

    def snapshot(self, dag, session_id):
        return {
            "run_id": dag.run_id,
            "session_id": session_id,
            "tasks": [self._task_snapshot(task) for task in dag.tasks],
        }

    def metrics(self, run_id):
        events = [event for event in self._events if event.run_id == run_id]
        return self._metrics_snapshot(events)

    def events(self, run_id):
        return tuple(event for event in self._events if event.run_id == run_id)

    def event_snapshot(self, run_id, since=0.0, limit=200):
        try:
            since_value = float(since)
        except (TypeError, ValueError):
            since_value = 0.0
        if not since_value >= 0:
            since_value = 0.0
        limit_value = min(max(int(limit), 1), 500)
        events = [
            event for event in self._events
            if event.run_id == run_id and event.timestamp > since_value
        ][-limit_value:]
        items = []
        for event in events:
            metadata = {}
            for key, value in event.metadata.items():
                if isinstance(value, str):
                    metadata[key] = redact_persisted_text(value)[:256]
                elif isinstance(value, (int, float, bool)) or value is None:
                    metadata[key] = value
            items.append({
                "event_id": event.event_id,
                "run_id": event.run_id,
                "session_id": event.session_id,
                "task_id": event.task_id,
                "agent_name": event.agent_name,
                "event_type": event.event_type,
                "timestamp": event.timestamp,
                "status": event.status,
                "duration_ms": event.duration_ms,
                "queue_wait_ms": event.queue_wait_ms,
                "error_code": redact_persisted_text(event.error_code or "")[:256] or None,
                "retry_count": event.retry_count,
                "metadata": metadata,
            })
        return {
            "run_id": run_id,
            "events": items,
            "next_cursor": events[-1].timestamp if events else since_value,
        }

    def _record(self, event):
        previous = self._last_timestamp_by_run.get(event.run_id, 0.0)
        timestamp = max(event.timestamp, previous + 0.000001)
        if timestamp != event.timestamp:
            from dataclasses import replace
            event = replace(event, timestamp=timestamp)
        self._last_timestamp_by_run[event.run_id] = timestamp
        self._events.append(event)
        overflow = len(self._events) - self._max_events
        if overflow > 0:
            del self._events[:overflow]
            retained_runs = {item.run_id for item in self._events}
            for run_id in tuple(self._last_timestamp_by_run):
                if run_id not in retained_runs:
                    self._last_timestamp_by_run.pop(run_id, None)

    def _send(self, event):
        if not self._event_sink:
            return
        if len(self._sink_tasks) >= self._max_pending_sinks:
            logger.warning(
                "Task observability sink backlog is full",
                extra={"event_type": event.event_type},
            )
            return

        async def dispatch():
            result = await asyncio.to_thread(self._event_sink, event)
            if inspect.isawaitable(result):
                await result

        task = asyncio.create_task(dispatch())
        self._sink_tasks.add(task)
        task.add_done_callback(self._sink_tasks.discard)
        task.add_done_callback(lambda completed: self._log_sink_failure(completed, event.event_type))

    async def flush(self):
        if self._sink_tasks:
            await asyncio.gather(*tuple(self._sink_tasks), return_exceptions=True)

    async def close(self):
        tasks = tuple(self._sink_tasks)
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    @staticmethod
    def _log_sink_failure(task, event_type):
        try:
            task.result()
        except asyncio.CancelledError:
            return
        except Exception:
            logger.exception(
                "Task observability event sink failed",
                extra={"event_type": event_type},
            )

    def _task_event(self, event_type, task, session_id, metadata):
        safe = {key: value for key, value in metadata.items() if key in SAFE_METADATA_KEYS}
        return TaskTraceEvent(
            str(uuid.uuid4()), task.run_id, session_id, task.task_id, task.agent_name,
            event_type, time.time(), task.status.value, self._duration(task),
            self._queue_wait(task), task.error, task.retry_count, safe,
        )

    @staticmethod
    def _llm_event(metric, context, metadata):
        return TaskTraceEvent(
            str(uuid.uuid4()), context.get("run_id", ""), context.get("session_id", ""),
            context.get("task_id"), context.get("agent_name"), "llm_call",
            time.time(), metric.status, metric.duration_ms, None, metric.error_type,
            None, metadata,
        )

    @staticmethod
    def _duration(task):
        if task.started_at is None:
            return None
        started = task.started_at.timestamp() if isinstance(task.started_at, datetime) else float(task.started_at)
        finished = task.finished_at
        end = finished.timestamp() if isinstance(finished, datetime) else float(finished) if isinstance(finished, (int, float)) else time.time()
        return max(0.0, (end - started) * 1000)

    @staticmethod
    def _queue_wait(task):
        if task.started_at is None:
            return None
        started = task.started_at.timestamp() if isinstance(task.started_at, datetime) else float(task.started_at)
        created = task.created_at.timestamp() if isinstance(task.created_at, datetime) else float(task.created_at)
        return max(0.0, (started - created) * 1000)

    @staticmethod
    def _task_snapshot(task):
        return {
            "task_id": task.task_id,
            "agent_name": task.agent_name,
            "status": task.status.value,
            "dependencies": list(task.dependencies),
            "priority": task.priority,
            "retry_count": task.retry_count,
            "duration_ms": TaskObservability._duration(task),
            "queue_wait_ms": TaskObservability._queue_wait(task),
            "error_code": task.error,
            "side_effect_state": task.side_effect_state,
        }

    @staticmethod
    def _metrics_snapshot(events):
        task_events = [event for event in events if event.task_id]
        llm_events = [event for event in events if event.event_type == "llm_call"]
        terminal_events = {"task_completed", "task_failed", "task_cancelled"}
        durations = [event.duration_ms for event in task_events if event.event_type in terminal_events and event.duration_ms is not None]
        waits = [event.queue_wait_ms for event in task_events if event.event_type == "task_started" and event.queue_wait_ms is not None]
        return {
            "queued": sum(event.event_type == "task_queued" for event in task_events),
            "started": sum(event.event_type == "task_started" for event in task_events),
            "completed": sum(event.event_type == "task_completed" for event in task_events),
            "failed": sum(event.event_type == "task_failed" for event in task_events),
            "cancelled": sum(event.event_type == "task_cancelled" for event in task_events),
            "retries": sum(event.event_type == "task_retry" for event in task_events),
            "pending": sum(event.event_type == "task_pending" for event in task_events),
            "tool_calls": sum(event.event_type == "tool_call_started" for event in task_events),
            "llm_requests": len(llm_events),
            "llm_failures": sum(event.status not in {"success", "completed"} for event in llm_events),
            "llm_tokens": sum(event.metadata.get("total_tokens", 0) for event in llm_events),
            "llm_average_duration_ms": (
                sum(event.duration_ms for event in llm_events if event.duration_ms is not None)
                / max(1, sum(event.duration_ms is not None for event in llm_events))
            ),
            "average_duration_ms": sum(durations) / len(durations) if durations else 0.0,
            "average_queue_wait_ms": sum(waits) / len(waits) if waits else 0.0,
        }
