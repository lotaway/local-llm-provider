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


TASK_TRACE_CONTEXT = ContextVar("task_trace_context", default={})
logger = logging.getLogger("agent.task_observability")

SAFE_METADATA_KEYS = frozenset({
    "model_id", "tool_name", "error_code", "attempt", "dependency_count",
    "prompt_tokens", "completion_tokens", "total_tokens", "estimated_cost",
    "effect", "side_effect_state", "retry_count", "phase", "plan_version",
    "task_count", "replan_count", "run_status", "execution_mode", "reason_code",
    "fallback_reason", "wait_ms",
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
        self._event_sinks = [event_sink] if event_sink is not None else []
        self._max_events = max_events
        self._max_pending_sinks = max_pending_sinks
        self._events = []
        self._sink_tasks = set()
        self._sink_lock = asyncio.Lock()

    def set_event_sink(self, event_sink):
        if event_sink is not None and not callable(event_sink):
            raise ValueError("event_sink must be callable")
        self._event_sinks = [event_sink] if event_sink is not None else []

    def add_event_sink(self, event_sink):
        if not callable(event_sink):
            raise ValueError("event_sink must be callable")
        self._event_sinks.append(event_sink)

    def remove_event_sink(self, event_sink):
        self._event_sinks = [sink for sink in self._event_sinks if sink is not event_sink]

    async def emit(self, event_type, task, session_id="", **metadata):
        event = self._task_event(event_type, task, session_id, metadata)
        self._record(event)
        self._send(event)
        return event

    async def emit_context(self, event_type, context, **metadata):
        context = context if isinstance(context, dict) else {}
        safe = {key: value for key, value in metadata.items() if key in SAFE_METADATA_KEYS}
        if "error_code" in safe:
            safe["error_code"] = self._safe_error_code(safe["error_code"])
        event = TaskTraceEvent(
            str(uuid.uuid4()),
            str(context.get("run_id") or ""),
            str(context.get("session_id") or ""),
            str(context.get("task_id")) if context.get("task_id") is not None else None,
            str(context.get("agent_name")) if context.get("agent_name") is not None else None,
            str(event_type),
            time.time(),
            "running" if str(event_type).endswith("_wait_completed") else "waiting",
            None,
            None,
            None,
            None,
            safe,
        )
        self._record(event)
        self._send(event)
        return event

    async def emit_run(self, event_type, run_id, session_id="", **metadata):
        safe = {key: value for key, value in metadata.items() if key in SAFE_METADATA_KEYS}
        if "error_code" in safe:
            safe["error_code"] = self._safe_error_code(safe["error_code"])
        event = TaskTraceEvent(
            str(uuid.uuid4()),
            str(run_id),
            str(session_id),
            None,
            None,
            str(event_type),
            time.time(),
            safe.get("run_status"),
            None,
            None,
            self._safe_error_code(safe.get("error_code")),
            None,
            safe,
        )
        self._record(event)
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

    def _record(self, event):
        self._events.append(event)
        overflow = len(self._events) - self._max_events
        if overflow > 0:
            del self._events[:overflow]

    def _send(self, event):
        if not self._event_sinks:
            return
        if len(self._sink_tasks) >= self._max_pending_sinks:
            logger.warning(
                "Task observability sink backlog is full",
                extra={"event_type": event.event_type},
            )
            return

        async def dispatch():
            async with self._sink_lock:
                for sink in tuple(self._event_sinks):
                    if inspect.iscoroutinefunction(sink):
                        await sink(event)
                    else:
                        result = await asyncio.to_thread(sink, event)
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
        if "error_code" in safe:
            safe["error_code"] = self._safe_error_code(safe["error_code"])
        return TaskTraceEvent(
            str(uuid.uuid4()), task.run_id, session_id, task.task_id, task.agent_name,
            event_type, time.time(), task.status.value, self._duration(task),
            self._queue_wait(task), self._safe_error_code(task.error), task.retry_count, safe,
        )

    @staticmethod
    def _llm_event(metric, context, metadata):
        return TaskTraceEvent(
            str(uuid.uuid4()), context.get("run_id", ""), context.get("session_id", ""),
            context.get("task_id"), context.get("agent_name"), "llm_call",
            time.time(), metric.status, metric.duration_ms, None, TaskObservability._safe_error_code(metric.error_type),
            None, metadata,
        )

    @staticmethod
    def _safe_error_code(value):
        code = str(value or "").split(":", 1)[0].strip()
        if not code or len(code) > 80 or not all(char.isalnum() or char in "._-" for char in code):
            return "task_failed" if value else None
        return code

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
            "error_code": TaskObservability._safe_error_code(task.error),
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
