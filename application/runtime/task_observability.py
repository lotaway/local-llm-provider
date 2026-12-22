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
    "effect", "side_effect_state", "retry_count", "execution_mode",
    "reason_code", "plan_version", "task_count", "pending_count",
    "waiting_task_ids", "fallback_reason", "replan_count",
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

    async def emit(self, event_type, task, session_id="", **metadata):
        event = self._task_event(event_type, task, session_id, metadata)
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
        task_map = dag.task_map
        tasks = []
        for task in dag.tasks:
            snapshot = self._task_snapshot(task)
            completed_dependencies = sum(
                task_map[dependency].status.value == "succeeded"
                for dependency in task.dependencies
            )
            snapshot["progress"] = {
                "completed_dependencies": completed_dependencies,
                "dependency_count": len(task.dependencies),
                "execution_terminal": task.status.value in {
                    "succeeded", "failed", "cancelled", "skipped"
                },
            }
            tasks.append(snapshot)
        return {
            "run_id": dag.run_id,
            "session_id": session_id,
            "tasks": tasks,
        }

    async def emit_run_event(self, run_id, session_id, event_type, **metadata):
        safe = {key: value for key, value in metadata.items() if key in SAFE_METADATA_KEYS}
        event = TaskTraceEvent(
            str(uuid.uuid4()),
            run_id,
            session_id,
            None,
            None,
            event_type,
            time.time(),
            metadata.get("status"),
            None,
            None,
            metadata.get("error_code"),
            None,
            safe,
        )
        self._record(event)
        self._send(event)
        return event

    def event_snapshot(self, run_id, since=0.0, limit=100, after_event_id=""):
        if not isinstance(run_id, str) or not run_id.strip():
            raise ValueError("run_id is required")
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 500:
            raise ValueError("event limit must be between 1 and 500")
        if isinstance(since, bool) or not isinstance(since, (int, float)) or since < 0:
            raise ValueError("event cursor timestamp is invalid")
        available = [event for event in self._events if event.run_id == run_id]
        cursor_reset = False
        if after_event_id:
            positions = [index for index, event in enumerate(available) if event.event_id == after_event_id]
            if positions:
                available = available[positions[-1] + 1:]
            else:
                available = [event for event in available if event.timestamp > since]
                cursor_reset = True
        else:
            available = [event for event in available if event.timestamp > since]
        selected = available[:limit]
        events = [
            {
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
                "error_code": event.error_code,
                "retry_count": event.retry_count,
                "metadata": dict(event.metadata),
            }
            for event in selected
        ]
        return {
            "run_id": run_id,
            "events": events,
            "next_cursor": selected[-1].event_id if selected else after_event_id,
            "next_since": selected[-1].timestamp if selected else since,
            "cursor_reset": cursor_reset,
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
            self._queue_wait(task), self._safe_error_code(task.error), task.retry_count, safe,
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
    def _safe_error_code(value):
        if not isinstance(value, str) or not value:
            return None
        return "".join(
            char if char.isalnum() or char in "_.:-" else "_"
            for char in value
        )[:64]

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
            "created_at": task.created_at.isoformat() if isinstance(task.created_at, datetime) else task.created_at,
            "started_at": task.started_at.isoformat() if isinstance(task.started_at, datetime) else task.started_at,
            "finished_at": task.finished_at.isoformat() if isinstance(task.finished_at, datetime) else task.finished_at,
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
