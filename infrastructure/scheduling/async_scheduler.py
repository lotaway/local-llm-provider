"""
Infrastructure: Async task scheduler implementation.
Supports priority queue, concurrency control, batch processing.
"""
import asyncio
import logging
import os
import heapq
import time
from typing import Any, Callable, Awaitable, Dict, Optional
from dataclasses import dataclass, field

from domain.scheduling.ports import TaskScheduler, BatchScheduler, TaskResult

logger = logging.getLogger(__name__)


@dataclass(order=True)
class PrioritizedTask:
    """Prioritized task."""
    priority: int
    task_id: str = field(compare=False)
    handler: Callable[[], Awaitable[Any]] = field(compare=False)
    created_at: float = field(compare=False)
    future: asyncio.Future = field(compare=False, default_factory=asyncio.Future)


class AsyncTaskScheduler(TaskScheduler):
    """Async task scheduler."""

    def __init__(self, max_concurrent: int | None = None, max_queue_size: int | None = None):
        self._max_concurrent = self._configured_limit(max_concurrent, "MAX_BACKGROUND_TASK_CONCURRENCY", 10, 128)
        self._max_queue_size = self._configured_limit(max_queue_size, "MAX_BACKGROUND_TASK_QUEUE_SIZE", 1000, 100000)
        self._queue: list = []
        self._active: Dict[str, asyncio.Task] = {}
        self._results: Dict[str, asyncio.Queue] = {}
        self._worker_task: Optional[asyncio.Task] = None
        self._shutdown_event = asyncio.Event()
        self._stats = {
            "submitted": 0,
            "completed": 0,
            "failed": 0,
            "cancelled": 0,
            "rejected": 0,
        }
        self._lock = asyncio.Lock()

    @staticmethod
    def _configured_limit(value, name, default, maximum):
        if value is None:
            try:
                value = int(os.getenv(name, str(default)))
            except (TypeError, ValueError):
                value = default
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            value = default
        return min(value, maximum)

    async def start(self):
        """Start scheduler."""
        if self._worker_task is None or self._worker_task.done():
            self._shutdown_event.clear()
            self._worker_task = asyncio.create_task(self._worker_loop())

    async def submit(
        self, 
        task_id: str, 
        handler: Callable[[], Awaitable[Any]],
        priority: int = 0
    ) -> asyncio.Queue:
        async with self._lock:
            if len(self._queue) >= self._max_queue_size:
                self._stats["rejected"] += 1
                raise RuntimeError("background_task_queue_full")

            if task_id in self._active or task_id in self._results:
                raise ValueError(f"Task {task_id} already exists")

            result_queue: asyncio.Queue = asyncio.Queue(maxsize=1)
            self._results[task_id] = result_queue

            future = asyncio.Future()
            task = PrioritizedTask(
                priority=-priority,
                task_id=task_id,
                handler=handler,
                created_at=time.time(),
                future=future,
            )
            heapq.heappush(self._queue, task)
            self._stats["submitted"] += 1

            return result_queue

    async def cancel(self, task_id: str) -> bool:
        async with self._lock:
            for i, task in enumerate(self._queue):
                if task.task_id == task_id:
                    self._queue.pop(i)
                    heapq.heapify(self._queue)
                    task.future.cancel()
                    queue = self._results.pop(task_id, None)
                    if queue is not None:
                        queue.put_nowait(None)
                    self._stats["cancelled"] += 1
                    return True

            if task_id in self._active:
                self._active[task_id].cancel()
                return True

        return False

    def get_queue_size(self) -> int:
        return len(self._queue)

    def get_active_count(self) -> int:
        return len(self._active)

    async def shutdown(self, graceful: bool = True) -> None:
        self._shutdown_event.set()
        if not graceful:
            async with self._lock:
                queued = tuple(self._queue)
                self._queue.clear()
                active = tuple(self._active.values())
                for item in queued:
                    item.future.cancel()
                    queue = self._results.pop(item.task_id, None)
                    if queue is not None:
                        queue.put_nowait(None)
                    self._stats["cancelled"] += 1
            for task in active:
                task.cancel()
        if self._worker_task:
            try:
                await self._worker_task
            except asyncio.CancelledError:
                pass
        if not graceful:
            await asyncio.gather(*tuple(self._active.values()), return_exceptions=True)

    def stats(self) -> Dict[str, Any]:
        return {
            **self._stats,
            "queue_size": len(self._queue),
            "active_count": len(self._active),
        }

    async def _worker_loop(self):
        while True:
            task = None
            async with self._lock:
                if self._shutdown_event.is_set() and not self._queue and not self._active:
                    return
                if len(self._active) < self._max_concurrent and self._queue:
                    task = heapq.heappop(self._queue)

                    async def execute(task=task):
                        try:
                            result = await task.handler()
                            task.future.set_result(result)
                            self._stats["completed"] += 1
                        except asyncio.CancelledError:
                            task.future.cancel()
                            self._stats["cancelled"] += 1
                            raise
                        except Exception as error:
                            task.future.set_exception(error)
                            self._stats["failed"] += 1
                        finally:
                            async with self._lock:
                                self._active.pop(task.task_id, None)
                                queue = self._results.pop(task.task_id, None)
                                if queue is not None:
                                    try:
                                        if task.future.cancelled():
                                            await queue.put(None)
                                        elif task.future.exception() is None:
                                            await queue.put(task.future.result())
                                        else:
                                            await queue.put(None)
                                    except Exception:
                                        pass

                    self._active[task.task_id] = asyncio.create_task(execute())
            await asyncio.sleep(0 if task is not None else 0.01)


class AsyncBatchScheduler(BatchScheduler):
    """Async batch scheduler - for continuous batching."""

    def __init__(self, max_batch_size: int = 32, max_wait_ms: int = 10):
        self._max_batch_size = max_batch_size
        self._max_wait_ms = max_wait_ms
        self._pending: Dict[str, asyncio.Queue] = {}
        self._batch_handler: Optional[Callable] = None
        self._processor_task: Optional[asyncio.Task] = None
        self._shutdown = False

    def set_batch_handler(self, handler: Callable) -> None:
        self._batch_handler = handler

    async def register(self, request_id: str, payload: Dict) -> asyncio.Queue:
        queue = asyncio.Queue()
        self._pending[request_id] = queue
        return queue

    async def unregister(self, request_id: str) -> None:
        self._pending.pop(request_id, None)

    async def process_batch(self, batch: list) -> Dict[str, Any]:
        if self._batch_handler is None:
            return {}
        return await self._batch_handler(batch)

    async def start(self):
        if self._processor_task is None or self._processor_task.done():
            self._shutdown = False
            self._processor_task = asyncio.create_task(self._process_loop())

    async def shutdown(self):
        self._shutdown = True
        if self._processor_task:
            self._processor_task.cancel()
            try:
                await self._processor_task
            except asyncio.CancelledError:
                pass

    async def _process_loop(self):
        while not self._shutdown:
            if not self._pending:
                await asyncio.sleep(0.001)
                continue

            batch_items = list(self._pending.items())[:self._max_batch_size]
            if not batch_items:
                await asyncio.sleep(0.001)
                continue

            batch = [{"request_id": rid, **payload} for rid, payload in batch_items]

            try:
                results = await self.process_batch(batch)
                for rid, result in results.items():
                    if rid in self._pending:
                        await self._pending[rid].put(result)
            except Exception as e:
                logger.error(f"Batch processing error: {e}")
                for rid in [item[0] for item in batch_items]:
                    if rid in self._pending:
                        await self._pending[rid].put(None)

            await asyncio.sleep(self._max_wait_ms / 1000)