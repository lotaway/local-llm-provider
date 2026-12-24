import asyncio
from typing import Callable, Awaitable, cast
import os
from collections import deque


class Scheduler[_T]:
    def __init__(
        self,
        handler: Callable[[list], Awaitable[dict]],
        max_batch=int(os.getenv("MAX_BATCH", 4)),
    ):
        if isinstance(max_batch, bool) or not isinstance(max_batch, int) or max_batch < 1:
            raise ValueError("max_batch must be a positive integer")
        self.handler = handler
        self.max_batch = max_batch
        self.waiting = cast(deque[tuple[int, _T, asyncio.Queue]], deque())
        self.running = {}
        self.lock = asyncio.Lock()

    async def register(self, payload):
        q = asyncio.Queue()
        async with self.lock:
            rid = id(q)
            self.waiting.append((rid, payload, q))
            self.running[rid] = q
        return rid, q

    async def quit(self, rid: int):
        async with self.lock:
            for item in self.waiting:
                if item[0] == rid:
                    self.waiting.remove(item)
                    break
            self.running.pop(rid, None)

    async def loop(self):
        while True:
            await asyncio.sleep(0)
            batch = []
            async with self.lock:
                while self.waiting and len(batch) < self.max_batch:
                    batch.append(self.waiting.popleft())
            if not batch:
                await asyncio.sleep(0.01)
                continue

            try:
                out = await self.handler(batch)
                if not isinstance(out, dict):
                    raise TypeError("scheduler handler must return a dict")
            except Exception as error:
                for rid, _, queue in batch:
                    if rid not in self.running:
                        continue
                    await queue.put(error)
                    async with self.lock:
                        self.running.pop(rid, None)
                continue

            requeue_list = []
            for rid, payload, queue in batch:
                if rid not in self.running:
                    continue
                token = out.get(rid)
                await queue.put(token)
                if token is None:
                    async with self.lock:
                        self.running.pop(rid, None)
                else:
                    requeue_list.append((rid, payload, queue))

            if requeue_list:
                async with self.lock:
                    self.waiting.extend(
                        item for item in requeue_list if item[0] in self.running
                    )
