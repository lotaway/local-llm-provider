import asyncio
import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Awaitable, Callable, Optional

from constants import (
    TTS_REGRESSION_HOUR_UTC,
    TTS_REGRESSION_MINUTE_UTC,
    TTS_REGRESSION_RETRY_DELAY_SECONDS,
)

logger = logging.getLogger(__name__)

TASK_ID = "tts_daily_regression"


class TTSRegressionScheduler:
    def __init__(
        self,
        runner: Callable[[], Awaitable[Any]],
        task_scheduler: Optional[Any] = None,
        hour_utc: int = TTS_REGRESSION_HOUR_UTC,
        minute_utc: int = TTS_REGRESSION_MINUTE_UTC,
        retry_delay_seconds: float = TTS_REGRESSION_RETRY_DELAY_SECONDS,
        clock: Optional[Callable[[], datetime]] = None,
    ) -> None:
        self._runner = runner
        self._task_scheduler = task_scheduler
        self._hour_utc = hour_utc
        self._minute_utc = minute_utc
        self._retry_delay_seconds = retry_delay_seconds
        self._clock = clock or self._utc_now
        self._task: Optional[asyncio.Task] = None
        self._running = False

    @staticmethod
    def _utc_now() -> datetime:
        return datetime.now(timezone.utc)

    def attach_task_scheduler(self, task_scheduler: Optional[Any]) -> None:
        self._task_scheduler = task_scheduler

    async def start(self) -> None:
        if self._task is None or self._task.done():
            self._running = True
            self._task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        self._running = False
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                self._task = None
                return
        self._task = None

    async def run_once(self) -> Any:
        if self._task_scheduler is None:
            return await self._runner()
        queue = await self._task_scheduler.submit(TASK_ID, self._runner)
        return await queue.get()

    async def _loop(self) -> None:
        while self._running:
            await asyncio.sleep(self._seconds_until_next_run())
            if not self._running:
                return
            await self._run_with_retry()

    def _seconds_until_next_run(self) -> float:
        now = self._clock()
        target = now.replace(hour=self._hour_utc, minute=self._minute_utc, second=0, microsecond=0)
        if target <= now:
            target += timedelta(days=1)
        return (target - now).total_seconds()

    async def _run_with_retry(self) -> Any:
        for attempt in range(2):
            try:
                return await self.run_once()
            except Exception as error:
                logger.warning(
                    "tts_regression_failed",
                    extra={"attempt": attempt + 1, "error": type(error).__name__},
                )
                if attempt == 0:
                    await asyncio.sleep(self._retry_delay_seconds)
        return None
