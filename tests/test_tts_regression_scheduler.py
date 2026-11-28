import asyncio
from datetime import datetime, timezone

from services.tts_regression_scheduler import TASK_ID, TTSRegressionScheduler


async def _runner():
    return "done"


class _FakeTaskScheduler:
    def __init__(self):
        self.submitted = []

    async def submit(self, task_id, handler):
        queue = asyncio.Queue(maxsize=1)
        self.submitted.append((task_id, handler))
        await queue.put(await handler())
        return queue


def test_run_once_uses_the_shared_scheduler_when_available():
    task_scheduler = _FakeTaskScheduler()
    scheduler = TTSRegressionScheduler(_runner, task_scheduler=task_scheduler)

    assert asyncio.run(scheduler.run_once()) == "done"
    assert task_scheduler.submitted[0][0] == TASK_ID


def test_run_once_runs_directly_without_a_shared_scheduler():
    scheduler = TTSRegressionScheduler(_runner)

    assert asyncio.run(scheduler.run_once()) == "done"


def test_seconds_until_next_run_targets_the_next_utc_slot():
    clock = lambda: datetime(2026, 11, 28, 3, 5, tzinfo=timezone.utc)
    scheduler = TTSRegressionScheduler(_runner, clock=clock)

    assert scheduler._seconds_until_next_run() == 23 * 3600 + 55 * 60


def test_run_with_retry_recovers_from_one_failure():
    attempts = []

    async def flaky():
        attempts.append(1)
        if len(attempts) == 1:
            raise RuntimeError("temporary")
        return "done"

    scheduler = TTSRegressionScheduler(flaky, retry_delay_seconds=0)

    assert asyncio.run(scheduler._run_with_retry()) == "done"
    assert len(attempts) == 2


def test_task_scheduler_can_be_attached_after_startup():
    scheduler = TTSRegressionScheduler(_runner)
    shared = _FakeTaskScheduler()

    scheduler.attach_task_scheduler(shared)

    assert asyncio.run(scheduler.run_once()) == "done"
    assert shared.submitted[0][0] == TASK_ID


def test_start_and_stop_manage_the_background_task():
    scheduler = TTSRegressionScheduler(_runner)

    async def scenario():
        await scheduler.start()
        started = scheduler._task is not None
        await scheduler.stop()
        return started, scheduler._task

    assert asyncio.run(scenario()) == (True, None)
