import asyncio

import pytest

from application.runtime.task_result_aggregator import (
    AggregationReport,
    AggregationStatus,
    RunFinalResultRegistry,
    TaskResultAggregator,
)


def make_report():
    return AggregationReport(
        run_id="run-finalize",
        status=AggregationStatus.READY,
        task_results=(),
        outputs={"T1": "validated output"},
        failures={},
        retryable_task_ids=(),
        can_replan=False,
        plan_version=1,
    )


def test_finalization_failure_does_not_poison_run_registry():
    async def run():
        registry = RunFinalResultRegistry()
        attempts = []

        def fail_once(report):
            attempts.append(report.run_id)
            if len(attempts) == 1:
                raise RuntimeError("conversation persistence unavailable")
            return "final answer"

        with pytest.raises(RuntimeError, match="conversation persistence unavailable"):
            await registry.finalize_once("run-finalize", fail_once, make_report())

        assert await registry.get("run-finalize") is None

        result = await registry.finalize_once("run-finalize", fail_once, make_report())

        assert result.final_answer == "final answer"
        assert result.idempotency_key == "run-finalize:final:v1"
        assert await registry.get("run-finalize") == result
        assert len(attempts) == 2

    asyncio.run(run())


def test_concurrent_finalization_runs_finalizer_once():
    async def run():
        registry = RunFinalResultRegistry()
        started = asyncio.Event()
        release = asyncio.Event()
        calls = []

        async def finalizer(report):
            calls.append(report.run_id)
            started.set()
            await release.wait()
            return "one final answer"

        first = asyncio.create_task(
            registry.finalize_once("run-finalize", finalizer, make_report())
        )
        await started.wait()
        second = asyncio.create_task(
            registry.finalize_once("run-finalize", finalizer, make_report())
        )
        await asyncio.sleep(0)
        release.set()

        first_result, second_result = await asyncio.gather(first, second)

        assert first_result == second_result
        assert first_result.final_answer == "one final answer"
        assert calls == ["run-finalize"]

    asyncio.run(run())


def test_cancelled_finalization_does_not_block_idempotent_retry():
    async def run():
        registry = RunFinalResultRegistry()
        started = asyncio.Event()
        never_release = asyncio.Event()
        calls = []

        async def cancelled_finalizer(report):
            calls.append("cancelled")
            started.set()
            await never_release.wait()
            return "unreachable"

        pending = asyncio.create_task(
            registry.finalize_once("run-finalize", cancelled_finalizer, make_report())
        )
        await started.wait()
        pending.cancel()

        with pytest.raises(asyncio.CancelledError):
            await pending

        assert await registry.get("run-finalize") is None

        result = await registry.finalize_once(
            "run-finalize",
            lambda report: calls.append("retry") or "recovered final answer",
            make_report(),
        )

        assert result.final_answer == "recovered final answer"
        assert calls == ["cancelled", "retry"]
        assert await registry.get("run-finalize") == result

    asyncio.run(run())


def test_finalization_rejects_non_ready_aggregation():
    async def run():
        aggregator = TaskResultAggregator(lambda result_ref: None)
        report = AggregationReport(
            run_id="run-finalize",
            status=AggregationStatus.INCOMPLETE,
            task_results=(),
            outputs={},
            failures={"T1": "missing output"},
            retryable_task_ids=(),
            can_replan=False,
            plan_version=1,
        )

        with pytest.raises(ValueError, match="only a fully validated aggregation"):
            await aggregator.finalize(
                report,
                lambda value: "must not commit",
            )

    asyncio.run(run())
