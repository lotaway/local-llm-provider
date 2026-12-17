from dataclasses import dataclass
from typing import Any, Callable

from application.runtime.task_dag_scheduler import TaskDAGScheduler, TaskDAGExecution
from application.runtime.task_result_aggregator import (
    AggregationReport,
    AggregationStatus,
    RunFinalResult,
    TaskResultAggregator,
)
from domain.runtime.task_dag import AgentTaskDAG


@dataclass(frozen=True, slots=True)
class OrchestrationResult:
    execution: TaskDAGExecution
    aggregation: AggregationReport
    final_result: RunFinalResult | None = None


class MultiAgentOrchestrator:
    def __init__(
        self,
        scheduler: TaskDAGScheduler,
        dispatcher,
        aggregator: TaskResultAggregator,
    ):
        if not isinstance(scheduler, TaskDAGScheduler):
            raise TypeError("scheduler must be a TaskDAGScheduler")
        if not callable(getattr(dispatcher, "execute", None)):
            raise TypeError("dispatcher must provide an execute method")
        if not isinstance(aggregator, TaskResultAggregator):
            raise TypeError("aggregator must be a TaskResultAggregator")
        self.scheduler = scheduler
        self.dispatcher = dispatcher
        self.aggregator = aggregator

    async def execute(
        self,
        dag: AgentTaskDAG,
        finalizer: Callable[[AggregationReport], Any] | None = None,
        plan_version: int = 1,
        replan_count: int = 0,
    ) -> OrchestrationResult:
        if not isinstance(dag, AgentTaskDAG):
            raise TypeError("dag must be an AgentTaskDAG")
        execution = await self.scheduler.execute(dag, self.dispatcher.execute)
        aggregation = await self.aggregator.aggregate(dag=execution.dag, plan_version=plan_version, replan_count=replan_count)
        final_result = None
        if aggregation.status == AggregationStatus.READY and finalizer is not None:
            final_result = await self.aggregator.finalize(aggregation, finalizer)
        return OrchestrationResult(execution, aggregation, final_result)

    async def cancel(self, run_id: str, dag: AgentTaskDAG | None = None):
        return await self.scheduler.cancel_run(run_id, dag)

    def load_output(self, result_ref: str):
        loader = getattr(self.dispatcher, "load_output", None)
        if not callable(loader):
            raise RuntimeError("dispatcher does not provide a result loader")
        return loader(result_ref)
