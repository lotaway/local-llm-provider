# Agent Task DAG Domain Model

## Responsibilities

- AgentTask represents one unit of work inside a Run; it is not a Session, Run, or independent AgentRuntime.
- AgentTaskDAG owns task identity and dependency topology for one Run.
- Task results are referenced through result_ref and remain separate from the Run final result.
- The domain model does not execute Agents, call tools, persist records, or grant permissions.

## Task contract

Each task contains task_id, run_id, agent_name, input, dependencies, status, result_ref, error, retry_count, priority, timeout_seconds, retry_policy, resource_tags, input_schema, created_at, started_at, and finished_at.

All timestamps are timezone-aware. Task IDs are unique within a DAG, all tasks belong to the DAG run, dependencies must reference existing tasks, and self-dependencies and duplicate edges are rejected. The graph must be acyclic.

The input schema is carried with the task. The application layer supplies the registered Agent set and an input validator, keeping the domain independent of specific Agent registries or schema libraries.

## State machine

- pending -> ready | cancelled | skipped
- ready -> running | cancelled | skipped
- running -> waiting_human | waiting_client | succeeded | failed | cancelled
- waiting_human -> running | failed | cancelled
- waiting_client -> running | failed | cancelled
- failed -> ready only while retry attempts remain
- succeeded, cancelled, and skipped are terminal

A failed transition requires a classified error string and increments retry_count. A successful transition may attach a result_ref. started_at is set on the first running transition; finished_at is set on terminal completion.

## Scheduling contract

ready_tasks returns pending or ready tasks whose dependencies are all succeeded. A task whose dependency is waiting, failed, cancelled, or skipped is not eligible. Scheduler policy for propagating blocked dependencies, resource availability, fairness, and concurrency is implemented in a later application task.
