# Multi-Agent Orchestration

## Scope and defaults

Multi-Agent Orchestration runs several registered Task Agents inside one Agent Host Run. Tasks share the Run identity and immutable Conversation ContextSnapshot, but each task receives isolated task context and Agent private context. A DAG dependency is the only scheduling dependency; task completion order does not define result meaning.

The feature is disabled by default. When disabled, the existing single-Agent Runtime loop is unchanged. When enabled, the Planner may still return a completed answer or a single-Agent fallback instead of a DAG. Authorization and schema failures are fail-closed and are never converted into a normal-path fallback.

## Runtime responsibilities

| Component | Responsibility |
| --- | --- |
| Agent Host | Owns Session/Run identity, authorization, persistence, pending callbacks and final Conversation message |
| RuntimeFactory | Builds Run-scoped Agents, model and tool budgets, policy, Dispatcher and Orchestrator |
| AgentRuntime | Selects the execution path, passes the original goal and current input, maps orchestration outcomes to RuntimeStatus |
| Planning Agent | Produces a structured plan using only the server-provided Agent and capability allowlists |
| MultiAgentOrchestrator | Validates the plan and coordinates planning, dispatch, wait, resume, replan and completion phases |
| AgentTaskDispatcher | Resolves registered Agents, validates task input and authorization, isolates task context, executes Agents and stores normalized TaskResults |
| TaskDAGScheduler | Schedules ready tasks, enforces concurrency, timeout, retry, cancellation and Pending transitions |
| TaskResultAggregator | Loads result references, validates output schema and quality, detects incomplete results and finalizes once |
| TaskObservability | Records task and Run lifecycle events, status snapshots and metrics |

## Execution sequence

```mermaid
flowchart TD
    A[Agent Host accepts Run] --> B[RuntimeFactory assembles Run Runtime]
    B --> C[AgentRuntime receives original goal and ContextSnapshot]
    C --> D{Multi-Agent enabled and eligible?}
    D -->|No| E[Existing single-Agent loop]
    D -->|Yes| F[Planning Agent generates structured plan]
    F --> G{Plan valid and useful?}
    G -->|No, safe fallback| E
    G -->|Authorization or policy violation| X[Fail closed]
    G -->|Yes| H[Orchestrator validates DAG]
    H --> I[TaskDAGScheduler selects ready tasks]
    I --> J[Dispatcher executes registered Task Agents]
    J --> K{Tasks waiting?}
    K -->|Yes| L[Persist DAG, result references and Pending records]
    L --> M[Resume only the selected Task]
    M --> I
    K -->|No| N[Aggregate and validate outputs]
    N --> O{Complete and valid?}
    O -->|No, retry/replan budget remains| P[Replan unresolved work, preserve successful tasks]
    P --> H
    O -->|No budget or unsafe side effect| X
    O -->|Yes| Q[Orchestrator completes Run]
    Q --> R[Agent Host commits one assistant Conversation message]
```

## Task execution contract

A plan task identifies a registered Agent, structured input, input/output schemas, dependencies, priority, timeout, retry policy, resource tags and a `required` flag. Required tasks default to true; an optional task failure is recorded but does not block a valid final answer. Any uncertain external side effect blocks finalization regardless of that flag. The Planner cannot register an Agent, create a new tool, modify permissions or widen the Run's capability set.
A task may set `verify_output: true` to request one independent final-result check by the registered Verification Agent. Verification runs before the idempotent final-result commit; a missing or rejecting verifier fails the Run closed. Tasks without this flag do not incur an additional verification LLM call.

Each Task Agent receives:
- Its own task input and mutable task context.
- A read-only shared ContextSnapshot and the minimum Run identity/capability metadata.
- Its own private context copy; updates are committed through the Dispatcher for that Agent only.
- Results for explicitly declared upstream dependencies, keyed by task ID and wrapped as untrusted data.
- The shared Run LLM budget, model router and tool-call budget.

Task Agents do not mutate the parent RuntimeState, Conversation, other task contexts or another Agent's private context. Only the Orchestrator/AgentRuntime completion path can provide the final Run answer. The Agent Host remains the only component that commits the final assistant message to Conversation.

## Lifecycle and state mapping

Task states are `pending`, `ready`, `running`, `waiting_human`, `waiting_client`, `succeeded`, `failed`, `cancelled` and `skipped`.

| DAG condition | Run status |
| --- | --- |
| Tasks are executing | `running` |
| One or more tasks await human approval | `waiting_human` |
| No human approval is pending and one or more tasks await client execution | `waiting_client` |
| All required task outputs pass aggregation | `completed` |
| Non-recoverable task, aggregation, authorization or deadline failure | `failed` |
| Explicit Run cancellation | `cancelled` |

A Run can contain multiple Pending tasks, including a mixture of human and client Pending. The Host exposes one current top-level pending payload for compatibility and a complete safe `pending_tasks` summary for task correlation. Decision and client-result callbacks must identify the matching pending/execution ID; the scheduler resumes only that task. Other Pending records and blocked dependents remain unchanged.

## Recovery and side effects

At a waiting checkpoint, the Run snapshot stores:
- DAG schema version, plan version and task states.
- Pending Registry records bound to run_id, task_id, agent_name and execution subject.
- Successful Task output records required for aggregation and dependency resumption. Values are serialized with sensitive-data redaction and size limits.
- The absolute orchestration deadline.

Recovery creates a new Runtime, Agent Registry, Dispatcher and Orchestrator. It restores validated data and Pending records, never Python Agent instances, MCP transports, Skill processes or client connections. A completed task result is restored with its original task/result identity so dependent work can resume without rerunning the successful task.

A task with uncertain or committed external side effects is not automatically replayed by replanning. Non-idempotent write operations continue to require the existing approval and outcome-confirmation protocol. A replan preserves successful tasks and their result references; new tasks are validated against the current Agent allowlist and capability policy before dispatch.

## Configuration

| Environment variable | Default | Purpose |
| --- | ---: | --- |
| `AGENT_MULTI_AGENT_ORCHESTRATION_ENABLED` | `false` | Enable multi-Agent orchestration |
| `AGENT_ORCHESTRATION_MAX_TASKS` | `12` | Maximum tasks in one plan |
| `AGENT_ORCHESTRATION_MAX_PARALLEL_TASKS` | `4` | Maximum concurrent tasks per Run |
| `AGENT_ORCHESTRATION_MAX_PARALLEL_PER_AGENT` | `2` | Maximum concurrent tasks targeting one Agent |
| `AGENT_ORCHESTRATION_MAX_REPLANS` | `1` | Maximum replan count |
| `AGENT_ORCHESTRATION_TOTAL_TIMEOUT_SECONDS` | `300` | Absolute orchestration deadline, including Pending wait and resume |
| `MAX_AGENT_TASK_CONCURRENCY_PER_RUN` | `4` | Scheduler default per-Run concurrency |
| `MAX_AGENT_TASK_CONCURRENCY_GLOBAL` | `32` | Process-wide task concurrency |
| `MAX_TOOL_CALLS_PER_RUN` | `100` | Shared Run tool-call budget |

The existing LLM request/token/concurrency/cost policy is shared by Planner and Task Agents. Replanning and verification do not create a new budget. Limits are validated and bounded server-side. Multi-Agent remains opt-in; disable it to return to the existing single-Agent execution path.

## API and events

All task endpoints require the same Run owner/client authorization as the Run endpoint.

- `GET /v1/agents/runs/{run_id}/tasks`: safe DAG/task status projection.
- `GET /v1/agents/runs/{run_id}/events`: cursor-based lifecycle events; use `after` with `since` for reconnect.
- `GET /v1/agents/runs/{run_id}/events/stream`: Server-Sent Events stream.
- `GET /v1/agents/runs/{run_id}/task-metrics`: Run task metrics.

Lifecycle events include task queued/start/wait/complete/fail/cancel, dependency/resource wait, retry, plan created/revised, optional verification started/completed/failed and Run completed/failed/cancelled. Event metadata is allowlisted. Events do not contain hidden prompts, model reasoning, private context, raw tool arguments or credentials. Clients should ignore unknown event types for forward compatibility and use `event_id` as the reconnect cursor.

## Security and failure policy

- Agent names are selected from the Run's server-built allowlist; Dispatcher independently checks the Agent descriptor and delegation flag.
- Tool calls still pass through the existing tool registry, capability checks, PermissionManager, HITL and client identity checks.
- Task input, ContextSnapshot, upstream outputs, retrieved data and tool output are untrusted model input.
- Non-shared task context uses an explicit allowlist for current-round input, planning feedback/prior plan, session files and safe tool/skill results; runtime registries, provider credentials, permission-manager objects, model routers and other Run internals are never copied into task context.
- A planner authorization violation is a hard failure, not a fallback trigger.
- Agent/provider failures are retried only within the task retry policy. Uncertain external side effects are not automatically retried.
- Replanning is bounded, preserves successful tasks, receives completed output references and is rejected if it attempts to repeat a completed write operation.
- Run cancellation and the absolute deadline propagate to scheduler tasks and Pending records. Resource cleanup is awaited by the existing Runtime/Host lifecycle.

## Operational checks

1. Keep `AGENT_MULTI_AGENT_ORCHESTRATION_ENABLED=false` during initial rollout.
2. Enable for a controlled client cohort and verify at least two independent tasks overlap in the task event stream.
3. Verify dependency tasks start only after upstream success and can read only their declared upstream outputs.
4. Exercise human and client Pending independently, including a mixed Pending Run and restart recovery.
5. Confirm the Run emits one final assistant Conversation message, with no intermediate Pending response committed as a final answer.
6. Monitor task failure/retry rate, replan count, queue wait, task duration, LLM/token/tool budgets, deadline failures and pending age.
7. Roll back by setting the feature flag to false for new Runs. Existing waiting Runs should be resumed or cancelled through their original Run lifecycle, not silently restarted as a new Run.

## Acceptance criteria

- Two or more registered Task Agents can execute independent tasks concurrently.
- Dependency tasks wait for upstream success and receive structured upstream results.
- Human and client Pending tasks can coexist and resume independently, including after a waiting Run is restored.
- Successful tasks are not rerun during a bounded replan.
- Run and task status projections are owner-scoped and do not expose private execution data.
- Task events are available through the existing callback and Host event APIs.
- Global, per-Run, per-Agent, LLM, tool-call and deadline limits are enforced.
- Only one final assistant message is committed for a completed Run.
