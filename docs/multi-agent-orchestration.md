# Main Agent + Child Agent Architecture

Every accepted Run follows one execution architecture: a main Agent controls the Run and delegates bounded work to registered child Agents when execution requires a long-running operation or can be decomposed. There is no selectable Single-Agent execution path, no Multi-Agent opt-in switch, and no fallback to the legacy Agent loop.

A simple informational request can be answered directly by the main Agent's Planner. This is a direct-completion outcome inside the same Run lifecycle, not a separate Single-Agent runtime.

## 1. Responsibilities

| Component | Responsibility |
|---|---|
| Host / `AgentRunManager` | Creates the Run, owns its Session association, starts background execution by default, persists state, exposes events and Pending decisions, handles cancellation, and writes one final assistant message. |
| `RuntimeFactory` | Builds the Agent registry, LLM router, Run budgets, Planner, Orchestrator, Dispatcher, Scheduler dependencies, and result aggregator. |
| Main Agent / `AgentRuntime` | Owns the user's goal, the Run lifecycle, the global plan, delegation decisions, supervision, result validation, re-planning, and final response. |
| `PlanningAgent` | Converts the user goal into direct completion, clarification, or a bounded child-Task DAG. It cannot register Agents or tools, grant permissions, or expand capabilities. |
| `MultiAgentOrchestrator` | Validates plans and DAGs, drives dispatch, Pending, validation, aggregation, re-planning, and completion. |
| `AgentTaskDispatcher` | Resolves registered child Agents, validates input/output schemas, checks capability identity and authorization, passes direct dependency results, and normalizes execution outcomes. |
| `TaskDAGScheduler` | Executes ready Tasks concurrently, enforces Run/global/per-Agent concurrency and resource locks, applies retries, blocks failed descendants, resumes Pending Tasks, and propagates cancellation. |
| `TaskResultStore` / `TaskResultAggregator` | Persists bounded Task outputs by reference, validates results, and produces the main Agent's final result. |

## 2. Run flow

```mermaid
flowchart TD
    H[Host accepts Run] --> R[RuntimeFactory creates Runtime]
    R --> M[Main Agent Runtime]
    M --> P[Planner decides and creates plan]
    P --> D{Direct completion or child Tasks?}
    D -->|Direct answer or clarification| F[Main Agent completes Run]
    D -->|One or more child Tasks| V[Validate plan and DAG]
    V --> X[Dispatcher authorizes child Agents]
    X --> S[Scheduler executes ready Tasks]
    S --> W{Pending or active work remains?}
    W -->|Yes| C[Persist Run, DAG, Pending, results, budgets and deadline]
    C --> U[Resume after Task completion or external decision]
    U --> S
    W -->|No| A[Aggregate and validate Task results]
    A --> Q{Required results valid?}
    Q -->|No| RP[Retry or re-plan within policy]
    RP --> V
    Q -->|Yes| F
    F --> Z[Host persists one assistant message]
```

The Host starts background Runs by default. The main Agent's orchestration coroutine awaits child Task results without blocking the HTTP acceptance path. Independent ready Tasks run concurrently. The main Agent does not finalize the Run while required Tasks are still running or Pending.

## 3. Automatic delegation policy

The Planner must create child Tasks for operations that are expected to take time and must return an execution result, even when the work is one indivisible Task. The policy includes:

- Compilation, project builds, packaging and deployment builds.
- Test execution, test suites, static analysis, linting and benchmarking.
- Source-code, document, log and structured-file parsing or analysis.
- Batch conversion, batch processing, indexing and data extraction.
- Long-running retrieval, crawling, downloading and other external operations that must finish before their result can be used.

A single long-running operation is one child Task; two independent Tasks are not required. If work has independent branches, the Planner creates parallel Tasks. If a Task consumes another Task's output, it declares the dependency explicitly.

The main Agent may answer short informational requests directly through Planner completion. It must not claim to have compiled, built, tested, parsed, downloaded or otherwise executed work when no child Task actually performed it. If no suitable registered capability is available, the Planner returns an explicit capability-unavailable outcome; it must not simulate execution.

### Capability execution metadata

Every capability may expose these scheduling hints:

| Field | Meaning |
|---|---|
| `execution_mode` | `normal`, `long_running` or `interactive`. |
| `requires_wait` | Whether the operation requires an external completion result before the main Agent can proceed. |
| `estimated_duration_seconds` | Positive estimated duration used to size a Task deadline. |

MCP tools may declare these values in tool annotations:

- `x-agent-execution-mode`
- `x-agent-requires-wait`
- `x-agent-estimated-duration-seconds`

Skill tools declare the same fields in their manifest. REST capabilities may provide the same metadata in their registered tool definition. Metadata is a planning hint, not authorization: the capability must still be registered, available, permitted and schema-valid.

The Planner treats `execution_mode=long_running`, `requires_wait=true` and a positive estimated duration as strong delegation signals. The Task validator copies the metadata into the child Task and uses the estimate to size its timeout, capped by the server's `max_task_timeout_seconds`. Client-executed Tasks are always marked `long_running` and `requires_wait=true`; local compile/build/test operations require an authorized client `shell` capability.

## 4. Planner and Task contract

The Planner returns one of three outcomes:

1. `completed=true`, `decision_reason=direct_answer`: the main Agent can answer without external execution.
2. `completed=true`, `decision_reason=clarification_required`: one concise question is returned to the user.
3. `completed=false`: a validated plan with one or more child Tasks.

A single long-running Task uses `decision_reason=single_task_delegation`. Parallel work uses `parallel_independent_work`; real dependency chains use `dependency_required`. A capability-unavailable outcome is explicit and is not a fallback to another execution path.

Each Task includes:

| Field | Meaning |
|---|---|
| `task_id` | Unique ID within the Run. |
| `description` | Bounded objective and instructions for the child Agent. |
| `agent_type` | Registered type: `llm`, `rag`, `mcp`, `rest` or `skill`. |
| `dependencies` | Task IDs that must succeed before this Task becomes ready. |
| `output_schema` | Required output contract. |
| `tool_name` / `arguments` | Required for MCP, REST and Skill-backed Tasks. |
| `execution_location` | `server` or `client`; local machine actions must use client execution. |
| `timeout_seconds` | Per-Task timeout bounded by server policy and Run deadline. |
| `execution_mode` | Server-populated `normal`, `long_running` or `interactive` capability mode. |
| `requires_wait` | Server-populated flag indicating an external result is required before the main Agent can proceed. |
| `estimated_duration_seconds` | Server-populated positive estimate used to size the Task deadline. |
| `retry_policy` | Bounded attempts and backoff. |
| `priority` | Scheduling priority. |
| `resource_tags` | Resource-lock scopes only; do not use them as operation labels. |
| `model_id` | Optional model from the server allowlist. |
| `required` | Whether failure invalidates the Run goal. |

The server validates task count, dependencies, DAG depth, schemas, timeouts, Agent allowlists, capability bindings, authorization, budgets and resource constraints. Planner output is untrusted input. It cannot create an Agent, add a tool, grant a permission, expand the capability registry, or read another Task's private context.

## 5. Child Agent isolation and result handling

The main Agent retains the original goal, global plan, dependency graph, Run budgets, overall deadline and final-response responsibility.

Each child Agent receives only:

- Its validated Task input.
- A read-only ContextSnapshot.
- Outputs from its direct successful dependencies.
- Its own isolated `task_context` and `private_context`.
- The capability and permission bindings required for that Task.

A child Agent cannot modify Conversation state, set the Run's final status, submit the final assistant message, or bypass the main Agent.

The main Agent consumes TaskResult records and checks completeness, schema validity, source identity, conflicts, quality and side-effect state. It may continue with ready Tasks, retry safe failures, re-plan unfinished work or complete the Run. Only the main Agent completes the Run.

## 6. Task and Run lifecycle

Task states include `pending`, `ready`, `running`, `waiting_human`, `waiting_client`, `succeeded`, `failed`, `cancelled` and `skipped`.

A dependent Task becomes ready only after every direct dependency succeeds. Independent branches may continue while another branch is Pending. Pending records are bound to `run_id`, `session_id`, `task_id`, `agent_name`, `pending_id` and `execution_id`. Duplicate callbacks are handled idempotently.

The Host projects the Run to `running`, `waiting_human`, `waiting_client`, `replanning`, `completed`, `partial_success`, `failed` or `cancelled`. Task events include queue, start, completion, failure, retry, dependency wait, resource wait, Pending and cancellation events.

## 7. Recovery and cancellation

The orchestration Run snapshot stores:

- Serialized DAG and Task states.
- Plan version, replan count and validation-repair count.
- Pending registry records.
- Successful Task result snapshots.
- LLM and ToolCallBudget usage.
- Remaining timeout and absolute deadline.

Host takeover rebinds the same main Agent orchestration dependencies, restores the Run budget and deadline, reconciles Pending records and Task execution leases, and resumes safe work. Completed Task results are restored rather than re-executed. A stale worker cannot write after its Run owner or Task lease epoch has been superseded.

Run cancellation and deadline expiry cancel the Scheduler and all active child Tasks, reconcile Pending records, and clean up resources. Non-idempotent writes with uncertain outcomes remain blocked until explicitly reconciled. They are never automatically replayed or hidden by re-planning.

The Host accepts only compatible orchestration snapshots for active Run takeover. Legacy Single-Agent step snapshots and Pending continuations fail closed; they are not converted into a second execution path.

## 8. Failure and safety policy

| Condition | Behavior |
|---|---|
| Planner, Orchestrator, Dispatcher or Scheduler unavailable | Run fails or enters an explicitly recoverable state; never switch to the legacy Agent loop. |
| No suitable capability for requested execution | Return an explicit capability-unavailable result. |
| Permission denial or revoked capability | Fail closed; do not re-plan around authorization. |
| Budget exhausted | Stop the affected Run or Task; do not grant a fresh budget through recovery. |
| Transient provider fault | Retry only within the Task retry policy and only when side effects are safe. |
| Required Task permanently fails | Re-plan only within the Run replan budget. |
| Optional Task fails | Apply the optional-task policy and expose partial success when appropriate. |
| Non-idempotent write outcome uncertain | Require explicit reconciliation; never replay automatically. |
| Invalid or incompatible recovery snapshot | Fail closed. |

Tool-backed Tasks must bind `capability_id`, `tool_name`, capability kind and permission to a capability registered for the Run. Authorization is rechecked at dispatch and at the actual tool-call boundary. Human approval, client capability checks and Provider fencing remain mandatory.

For external writes, Run owner fencing, Task lease fencing and Provider resource fencing are separate protections. A Provider is protected against stale writes only when it atomically checks the supplied fencing identity at its own side-effect commit boundary. See [Provider fencing contract](provider-fencing-contract.md).

## 9. Configuration and API

The main Agent orchestration path is mandatory. There is no `AGENT_MULTI_AGENT_ORCHESTRATION_ENABLED`, `enable_multi_agent_orchestration`, `single_agent` request mode or `allow_single_agent_fallback`.

Server-side limits include:

- `AGENT_ORCHESTRATION_MAX_TASKS`
- `AGENT_ORCHESTRATION_MAX_PARALLEL_TASKS`
- `AGENT_ORCHESTRATION_MAX_PARALLEL_PER_AGENT`
- `MAX_AGENT_TASK_CONCURRENCY_GLOBAL` (default 8; shared across Hosts only with the Redis global-concurrency backend)
- `MAX_LLM_CONCURRENCY_GLOBAL` (default 2; shared across Hosts only with the Redis global-concurrency backend)
- `AGENT_ORCHESTRATION_ALLOWED_AGENTS`
- `AGENT_ORCHESTRATION_MAX_REPLANS`
- `AGENT_ORCHESTRATION_MAX_VALIDATION_REPAIRS`
- `AGENT_ORCHESTRATION_TOTAL_TIMEOUT_SECONDS`
- `AGENT_RUN_TIMEOUT_SECONDS`

A Run request may restrict the server's Agent allowlist and task count. Task concurrency and per-Agent concurrency are server-only settings and cannot be overridden by the request. `RunRequest` no longer exposes `start_agent`; `OrchestrationRequestPolicy` accepts neither an execution mode nor concurrency fields. Unknown fields are rejected by the request schema.

`AGENT_ORCHESTRATION_VERIFICATION_ENABLED` optionally enables Task output verification. If enabled, the verification Agent must be available; verifier failure or budget exhaustion blocks aggregation rather than silently accepting an unverified result.

Task concurrency defaults to 4 tasks per Run and 2 concurrent Tasks per Agent. The global Task ceiling defaults to 8 and the global LLM-call ceiling defaults to 2. These limits are independent: the Task ceiling bounds active child-task execution, while the LLM ceiling bounds calls into the configured model service. Saturated limits queue work rather than rejecting it. Run events report queue reasons such as `run_task_concurrency`, `agent_task_concurrency`, `global_task_concurrency`, and `global_llm_concurrency`. `task_wait_completed` and `llm_wait_completed` include the observed `wait_ms` when a global limiter actually queued the work. Resource-lock waits are reported separately as `resource_lock`; they indicate mutual exclusion, not GPU or memory pressure. All concurrency values are changed only in the server deployment configuration.
 
## 10. Operational checks

When diagnosing a Run, inspect in this order:

1. Main Agent's `orchestration_decisions` and Planner `decision_reason`.
2. Current plan version and Task DAG.
3. Child Task state, dependency edges, timeout, retry count and execution metadata.
4. Capability registration, permission binding and tool identity.
5. Pending records and client availability.
6. Run budget, Task budget, absolute deadline and resource locks.
7. TaskResult validation, aggregation and final submission state.

A Run marked `completed` must have a main-Agent final result produced after the required child Tasks and aggregation checks. Task events or child outputs alone are not a final Conversation message.
