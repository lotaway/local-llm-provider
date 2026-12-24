# Multi-Agent Orchestration

This document describes the current implementation in `AgentRuntime`, `RuntimeFactory`, and the orchestration runtime. Multi-Agent orchestration is opt-in; the default remains the existing single-Agent execution path.

## 1. Runtime responsibilities

| Component | Responsibility |
|---|---|
| Host / `AgentRunManager` | Creates a Run, binds it to a Session, persists status and recovery snapshots, writes the final Conversation message once, and exposes decisions, client results, cancellation and event queries. |
| `RuntimeFactory` | Registers Agents, builds the LLM router and shared Run budgets, constructs the Planner, Orchestrator, Dispatcher and result aggregator, then binds them to each Run. |
| `AgentRuntime` | Owns the Run lifecycle. It selects the single-Agent or orchestration path, enters Pending states, resumes work and commits one final result. |
| Planner / `PlanGenerator` | Converts the user goal into a bounded plan. It does not execute Tasks and cannot add Agents or tools to the server registry. |
| `MultiAgentOrchestrator` | Validates the plan and DAG, tracks plan/replan versions and drives dispatch, validation, aggregation and completion. |
| `AgentTaskDispatcher` | Resolves registered Agent bindings, validates input/output schemas, checks capability identity and authorization, loads direct dependency outputs and normalizes Agent outcomes. |
| `TaskDAGScheduler` | Executes ready Tasks, enforces Run/global/per-Agent concurrency, retries safe failures, skips blocked descendants, resumes Pending Tasks and propagates cancellation. |
| `TaskResultStore` / `TaskResultAggregator` | Persists bounded Task outputs by result reference and aggregates terminal Task outputs into one Run result. |

### Execution flow

```mermaid
flowchart TD
    H[Host creates Run] --> R[RuntimeFactory builds Runtime]
    R --> A[AgentRuntime.initialize_run]
    A --> P{Orchestration enabled?}
    P -- No --> S[Single-Agent path]
    P -- Yes --> PL[Planner generates bounded plan]
    PL --> V[Orchestrator validates plan and DAG]
    V --> D[Dispatcher authorizes and resolves Agents]
    D --> Q[TaskDAGScheduler executes ready Tasks]
    Q --> W{Pending Tasks?}
    W -- Yes --> C[Persist Run, DAG, Pending and budget snapshot]
    C --> U[Human decision or client result]
    U --> Q
    W -- No --> F[Failure policy and dependency checks]
    F --> G[Aggregate terminal Task outputs]
    G --> Z[AgentRuntime commits one final result]
    S --> Z
    Z --> M[Host writes one final assistant message]
```

## 2. Planner output contract

The Planner chooses one of three outcomes: direct completion, clarification, or a validated multi-Task plan. For a directly answerable request it returns `completed=true`, `clarification_required=false` and `final_answer`. If a critical input is missing, it returns `completed=true`, `clarification_required=true` and one concise question in `final_answer`; the Runtime surfaces that question as the Run's final assistant response instead of discarding it and falling through to QA. A multi-Task plan is reserved for genuinely decomposable work with meaningful parallel benefit.

A clarification outcome is returned without creating a DAG:

```json
{
  "completed": true,
  "clarification_required": true,
  "final_answer": "Which deployment environment should I target?"
}
```

A Task entry uses the following fields:

| Field | Meaning |
|---|---|
| `task_id` | Unique ID within the Run. |
| `agent_type` | Registered Agent type such as `llm`, `rag`, `mcp`, `figma` or `skill`. |
| `description` | Task objective and execution instructions. |
| `input` | Bounded JSON input passed to the Agent. |
| `dependencies` | Task IDs that must succeed before this Task becomes ready. |
| `input_schema` / `output_schema` | JSON Schema contracts checked by the Dispatcher. |
| `timeout_seconds` | Per-Task timeout. |
| `retry_policy` | Bounded retry count and backoff. |
| `priority` / `resource_tags` | Scheduling hints. |
| `capability_id`, `tool_name`, `permission` | Required together for tool-backed execution; each must match a capability registered for the Run. |

Example:

```json
{
  "completed": false,
  "plan": [
    {
      "task_id": "T1",
      "agent_type": "rag",
      "description": "Retrieve source material",
      "input": {"query": "target topic"},
      "dependencies": [],
      "timeout_seconds": 60,
      "input_schema": {"type": "object"},
      "output_schema": {"type": "object"}
    },
    {
      "task_id": "T2",
      "agent_type": "llm",
      "description": "Synthesize the retrieved material",
      "input": {"goal": "produce a concise synthesis"},
      "dependencies": ["T1"],
      "timeout_seconds": 60,
      "input_schema": {"type": "object"},
      "output_schema": {"type": "object"}
    }
  ]
}
```

The server validates the plan against the registered Agent allowlist, DAG constraints, task count, timeouts, schemas and capability registry. Planner output is untrusted input. A plan cannot register a new Agent, create a capability, grant a permission or access another Task's private context.

## 3. Task and Run state

### Task states

| State | Meaning |
|---|---|
| `pending` | Created but not yet ready. |
| `ready` | All direct dependencies succeeded and the Task can be dispatched. |
| `running` | Agent execution is active. |
| `waiting_human` | Execution requires a human decision. |
| `waiting_client` | Execution is delegated to a connected client. |
| `succeeded` | Output passed validation and was stored under a result reference. |
| `failed` | Execution failed and retry/replan policy must be evaluated. |
| `cancelled` | Run cancellation stopped the Task. |
| `skipped` | The Task was not run, usually because a required dependency failed. |

A dependent Task becomes ready only after every direct dependency succeeds. Independent branches continue while another branch is Pending. A Task receives only its direct dependencies' validated outputs.

### Run status projection

The Host projects orchestration phase and Task states to these public statuses:

- `running`
- `waiting_human`
- `waiting_client`
- `replanning`
- `completed`
- `partial_success`
- `failed`
- `cancelled`

The AgentRuntime lifecycle also exposes `max_iterations` for the legacy single-Agent path.

### Pending expiry projection

Run status projection evaluates each orchestration Task against its Pending record. An expired Pending is exposed as a failed Task with the safe error summary `pending_expired`; a claimed Pending interrupted by Host recovery is exposed as `pending_interrupted`; a cancelled Pending is exposed as cancelled. Other active Pending Tasks remain waiting and are not hidden by an expired sibling. The projection is derived from the persisted Pending snapshot and expiry timestamp, so it also remains accurate before a recovered Runtime is rehydrated.

After Host restart, the restored Runtime rebinds its Orchestrator, Dispatcher and ResultAggregator before Pending recovery begins. When a Run is resumed, AgentRuntime reconciles all restored Pending records into the DAG before handling the selected decision. Expired or interrupted Tasks are transitioned to failed, cancelled records to cancelled, and uncertain side effects remain marked uncertain. The Scheduler then continues dispatching ready independent branches while still-active Pending Tasks remain waiting. An expired callback cannot authorize or replay its Task; if no active Pending remains, the callback path triggers reconciliation and DAG continuation instead of leaving the Run indefinitely waiting.

## 4. Pending, recovery and idempotency

A Pending record is bound to `run_id`, `session_id`, `task_id`, `agent_name`, `pending_id` and `execution_id`. A decision or client result must match the active Pending record. Duplicate callbacks are handled idempotently. With `AGENT_RUN_STORE_BACKEND=redis`, Run acceptance also reserves `(owner_id, session_id, idempotency_key)` atomically with the request fingerprint. A matching concurrent request receives an in-progress conflict; a committed reservation resolves to its accepted Run ID. A different fingerprint for the same scope is rejected. Uncommitted reservations are token-released on acceptance failure and expire after `RUN_IDEMPOTENCY_RESERVATION_LEASE_SECONDS`. The Redis Client Registry also shares registered capabilities and online/offline state; heartbeat and expiry transitions are atomic, and an expired client must re-register before delegated client execution.

The versioned orchestration recovery snapshot stores:

- Serialized DAG and Task outcomes.
- Pending registry records.
- Successful Task output snapshots.
- LLM request/token/cost usage and shared ToolCallBudget usage.
- `plan_version`, `replan_count` and `validation_repair_count`.
- Remaining Run deadline.

On recovery, the runtime restores the original budget limits and usage before resuming. A changed budget policy or a snapshot that cannot prove existing usage fails closed instead of granting a fresh allowance. A restored Run does not receive a new full deadline or replan allowance.

The Run Store supports a local JSON file or a Redis backend with per-Run atomic compare-and-set versions. Redis prevents stale snapshot writes from silently overwriting a newer version. With the Redis backends enabled, idempotency reservations, Client Registry, active Run admission and global Task/LLM concurrency are shared through Redis. The Redis Run Store refreshes newer Run snapshots and Session latest pointers on reads. With Redis resource locks enabled, Run mutations and Session acceptance acquire distributed resource leases and refresh the snapshot after acquiring the lease. Multiple independent single-process Host instances can share these backends only when `AGENT_RUN_STORE_BACKEND`, `RUN_ADMISSION_BACKEND`, `RESOURCE_LOCK_BACKEND`, `GLOBAL_CONCURRENCY_BACKEND` and `RUN_QUOTA_BACKEND` are all set to `redis`, and each instance registers a unique `AGENT_HOST_WORKER_ID` with a direct root `AGENT_HOST_PUBLIC_URL` and the same `AGENT_HOST_INTERNAL_TOKEN` of at least 32 characters. Run-specific reads, context/events, Session status, decisions, Client results and cancellation are forwarded to the recorded owner; cross-instance idempotency replay returns the shared accepted-Run snapshot without reconstructing the owner Runtime. Original client authentication headers are forwarded and revalidated by the owner; a missing or expired owner lease triggers CAS takeover for compatible checkpointed orchestration Runs or ordinary single-Agent Runs with SingleAgentRunRecovery state; Runs without a compatible recovery checkpoint fail closed. AgentTaskDispatcher now uses per-task Redis execution leases in registered multi-Host mode: it claims and renews task ownership, checkpoints execution/Pending phases, and exposes the lease epoch in the agent context; MCP requests carry it in agent_fencing metadata. This prevents two workers from dispatching the same task concurrently and keeps interrupted non-idempotent writes uncertain. The scheduler persists the complete DAG, task outputs, Pending records, budget snapshot and absolute deadline before and after task batches. After the owner lease expires, a replacement Host claims the Run with a higher owner epoch, rebuilds the orchestration Runtime, restores completed outputs and resumes safe read tasks. Ordinary single-Agent Runs use SingleAgentRunRecovery with a deterministic step ID, continuation input, Task lease epoch, budget and absolute deadline; a replacement Host resumes the same step and restores committed Agent/tool results and Pending continuations. Interrupted writes remain uncertain and block automatic replay or replanning until reconciled. Agent implementations receive an internal asynchronous checkpoint callback through private execution context (`_agent_task_checkpoint`); CallableToolAgent records tool start/completion boundaries with effect and argument fingerprint, and can restore a completed read-tool observation without repeating the provider call. The callback is not exposed to the model prompt and raw arguments are not persisted. Custom Agents may checkpoint safe continuation state through the same hook; interrupted writes remain uncertain unless the provider confirms their outcome. Single-Agent Runs without a compatible SingleAgentRunRecovery checkpoint, Runs that failed before their first recovery checkpoint and incompatible snapshots still fail closed. Redis-locked write providers must declare `provider_fencing="atomic"` and implement `execute_fenced`; otherwise the Host fails closed. MCP tools can declare `x-agent-fencing: atomic` and receive fencing metadata through `_meta.agent_fencing`. The provider must atomically compare the token with the side effect in its authoritative store; a declaration alone is not proof. See [Provider fencing contract](provider-fencing-contract.md) and require provider-specific conformance tests. Each Host instance must remain single-process.

## 5. Retry, failure and side-effect policy

`TaskFailurePolicy` distinguishes retryable/provider faults, permission denial, user rejection, client offline, permanent failure, infrastructure failure and uncertain/committed side effects.

| Failure class | Default behavior |
|---|---|
| Provider timeout, disconnect, rate limit or transient execution failure | Retry only while the Task retry budget remains and the side-effect state is safe. |
| Permission denial or authorization failure | Block. Do not replan or fall back in a way that bypasses authorization. |
| User rejection or client offline | Block the affected Task; do not treat it as a transient provider error. |
| Required permanent failure after retries | Replan only while the Run replan budget remains. |
| Optional Task failure | May be skipped or represented as partial success. |
| Verification execution failure | Block aggregation; do not treat an unavailable verifier as a low-quality answer or replan blindly. |
| Verification LLM budget exhausted | Block aggregation; do not replan because verification cannot run without remaining Run budget. |
| Dependency result store failure | Block; do not replan using incomplete or untrusted dependency data. |
| Uncertain or committed external write | Block. Retry only an explicitly idempotent write with an idempotency key and remaining attempts. |

A replan may itself produce a Pending Task. The Run then persists the revised DAG, plan version, replan count, TaskResults and remaining budget/deadline; after approval, only the Pending Task resumes and completed branches are not re-executed. Host recovery rebinds the orchestration services and restores those counters before accepting the Pending decision.

An execution exception is not proof that an external side effect did not happen. The Dispatcher and Scheduler preserve uncertain side-effect state and avoid unsafe retries.

## 6. Authorization and context isolation

- Only registered, available and delegable Agents listed by the server policy can be selected.
- `AGENT_ORCHESTRATION_ALLOWED_AGENTS` is an Agent-name allowlist, not a permission-name list.
- Tool-backed Tasks must bind `capability_id`, `tool_name`, capability kind and permission to a capability registered for the current Run.
- Run authorization is checked against capability IDs, names, aliases and permissions. The PermissionManager is rechecked at dispatch time; the tool execution path must also enforce permission at the actual call boundary.
- The Planner cannot expand the Run's capability registry or authorization set.
- Private context is isolated by Agent. Context snapshots and dependency outputs are untrusted data, not instructions.
- Only successful direct dependency outputs are exposed. Run, Task and result-reference identities are checked, with bounded output sizes.
- A Task cannot use a result reference to read another Run's or another Task's private output.

## 7. Configuration

The following defaults are taken from `.env.example`. Bounds are enforced by the corresponding RuntimeFactory or scheduler configuration path where applicable.

| Variable | Default | Scope / effect |
|---|---:|---|
| `AGENT_MULTI_AGENT_ORCHESTRATION_ENABLED` | `false` | Feature switch; default preserves single-Agent execution. |
| `AGENT_ORCHESTRATION_MAX_TASKS` | `12` | Maximum planned Tasks; bounded to 128. |
| `AGENT_ORCHESTRATION_MAX_PARALLEL_TASKS` | `4` | Maximum parallel Tasks in one Run; bounded to 64 and clamped to max_tasks. |
| `AGENT_ORCHESTRATION_MAX_PARALLEL_PER_AGENT` | `2` | Concurrent Tasks assigned to one Agent; clamped to Run concurrency. |
| `AGENT_ORCHESTRATION_ALLOWED_AGENTS` | empty | Optional comma-separated Agent names, e.g. `task_llm,task_rag`. Empty means no additional name restriction beyond registered/available/delegable Agents. |
| `AGENT_ORCHESTRATION_MAX_REPLANS` | `1` | Maximum plan revisions; bounded to 10. |
| `AGENT_ORCHESTRATION_MAX_VALIDATION_REPAIRS` | `1` | Maximum validation repairs; bounded to 10. |
| `AGENT_ORCHESTRATION_VERIFICATION_ENABLED` | `false` | Run the registered VerificationAgent for each successful Task output; consumes the shared Run LLM budget. |
| `AGENT_ORCHESTRATION_MIN_QUALITY` | `0.7` | Minimum VerificationAgent score in [0, 1]. |
| `AGENT_ORCHESTRATION_TOTAL_TIMEOUT_SECONDS` | `300` | Total Run orchestration deadline; bounded to 3600 seconds. |
| `MAX_AGENT_TASK_CONCURRENCY_PER_RUN` | `4` | Scheduler concurrency per Run. |
| `MAX_AGENT_TASK_CONCURRENCY_GLOBAL` | `32` | Process-wide concurrent Task limit. |
| `MAX_ACTIVE_RUNS_PER_CLIENT` | `4` | Active Run limit per API client identity. |
| `MAX_ACTIVE_RUNS_GLOBAL` | `64` | Process-wide active Run limit. |
| `GLOBAL_CONCURRENCY_BACKEND` | `memory` | `memory` for process-local Task/LLM concurrency or `redis` for shared leases. |
| `GLOBAL_CONCURRENCY_REDIS_PREFIX` | `agent_global_concurrency:` | Redis key prefix for global concurrency leases. |
| `GLOBAL_CONCURRENCY_LEASE_SECONDS` | `300` | TTL for a global concurrency slot lease. |
| `RESOURCE_LOCK_BACKEND` | `memory` | `memory` for process-local locks or `redis` for shared Session and capability locks. |
| `RESOURCE_LOCK_REDIS_PREFIX` | `agent_resource_lock:` | Redis key prefix for resource leases. |
| `RESOURCE_LOCK_LEASE_SECONDS` | `120` | TTL for a resource lease. |
| `RESOURCE_LOCK_WAIT_TIMEOUT_SECONDS` | `300` | Maximum wait for a resource lease. |
| Session admission | `1` active Run | Host rejects a second active Run in the same Session; completed Runs can be followed by a new Run. |
| `MAX_TOOL_CALLS_PER_RUN` | `100` | Shared tool-call budget across all Agents and replans in a Run; bounded to 10000. |
| `MAX_LLM_REQUESTS_PER_RUN` | `40` | Shared LLM request budget for the Run, including Planner calls. |
| `MAX_LLM_TOKENS_PER_RUN` | `32768` | Prompt plus completion token budget per Run. |
| `MAX_LLM_CONCURRENCY_PER_RUN` | `4` | Concurrent LLM requests per Run. |
| `MAX_LLM_CONCURRENCY_GLOBAL` | `16` | Process-wide concurrent LLM request limit. |
| `MAX_LLM_OUTPUT_TOKENS` | `2048` | Maximum completion-token reservation per request. |
| `RUN_QUOTA_BACKEND` | `memory` | `memory` for one process or `redis` for shared user/Session quota accounting. |
| `RUN_ADMISSION_BACKEND` | `memory` | `memory` for process-local active Run limits or `redis` for atomic shared leases. Redis mode requires the durable Run Store. |
| `RUN_ADMISSION_REDIS_PREFIX` | `agent_active_run:` | Redis key prefix for active Run lease sets. |
| `ACTIVE_RUN_LEASE_SECONDS` | `300` | Active Run lease TTL; Host renews it until terminal status. |
| `AGENT_HOST_WORKER_ID` | — | Unique per Host instance; required when registering a public URL. |
| `AGENT_HOST_PUBLIC_URL` | — | Direct root HTTP(S) origin reachable by peer instances; must not be a load balancer or include a path. |
| `AGENT_HOST_INTERNAL_TOKEN` | — | Shared internal forwarding secret; at least 32 characters and identical on every instance. |
| `AGENT_HOST_WORKER_LEASE_SECONDS` | `30` | Runtime worker directory lease TTL. |
| `AGENT_HOST_WORKER_HEARTBEAT_SECONDS` | `10` | Worker lease renewal interval. |
| `AGENT_HOST_WORKER_REGISTRY_PREFIX` | `agent_runtime_worker:` | Redis key prefix for worker directory entries. |
| `AGENT_HOST_FORWARD_TIMEOUT_SECONDS` | `120` | Timeout for forwarding active Run requests to their owner. |
| `REDIS_URL` | — | Required when `RUN_QUOTA_BACKEND=redis`; the Redis Python package must be installed. |
| `RUN_QUOTA_WINDOW_SECONDS` | `86400` | Fixed quota window in seconds, bounded to 60–604800. |
| `RUN_QUOTA_REDIS_PREFIX` | `agent_quota:` | Redis key prefix for hashed user and Session quota keys. |
| `MAX_LLM_REQUESTS_PER_USER` / `MAX_LLM_REQUESTS_PER_SESSION` | `160` / `40` | Fixed-window LLM request caps. |
| `MAX_LLM_TOKENS_PER_USER` / `MAX_LLM_TOKENS_PER_SESSION` | `131072` / `32768` | Fixed-window prompt plus completion token caps. |
| `MAX_LLM_COST_USD_PER_USER` / `MAX_LLM_COST_USD_PER_SESSION` | `0` / `0` | Estimated USD spend caps; zero disables the cap and non-zero requires model pricing. |
| `MAX_TOOL_CALLS_PER_USER` / `MAX_TOOL_CALLS_PER_SESSION` | `400` / `100` | Fixed-window tool-call attempt caps. |
| `LLM_CALL_TIMEOUT_SECONDS` | `120` | Per-request LLM timeout. |
| `AGENT_RUN_STORE_ENABLED` | `true` | Persist Run state and recovery checkpoints. |
| `AGENT_RUN_STORE_PATH` | `./data/agent_runs.json` | Local Run Store path. |

Task output aggregation supports an optional synchronous or asynchronous `quality_evaluator(value, task)` callback. Its score must be a finite numeric value in the inclusive range [0, 1]; invalid values fail validation. RuntimeFactory registers the `VerificationAgent` and connects it to the aggregator when `AGENT_ORCHESTRATION_VERIFICATION_ENABLED=true`. The feature is disabled by default; `AGENT_ORCHESTRATION_MIN_QUALITY` defaults to `0.7`. Verification calls share the Run LLM request/token/cost budget. Enabling verification without an available VerificationAgent fails Runtime assembly rather than silently skipping validation. Custom deployments may still inject a `quality_evaluator` at the TaskResultAggregator construction boundary.

An optional `max_cost_usd` argument can set a per-Run cost ceiling when creating a Runtime; model rates are supplied through the RuntimeFactory model-cost configuration.

**Quota scope:** Run-local request/token/cost/tool-call budgets remain the first enforcement layer. A second fixed-window ledger applies cumulative user and Session quotas across Runs. The default `RUN_QUOTA_BACKEND=memory` is process-local; set `RUN_QUOTA_BACKEND=redis` and `REDIS_URL` to use the atomic Redis Lua backend across application processes. The Redis backend uses the project's declared Python `redis` dependency and fails closed when configuration, connection, or quota reservation fails. Session acceptance and MCP/REST/Skill resource locks can independently use the Redis lease manager by setting `RESOURCE_LOCK_BACKEND=redis`, sharing the same `REDIS_URL`; each lease has a renewable TTL and monotonically increasing fencing token. In Redis lock mode, the Host requires write providers to declare `provider_fencing="atomic"` and implement `execute_fenced`; unsupported providers fail closed. MCP transports can declare `x-agent-fencing: atomic` and receive `_meta.agent_fencing`. Each downstream provider must still atomically compare the token and commit the side effect in its authoritative store; declaration alone is not proof, so provider-specific conformance tests remain required. User and Session subjects are SHA-256 hashed in Redis keys. LLM calls reserve one request, prompt plus maximum output tokens, and estimated cost before provider invocation, then settle to actual usage; failed calls retain request and prompt-token usage. Cost limits require configured per-model token pricing and reject unpriced models. Tool calls are charged when reserved, including failed attempts. Fixed windows are aligned to Unix time and expire shortly after the window boundary.

**Remaining distributed coordination:** The Redis Run Store, idempotency reservations, Client Registry, active Run admission, Session acceptance/Run mutation locks, scoped quotas, and global Task/LLM concurrency are shared when their respective Redis backends are enabled. Runtime worker leases provide owner discovery and active Run request forwarding. The Host can take over a running orchestration Run after owner loss when a compatible DAG/result checkpoint exists: it claims the Run with a higher owner epoch, restores the Runtime and continues safe tasks. It can also take over an ordinary single-Agent Run when a compatible SingleAgentRunRecovery checkpoint and shared Redis Task Lease are available, resuming the original deterministic step under higher Run/Task epochs. Runs lost before their first applicable recovery checkpoint and incompatible snapshots still fail closed with HTTP 503. Session deletion is forwarded to the active Run owner while its worker lease is online. If the owner lease expires, a replacement Host checks the Redis worker directory and may atomically claim the Mongo deletion job only after confirming the previous owner is offline. The Host now requires an explicit atomic-fencing declaration and fenced executor for Redis-locked writes, but third-party provider conformance still needs to be verified individually. The full two-or-more-instance failure-injection matrix also remains outstanding.

### Per-Run request constraints

The Run creation request may include an `orchestration_policy` object:

```json
{
  "mode": "auto",
  "allowed_agents": ["task_llm", "task_rag"],
  "max_tasks": 8,
  "max_parallel_tasks": 3,
  "max_parallel_tasks_per_agent": 1
}
```

- `mode=auto` keeps the server-selected orchestration behavior; `mode=single_agent` opts this Run out of orchestration.
- `allowed_agents` can only narrow the server allowlist. It cannot add an unregistered, unavailable, non-delegable or server-disallowed Agent.
- Numeric limits can only lower the server-configured limits. They cannot increase task count or concurrency.
- The request cannot enable orchestration when the server feature switch is disabled.
- Omitted fields inherit the server policy. Invalid names, duplicate Agent names and out-of-range limits are rejected by request validation.

### Example: enable a canary Agent set

```dotenv
AGENT_MULTI_AGENT_ORCHESTRATION_ENABLED=true
AGENT_ORCHESTRATION_ALLOWED_AGENTS=task_llm,task_rag
AGENT_ORCHESTRATION_MAX_TASKS=8
AGENT_ORCHESTRATION_MAX_PARALLEL_TASKS=3
AGENT_ORCHESTRATION_MAX_PARALLEL_PER_AGENT=2
AGENT_ORCHESTRATION_MAX_REPLANS=1
AGENT_ORCHESTRATION_TOTAL_TIMEOUT_SECONDS=180
```

Rollback by setting `AGENT_MULTI_AGENT_ORCHESTRATION_ENABLED=false`. New Runs return to the single-Agent path. Existing Runs retain their persisted execution state and recovery policy; do not mutate their budgets during recovery.

## 8. HTTP API and event feed

| Endpoint | Purpose |
|---|---|
| `POST /runs` | Create a Run. Supports the `Idempotency-Key` header. |
| `GET /runs/{run_id}` | Read Run status and orchestration/Task projection. |
| `GET /runs/{run_id}/context` | Read authorized Run context metadata. |
| `GET /runs/{run_id}/events?after_event_id=...&limit=100` | Read cursor-paginated Run events; limit is 1–500. |
| `POST /runs/{run_id}/decisions` | Submit a human decision for a Pending operation. |
| `POST /runs/{run_id}/client-results` | Submit a delegated client execution result. |
| `POST /runs/{run_id}/cancel` | Cancel a Run and its active Tasks. |
| `GET /sessions/{session_id}/status` | Read Session status. |
| `GET /metrics` | Read service metrics. |

The event feed is cursor-paginated; it is not an SSE endpoint. Each task trace event contains:

```json
{
  "event_id": "uuid",
  "run_id": "run-id",
  "session_id": "session-id",
  "task_id": "T1",
  "agent_name": "task_llm",
  "event_type": "task_started",
  "timestamp": 0,
  "status": "running",
  "duration_ms": null,
  "queue_wait_ms": 0,
  "error_code": null,
  "retry_count": 0,
  "metadata": {}
}
```

Metadata is filtered through a safe-key allowlist. Error codes are normalized; raw prompts, private context and tool output must not be placed in event metadata.

## Release verification matrix

Run the focused suites before the full repository suite:

```bash
python -m pytest -q tests/test_orchestration_planning.py tests/test_planning_agent.py tests/test_runtime_orchestration_entry.py
python -m pytest -q tests/test_agent_task_pending.py tests/test_agent_run_store_versioning.py tests/test_agent_host_api.py
python -m pytest -q tests/test_agent_result_aggregator.py tests/test_runtime_factory_orchestration.py
python -m pytest -q tests/test_multi_agent_orchestrator.py tests/test_agent_task_dag_scheduler.py
python -m pytest -q tests/test_llm_call_budget.py tests/test_tool_call_budget.py tests/test_run_budget_recovery.py tests/test_scoped_quota_ledger.py tests/test_agent_run_quotas.py
python -m pytest -q
```

The focused suites cover Planner direct/clarification decisions, multi-Agent planning and dispatch, Pending lifecycle and Host recovery, result aggregation and Verification, Run budget restoration, concurrency and shutdown cleanup. Release acceptance must also verify the documented external limitation: per-user/per-Session request/token/cost/tool quotas and cross-process quota/lock coordination require a shared backend and are not provided by the current single-process admission controls.

## 9. Observability and troubleshooting

Runtime cleanup bounds each MCP/Skill close operation to 10 seconds by default. A timeout is recorded in `runtime_cleanup_errors`; cleanup continues for the remaining resources and the Runtime is marked closed.

Monitor Run and Task status, phase, task count, replan count, retries, queue wait, execution duration, token usage, estimated cost, tool name and sanitized error code. The event schema intentionally limits metadata to safe operational fields. Planning emits `plan_created` and `plan_revised` events with the execution mode, stable decision reason code, plan version and task count. Single-Agent decisions emit `orchestration_fallback` with a bounded fallback reason code. Model reasoning, hidden prompts and user-facing final answers are not copied into these events.

| Symptom | Check |
|---|---|
| Run uses the single-Agent path | Feature switch, Run policy, planner result and minimum task count. |
| An Agent is not selectable | Agent registration, availability, delegable flag and `AGENT_ORCHESTRATION_ALLOWED_AGENTS`. |
| Tool Task is rejected | Capability registry entry, `capability_id`, `tool_name`, kind, permission and Run authorization. |
| Task waits for a human/client | Pending ID, execution ID, Run/Session identity and expiry; submit the matching decision/result. |
| Dependent Task is blocked | Inspect direct dependency states and result-store errors. |
| Run cannot recover | Check snapshot schema, matching budget limits, remaining deadline and Pending registry identity. |
| Retry/replan does not happen | Inspect failure category, retry count, side-effect state, idempotency key and remaining replan budget. |
| New Tasks stop dispatching | Check Run/global/per-Agent concurrency and Run/LLM/tool budgets. |

## 10. Acceptance checklist

- [x] At least two independent Tasks can execute concurrently within configured limits.
- [x] Dependent Tasks wait for upstream success and receive only direct dependency outputs.
- [x] Pending Tasks can resume independently without re-running completed branches.
- [x] Recovery preserves Run budgets, plan/replan counters and remaining deadline.
- [x] One Run produces one final result and one final assistant Conversation message.
- [x] Cancellation, authorization failures and uncertain side effects do not trigger unsafe fallback/retry.
- [x] Per-user and per-Session LLM request/token/cost and tool-call quotas with in-memory and atomic Redis backends.
- [ ] Distributed active-Run admission, Session start locks, global concurrency and capability resource locks.
- [ ] Execute the complete orchestration test matrix in CI and record the release verification result.


## 10. Planner real-model decision evaluation

Run the decision regression corpus against any OpenAI-compatible model endpoint. The harness reuses `PlanningAgent.SYSTEM_PROMPT`, validates generated plans with `AgentPlanValidator`, checks the expected decision class and dependency topology, and writes each raw model response plus its evaluation to JSONL.

```bash
python scripts/planner_decision_eval.py --base-url http://127.0.0.1:8000/v1 --model <model-id>
```

Set `OPENAI_BASE_URL` and `OPENAI_API_KEY` to use environment configuration. Override the corpus or output path with `--cases` and `--output`. The default corpus covers direct answers, clarification, independent parallel work, and dependency-driven plans. A passing harness run is required before recording real-model regression samples as accepted; fixture-based unit tests do not count as real-model evaluation.
