# Agent Host API

Base path: `/v1/agents`

All Agent Host endpoints require an authenticated Bearer token. The authenticated client identity determines the Session owner. A caller-supplied owner ID or context field cannot replace that identity.

## Session lifecycle

| Method | Path | Purpose |
| --- | --- | --- |
| POST | `/v1/agents/sessions` | Create an empty Session for the authenticated owner |
| GET | `/v1/agents/sessions` | List the caller's Sessions |
| GET | `/v1/agents/sessions/{session_id}` | Read one owned Session |
| POST | `/v1/agents/sessions/{session_id}/archive` | Archive an active Session |
| DELETE | `/v1/agents/sessions/{session_id}` | Start the owner-scoped deletion workflow |
| GET | `/v1/agents/sessions/{session_id}/deletion` | Read deletion status |
| GET | `/v1/agents/sessions/{session_id}/messages` | Read committed user-visible Conversation messages |
| GET | `/v1/agents/sessions/{session_id}/messages/debug` | Read internal/audit messages; admin only |

Session list pagination uses `limit` and `offset`. Conversation history uses an exclusive sequence `cursor`, `direction=asc|desc`, `limit`, and optional `run_id`. History responses are owner-scoped. Debug history requires admin role and is audited.

## Run lifecycle

| Method | Path | Purpose |
| --- | --- | --- |
| POST | `/v1/agents/runs` | Accept a new Run in a Session |
| GET | `/v1/agents/runs/{run_id}` | Read the caller's Run status |
| GET | `/v1/agents/runs/{run_id}/context` | Read the safe context projection |
| GET | `/v1/agents/runs/{run_id}/tasks` | Read per-task status, dependencies, retries, and aggregation status |
| GET | `/v1/agents/runs/{run_id}/events` | Poll sanitized task and Run lifecycle events |
| GET | `/v1/agents/runs/{run_id}/events/stream` | Subscribe to task and Run lifecycle events over Server-Sent Events |
| GET | `/v1/agents/metrics` | Read aggregate Run and task metrics; admin only |
| POST | `/v1/agents/runs/{run_id}/decisions` | Submit a decision for the current pending action |
| POST | `/v1/agents/runs/{run_id}/client-results` | Submit a result for the matching Client Execution |
| POST | `/v1/agents/runs/{run_id}/cancel` | Cancel a Run |

A Run request accepts `query` or `messages`, optional `session_id`, `idempotency_key`, `start_agent`, `context`, `client_capabilities`, `context_policy`, and `background`. When `start_agent` is omitted, the Host selects `planning` if `AGENT_ORCHESTRATION_ENABLED=true`, otherwise `qa`. Supplying an explicit Agent name preserves the direct single-Agent entry path.

### Run task status and lifecycle events

- `GET /agent/runs/{run_id}/tasks` returns the Run status, execution mode, orchestration phase, plan version, total/completed task counts, a completion ratio, a sanitized task summary, and aggregation status. The ratio counts terminal success, failure, cancellation, and skipped tasks as completed work.
- `GET /agent/runs/{run_id}/events?since={cursor}&limit=100` returns lifecycle events for the authenticated Run owner. Pass the returned `next_cursor` as `since` to continue polling.
- `GET /agent/runs/{run_id}/events/stream?since={cursor}&limit=100` streams the same sanitized events as SSE. Each event uses its `event_id` as the SSE ID, `event_type` as the event name, and the event object as JSON data. Reconnect with the last event timestamp in `since`; the stream closes when the Run reaches a terminal or waiting state.
- Events include `plan_created`, `task_queued`, `task_started`, `task_waiting`, `task_completed`, `task_failed`, `plan_revised`, and Run lifecycle events. Each event has a unique `event_id`, Run/session identity, event type, timestamp, and only allowlisted metadata.
- Per-Run event timestamps are monotonic, so a timestamp cursor does not skip events when multiple events share the same wall-clock time. Event history is bounded by the in-memory observability retention limit; consumers should poll frequently and treat a reconnect older than retained history as a partial view.
- Task summaries never include private context, prompts, tool credentials, approval tokens, or raw task outputs.

### Idempotency and Session selection

- Supply a trimmed `Idempotency-Key` header or the `idempotency_key` body field. If both are present, they must match.
- The key is scoped to the authenticated owner and Session. Reuse the same key only for the same logical request and payload.
- If `session_id` is omitted, the server derives a stable Session ID from the authenticated owner and idempotency key. A retry therefore resolves to the same Session.
- If `session_id` is supplied, it must identify an active Session owned by the caller.
- An empty `session_id` is invalid; it is not treated as omission.
- The current Run input is the last user message in `messages`. Earlier committed messages remain in Conversation history.

### Run status semantics

`queued`, `running`, `waiting_human`, and `waiting_client` are non-terminal states. A waiting Run is still active and blocks another Run in the same Session. Only a successfully completed Run produces a user-visible assistant Conversation message. Pending approval and Client Execution payloads are Run state, not Conversation messages.

The Run response exposes a safe projection containing Run/Session identity, status, current Agent, the compatibility pending fields, a `pending_tasks` list for every concurrent approval/client action, and a filtered state view. The task-status endpoint exposes task IDs, registered Agent names, dependency IDs, status, retry counts, sanitized error codes, side-effect state, execution mode, orchestration phase, and aggregation status. The events endpoint supports `since` timestamp cursors and bounded polling; it exposes queue/start/complete/failure/pending/retry and Run lifecycle events. Neither endpoint exposes task inputs, prompts, result payloads, private context, credentials, live transports, or internal tool objects.

### Pending decisions

A decision request includes `session_id`, `pending_id`, and a `decision` allowed by the pending action kind. The server checks Run, Session, owner, client, pending identity, expiry, operation fingerprint, tool identity, and authorization before resuming execution. Replaying the same decision is idempotent; a different decision for a consumed pending action conflicts.

### Client Execution

A Client Execution result includes `session_id`, `execution_id`, `success`, and either `data` or `error`. The result must match the current unexpired pending execution and the registered client identity/capability. The server never performs a client-only filesystem or desktop action itself.

## Client registration

| Method | Path | Purpose |
| --- | --- | --- |
| POST | `/v1/agents/clients/register` | Register explicit client capabilities |
| POST | `/v1/agents/clients/heartbeat` | Refresh client liveness |
| POST | `/v1/agents/clients/disconnect` | Mark a client offline |
| GET | `/v1/agents/clients/me` | Read the authenticated client's registration |

Capabilities are explicit, non-empty values. Heartbeat expiry makes a client offline; pending actions cannot be completed by a different or expired client.

## Error semantics

| HTTP status | Meaning | Client behavior |
| --- | --- | --- |
| 400 | Invalid input, empty identifiers, malformed payload, conflicting idempotency keys | Correct the request; do not retry unchanged |
| 401 | Missing or invalid authentication | Re-authenticate |
| 403 | Authenticated identity lacks the required role/capability | Do not retry without authorization |
| 404 | Session or Run is not visible to this owner | Do not infer whether another owner has the resource |
| 409 | Active Run conflict, idempotency payload mismatch, pending identity/state conflict | Refresh Run state; use the original idempotency key for the original request |
| 410 | Session is deleted | Create a new Session |
| 429 | Per-client/global Run quota exceeded | Retry with bounded backoff after capacity becomes available |
| 503 | Authoritative Run/Conversation persistence unavailable | Retry with the same idempotency key; never create a new logical request key |

The admin-only metrics endpoint returns aggregate Run status counts, active Runs, online Client count, and bounded TaskObservability counters. It does not return prompts, tool arguments, owners, or raw results.

Health endpoints are public and intentionally small: `GET /health/live` reports process liveness; `GET /health/ready` checks Conversation Store readiness without invoking an LLM.


## Multi-Agent orchestration configuration

| Environment variable | Default | Purpose |
| --- | --- | --- |
| `AGENT_ORCHESTRATION_ENABLED` | `true` | Enables DAG planning and parallel task execution; `false` retains the legacy single-agent path |
| `AGENT_ORCHESTRATION_FALLBACK_ENABLED` | `true` | Allows QA single-Agent fallback for Planner/provider failures before dispatch; never bypasses permission, allowlist, schema, or DAG validation failures |
| `AGENT_ORCHESTRATION_ALLOWED_AGENT_TYPES` | `llm,rag,mcp,rest,skill` | Planner delegation allowlist, intersected with Agents registered by the Runtime |
| `MAX_AGENT_TASKS_PER_RUN` | `12` | Maximum planned tasks in one Run |
| `MAX_AGENT_DEPENDENCIES_PER_RUN` | `36` | Maximum dependency edges in one Run |
| `MAX_AGENT_DEPENDENCY_DEPTH` | `8` | Maximum DAG dependency depth |
| `MAX_AGENT_TASK_CONCURRENCY_PER_RUN` | `4` | Maximum parallel tasks within one Run |
| `MAX_AGENT_TASK_CONCURRENCY_GLOBAL` | `32` | Process-wide task concurrency ceiling |
| `MAX_AGENT_PLAN_REPAIR_ATTEMPTS` | `1` | Maximum invalid-plan repair attempts |
| `MAX_AGENT_PLAN_REVISIONS` | `2` | Maximum total plan versions, including the initial plan |
| `MAX_AGENT_TOTAL_ATTEMPTS` | `24` | Maximum total planned task attempts |
| `MAX_AGENT_TASK_TIMEOUT_SECONDS` | `600` | Per-task timeout ceiling |
| `MAX_AGENT_TOTAL_TIMEOUT_SECONDS` | `1800` | Total task graph timeout ceiling |
| `MAX_AGENT_RUN_TIMEOUT_SECONDS` | `1800` | Absolute Run deadline |
| `MAX_ACTIVE_RUNS_GLOBAL` | `64` | Maximum active Runs across the process |
| `MAX_ACTIVE_RUNS_PER_USER` | `4` | Maximum active Runs owned by one user; falls back to `MAX_ACTIVE_RUNS_PER_CLIENT` |
| `MAX_ACTIVE_RUNS_PER_SESSION` | `1` | Maximum active Run in one conversation session; conflict returns HTTP 409 |
| `MAX_LLM_REQUESTS_PER_RUN` | `40` | Shared LLM request budget for the Run |
| `MAX_LLM_TOKENS_PER_RUN` | `32768` | Shared prompt and completion token budget for the Run |
| `MAX_LLM_CONCURRENCY_PER_RUN` | `4` | Maximum concurrent LLM requests within one Run |
| `MAX_LLM_CONCURRENCY_GLOBAL` | `16` | Process-wide LLM request concurrency ceiling |
| `MAX_LLM_OUTPUT_TOKENS` | `2048` | Maximum completion tokens per LLM request |
| `LLM_CALL_TIMEOUT_SECONDS` | `120` | Timeout for each LLM request |
| `MAX_TOOL_CALLS_PER_RUN` | `100` | Shared tool-call budget for the Run |

Task execution is serialized per registered Agent instance because Agent objects and their private context may be mutable. Different Agents can execute concurrently. A dependent task receives only the structured outputs and result references of its declared dependencies. Tool tasks may declare `input_bindings` with a target under `arguments.*`, a declared `source_task_id`, and a JSON Pointer `source_path`; the Dispatcher resolves these bindings after upstream success and revalidates them before execution. LLM-facing dependency outputs are formatted as untrusted data. LLM and tool-call budgets are shared across the Run rather than reset for each task. LLM request reservations, token usage, estimated cost, and tool-call usage are checkpointed in Runtime state and restored when a pending Run resumes after process reconstruction. In-flight LLM reservations are conservatively charged against the restored token and cost budget.

For recovery across process restarts, configure a persistent context storage backend. The in-memory backend preserves task results and pending decisions only for the lifetime of the process. Non-idempotent operations with uncertain side effects are never automatically replayed.
A monetary ceiling can be supplied through the `max_cost_usd` argument of `RuntimeFactory.create_with_all_agents`; model rates are supplied through `model_costs`. All task Agents and the Planner share the same per-Run LLM and tool budgets. The process-wide LLM concurrency limiter is shared across Runs.
