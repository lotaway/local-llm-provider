# Agent Host Operations

## Deployment topology

Production must enable `AGENT_RUN_STORE_ENABLED=true` and set `AGENT_RUN_STORE_PATH` to a durable, backed-up volume. The default in-memory ContextStorage is suitable only for development; production should select Redis or PostgreSQL and configure its timeout, retry and pool settings.

The Agent Host currently supports one active application process and one active instance. It rejects known multi-worker settings greater than one through `WEB_CONCURRENCY`, `UVICORN_WORKERS`, and `GUNICORN_WORKERS`. The current JSON Run Store rehydrates waiting Runs only; a process crash does not resume an in-flight `running` task. Treat such Runs as interrupted and reconcile external side effects before retrying.

Do not assume Redis or PostgreSQL ContextStorage makes the Host multi-instance safe. Run admission locks, Run locks, client registrations, reservations, and active asyncio tasks are process-local. A future multi-instance deployment requires a shared Run repository, per-Session leases, atomic idempotency reservations, monotonically increasing fencing tokens, and stale-worker rejection.

## Data ownership

| Store | Authoritative data | Operational rule |
| --- | --- | --- |
| Conversation MongoDB | Sessions, committed messages, summaries, memory records and extraction/deletion jobs | Back up and restore as one consistency set |
| Agent Run Store | Run identity, idempotency, pending actions, recovery checkpoints and final-message references | Back up independently; it is authoritative for waiting Run recovery |
| ContextStorage | Run-scoped serialized execution snapshots | Compatibility/execution state only; it does not replace the Run Store |
| Milvus / Elasticsearch / Neo4j | Derived retrieval indexes and graph projections | Rebuild from authoritative records after index loss |
| External-auth credential store | Encrypted provider credentials | Keep encryption keys separate from credential files and backups |

Conversation history is append-only. Session Summary and Long-term Memory are derived context; they never replace the original Conversation messages. MCP registries, transports, subprocesses, live clients, and asyncio tasks are recreated and are never restored from serialized state.

## Configuration

All new settings and defaults are listed in `.env.example`. Important groups:

- Run and Conversation quotas: `MAX_ACTIVE_RUNS_PER_CLIENT`, `MAX_ACTIVE_RUNS_GLOBAL`, `CONVERSATION_MESSAGE_MAX_BYTES`, `CONVERSATION_METADATA_MAX_BYTES`.
- Context and memory: `MEMORY_RETRIEVAL_TIMEOUT_SECONDS`, `MEMORY_RETRIEVAL_MAX_RESULTS`, context policy and history limits.
- Model usage: `MAX_LLM_REQUESTS_PER_RUN`, `MAX_LLM_TOKENS_PER_RUN`, `MAX_LLM_CONCURRENCY_PER_RUN`, `MAX_LLM_CONCURRENCY_GLOBAL`, `LLM_CALL_TIMEOUT_SECONDS`.
- Tools and background work: `MAX_TOOL_CALLS_PER_RUN`, `MAX_AGENT_TASK_CONCURRENCY_PER_RUN`, `MAX_AGENT_TASK_CONCURRENCY_GLOBAL`, `MAX_BACKGROUND_TASK_CONCURRENCY`, `MAX_BACKGROUND_TASK_QUEUE_SIZE`.
- MCP: `MCP_REQUEST_TIMEOUT_SECONDS`, `MCP_MAX_RESPONSE_CHARS`.
- Persistence: `CONVERSATION_STORE_TIMEOUT_SECONDS`, `CONTEXT_STORAGE_BACKEND`, `CONTEXT_STORAGE_TIMEOUT_SECONDS`, retry and pool settings.
- Retention: `CONVERSATION_RETENTION_DAYS`, Redis ContextStorage TTL, legal hold and deletion job settings.

Do not raise limits solely to remove a quota error. Check active work, queue backlog, token use, memory pressure, and provider capacity first.

## Health checks

- `GET /health/live` is a process liveness check and performs no dependency calls.
- `GET /health/ready` performs a bounded MongoDB ping for the Conversation Store and returns HTTP 503 with `conversation_store_unavailable` if unavailable.
- Neither endpoint invokes an LLM or starts an Agent Run.

## Logs, traces and metrics

Use the admin-only `GET /v1/agents/metrics` endpoint for process-local Run status counts, active Runs, online Clients, and aggregated task counters. Use `session_id`, `run_id`, and `task_id` as correlation identifiers. Context assembly emits history count, summary/memory inclusion, token breakdown, Conversation version, and assembly duration. Tool execution emits transport, tool name, effect, duration, and success/failure type without arguments or output. TaskObservability records queue wait, task lifecycle, retries, pending state, tool calls, LLM requests, token use, and duration. The shared logging filter redacts credentials and local paths from messages, exception text, and structured fields.

Suggested deployment alerts:

- Active Runs or background queue depth above 80% of configured capacity for five minutes.
- Any Run/Conversation persistence failure or failed recovery checkpoint.
- Pending Human/Client actions past expiry or repeated Client heartbeat expiry.
- Task failure rate above 5% over five minutes, or repeated LLM/MCP timeout/error events.
- Memory extraction/indexing backlog older than the configured operational recovery window.
- Readiness check failing for more than two consecutive probes.

Alert thresholds should be tuned against measured deployment baselines. Per-process counters are not cluster-wide metrics.

## Backup and restore

1. Back up the Conversation database, Agent Run Store, and selected ContextStorage backend independently but record a common backup timestamp.
2. Encrypt backup artifacts. Store encryption keys in a separate secret manager and restrict restore permissions.
3. For Redis ContextStorage, set TTL longer than the expected recovery window or use a persistence mode that matches the recovery objective. For PostgreSQL, include `agent_run_contexts` and its indexes.
4. Stop the Agent Host before restoring a Run Store snapshot. Restore the Conversation database and Run Store from a compatible point; restore ContextStorage separately.
5. Start one Host worker. Verify `/health/ready`, Run/Session ownership, pending expiry, and idempotency lookups before accepting traffic.
6. Never mark an uncertain non-idempotent side effect as successful based only on a snapshot. Reconcile against the external provider or require an explicit outcome decision.
7. Rebuild Milvus/ES/Neo4j projections from authoritative records if indexes are missing or behind.
8. Validate deletion jobs and legal holds after restore. Backup copies remain subject to retention and deletion expiry.

## Failure response

- Conversation Store unavailable: readiness fails; Run acceptance must not proceed without durable user-message association.
- Summary unavailable: omit the summary and use bounded Conversation history.
- Memory retrieval unavailable: record the failure and continue with bounded Conversation context; pinned missing references fail closed.
- MCP/Skill unavailable: fail only tasks that require the capability; unrelated tasks continue.
- LLM provider unavailable: surface a typed dependent-task failure; do not fabricate a result.
- Observability sink unavailable: task execution continues, in-process metrics remain bounded, and the sink failure is logged.


## Multi-Agent Orchestration Operations

Multi-Agent Orchestration is opt-in and defaults to disabled. Enable it only after the Agent Host API, Run Store, Task Pending Registry, model budget and task observability checks are healthy. Use the bounded task, per-Run concurrency, per-Agent concurrency, global concurrency, replan, deadline and tool-call settings in `.env.example`.

For each enabled cohort, monitor task queue wait, execution duration, concurrency, failure/retry/replan rates, pending age, LLM request/token usage, tool-call budget exhaustion and orchestration deadline failures. Use the owner-scoped Run task and event endpoints to diagnose an individual Run; admin metrics expose aggregate counters only.

A waiting Run checkpoint contains the validated DAG, plan version, Pending records, successful output references and the absolute deadline. Recovery reconstructs a new Run-scoped Runtime and execution resources. Do not manually replay a task with an uncertain write side effect or copy runtime objects into a snapshot. Resolve the existing Pending/operation outcome through the Run API or cancel the Run.

To roll back new traffic, set `AGENT_MULTI_AGENT_ORCHESTRATION_ENABLED=false`. This affects new Runs; existing waiting Runs retain their persisted plan and must be resumed or cancelled through their original Run ID. See [Multi-Agent Orchestration](multi-agent-orchestration.md) for the execution state machine, recovery contract, API event fields and acceptance checklist.
