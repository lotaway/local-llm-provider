# Agent Host Operations

## Deployment topology

Production must enable `AGENT_RUN_STORE_ENABLED=true`. The default `AGENT_RUN_STORE_BACKEND=file` writes JSON snapshots to `AGENT_RUN_STORE_PATH` on a durable, backed-up volume. `AGENT_RUN_STORE_BACKEND=redis` stores each Run snapshot under an independent Redis key and uses atomic version compare-and-set writes; configure `REDIS_URL` and `AGENT_RUN_STORE_REDIS_PREFIX`. The Redis backend is shared durable storage with per-Run CAS and version-aware Run/Session read refresh. Redis mode also shares idempotency reservations, Client Registry and global Task/LLM concurrency. Multi-instance Run request routing additionally requires the leased Runtime worker directory and a shared internal forwarding token; an offline owner is not automatically replaced and its live Runtime cannot be transferred. The default in-memory ContextStorage is suitable only for development; production should select Redis or PostgreSQL and configure its timeout, retry and pool settings.

The Agent Host keeps one Uvicorn/Gunicorn worker per application process and rejects known in-process worker counts greater than one through `WEB_CONCURRENCY`, `UVICORN_WORKERS`, and `GUNICORN_WORKERS`. Multiple single-worker instances can share Redis Run Store state when each instance has a unique `AGENT_HOST_WORKER_ID`, a directly reachable per-instance `AGENT_HOST_PUBLIC_URL`, and a shared high-entropy `AGENT_HOST_INTERNAL_TOKEN` of at least 32 characters. Worker lease settings are `AGENT_HOST_WORKER_LEASE_SECONDS`, `AGENT_HOST_WORKER_HEARTBEAT_SECONDS` and `AGENT_HOST_WORKER_REGISTRY_PREFIX`; request forwarding timeout is `AGENT_HOST_FORWARD_TIMEOUT_SECONDS`. Run snapshots record the accepting worker ID. Run reads, context/events queries, decisions, client results, cancellation and Session status are forwarded to the live owner instance, preserving the original client authorization headers. A forwarding token prevents a load-balancer misroute from creating a forwarding loop. The owner URL must address the individual instance, not a shared load balancer. If the owner is offline, the request fails closed with 503; automatic live Runtime takeover after process loss is not supported. When the Redis Run Store backend is enabled, Client registration, capability snapshots, heartbeat and disconnect state are stored in Redis under `RUN_CLIENT_REGISTRY_REDIS_PREFIX`; heartbeat expiry and offline transitions are checked atomically. The default file backend keeps the existing process-local Client Registry. When both `AGENT_RUN_STORE_BACKEND=redis` and `RESOURCE_LOCK_BACKEND=redis` are enabled, Run mutations and Session acceptance use Redis resource leases and refresh the Run snapshot again after acquiring the lease. The Redis backend rejects refresh of a Run currently marked running on another worker rather than reconstructing and mutating it locally. Final assistant Conversation persistence uses a durable `final_message_pending` outbox flag: the Host saves the intent before append, appends with a stable idempotency key, and reconciles the message by that key after a lost acknowledgement or restart. A failed Conversation append does not rewrite a completed Runtime result as a failed Run. Both JSON and Redis Run Store backends rehydrate waiting Runs only; a process crash does not resume an in-flight `running` task. Treat such Runs as interrupted and reconcile external side effects before retrying.

Do not assume Redis or PostgreSQL ContextStorage makes the Host multi-instance safe. Active-Run admission can use Redis leases by setting `RUN_ADMISSION_BACKEND=redis`; each accepted Run renews its lease until a terminal transition, and waiting Run leases are renewed during Host startup recovery. The default remains process-local memory. In Redis Run Store mode, idempotency reservations and Client registrations are shared through Redis; when Redis resource locking is enabled, Run mutation locks are also shared. Live Runtime instances and active asyncio tasks remain process-local. Session acceptance locks and MCP/REST/Skill resource locks can use Redis leases by setting `RESOURCE_LOCK_BACKEND=redis`; leases use ownership tokens, TTL renewal and monotonically increasing fencing tokens. The fencing token is validated against the current Redis counter immediately before tool dispatch and passed to the provider callable in its execution context. External providers still need to atomically enforce that token at the side-effect boundary to guarantee downstream stale-worker rejection. Set `GLOBAL_CONCURRENCY_BACKEND=redis` to enforce `MAX_AGENT_TASK_CONCURRENCY_GLOBAL` and `MAX_LLM_CONCURRENCY_GLOBAL` through shared Redis lease semaphores. Configure `GLOBAL_CONCURRENCY_REDIS_PREFIX` and `GLOBAL_CONCURRENCY_LEASE_SECONDS`; each in-flight slot is renewed while held and released on exit. Resource locks and shared semaphores do not make live Runtime instances or active asyncio tasks portable across processes. Owner-based API forwarding keeps requests on the process that holds the live Runtime; an offline owner is fail-closed and cannot yet be replaced automatically. A multi-instance deployment still requires shared Run snapshots, idempotency reservations, Client Registry, active-Run leases, global concurrency controls, worker registration and provider-side stale-worker rejection.

## Data ownership

| Store | Authoritative data | Operational rule |
| --- | --- | --- |
| Conversation MongoDB | Sessions, committed messages, summaries, memory records and extraction/deletion jobs | Back up and restore as one consistency set |
| Agent Run Store | Run identity, idempotency, pending actions, recovery checkpoints and final-message references | Back up independently; it is authoritative for waiting Run recovery |
| ContextStorage | Run-scoped serialized execution snapshots | Compatibility/execution state only; it does not replace the Run Store |
| Milvus / Elasticsearch / Neo4j | Derived retrieval indexes and graph projections | Rebuild from authoritative records after index loss |
| External-auth credential store | Encrypted provider credentials | Keep encryption keys separate from credential files and backups |

Conversation history is append-only. Session Summary and Long-term Memory are derived context; they never replace the original Conversation messages. MCP registries, transports, subprocesses, live clients, and asyncio tasks are recreated and are never restored from serialized state.

When a Run is completed but its final assistant message has not been committed, the Run Store retains the sanitized final result only when it fits within `CONVERSATION_MESSAGE_MAX_BYTES`. This allows a recovered Host to retry the Conversation append using the stable Run idempotency key. Once `final_message_id` is present, the final payload is omitted from the Run snapshot; if the Conversation append committed but the Run Store write failed, recovery reconciles the existing message by its idempotency key instead of creating a duplicate.

## Configuration

All new settings and defaults are listed in `.env.example`. Important groups:

- Run and Conversation quotas: `MAX_ACTIVE_RUNS_PER_CLIENT`, `MAX_ACTIVE_RUNS_GLOBAL`, `CONVERSATION_MESSAGE_MAX_BYTES`, `CONVERSATION_METADATA_MAX_BYTES`.
- Context and memory: `MEMORY_RETRIEVAL_TIMEOUT_SECONDS`, `MEMORY_RETRIEVAL_MAX_RESULTS`, context policy and history limits.
- Model usage: `MAX_LLM_REQUESTS_PER_RUN`, `MAX_LLM_TOKENS_PER_RUN`, `MAX_LLM_CONCURRENCY_PER_RUN`, `MAX_LLM_CONCURRENCY_GLOBAL`, `LLM_CALL_TIMEOUT_SECONDS`.
- Active Run admission: `RUN_ADMISSION_BACKEND`, `RUN_ADMISSION_REDIS_PREFIX`, `ACTIVE_RUN_LEASE_SECONDS`; Redis mode requires `AGENT_RUN_STORE_ENABLED=true` and restores/renews leases for persisted waiting Runs.
- Distributed resource locks: `RESOURCE_LOCK_BACKEND`, `RESOURCE_LOCK_REDIS_PREFIX`, `RESOURCE_LOCK_LEASE_SECONDS`, `RESOURCE_LOCK_WAIT_TIMEOUT_SECONDS`.
- Scoped quotas: `MAX_LLM_REQUESTS_PER_USER`, `MAX_LLM_TOKENS_PER_USER`, `MAX_LLM_COST_USD_PER_USER`, `MAX_TOOL_CALLS_PER_USER` and their `_PER_SESSION` counterparts. Quotas use a fixed window controlled by `RUN_QUOTA_WINDOW_SECONDS`; cost limits default to 0 (disabled) and require configured model token pricing.
- Tools and background work: `MAX_TOOL_CALLS_PER_RUN`, `MAX_AGENT_TASK_CONCURRENCY_PER_RUN`, `MAX_AGENT_TASK_CONCURRENCY_GLOBAL`, `MAX_BACKGROUND_TASK_CONCURRENCY`, `MAX_BACKGROUND_TASK_QUEUE_SIZE`.
- MCP: `MCP_REQUEST_TIMEOUT_SECONDS`, `MCP_MAX_RESPONSE_CHARS`.
- Global concurrency: `GLOBAL_CONCURRENCY_BACKEND`, `GLOBAL_CONCURRENCY_REDIS_PREFIX`, `GLOBAL_CONCURRENCY_LEASE_SECONDS`; Redis mode shares the Task and LLM global concurrency ceilings across Hosts.
- Run Store, idempotency and Client Registry: `AGENT_RUN_STORE_BACKEND=file|redis`, `AGENT_RUN_STORE_REDIS_PREFIX`, `AGENT_RUN_STORE_ENABLED`, `AGENT_RUN_STORE_PATH`, `RUN_IDEMPOTENCY_REDIS_PREFIX`, `RUN_IDEMPOTENCY_RESERVATION_LEASE_SECONDS`, `RUN_CLIENT_REGISTRY_REDIS_PREFIX`; Redis mode uses the shared `REDIS_URL`, per-Run optimistic CAS versions, atomic owner/Session/key idempotency reservations and shared Client registration/heartbeat state.
- Persistence: `CONVERSATION_STORE_TIMEOUT_SECONDS`, `CONTEXT_STORAGE_BACKEND`, `CONTEXT_STORAGE_TIMEOUT_SECONDS`, retry and pool settings.
- Retention: `CONVERSATION_RETENTION_DAYS`, Redis ContextStorage TTL, legal hold and deletion job settings.

The default `RUN_QUOTA_BACKEND=memory` enforces user and Session quotas within one process. Set `RUN_QUOTA_BACKEND=redis` with the shared `REDIS_URL` to enforce those quotas atomically across processes; Redis unavailability fails closed. This does not make active Run admission or resource locks cluster-wide: the Host continues to reject multiple workers until the shared admission/lease and resource-lock backend is enabled.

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
