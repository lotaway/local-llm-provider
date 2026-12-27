# Agent Host Operations

## Deployment topology

Production must enable `AGENT_RUN_STORE_ENABLED=true`. The default `AGENT_RUN_STORE_BACKEND=file` writes JSON snapshots to `AGENT_RUN_STORE_PATH` on a durable, backed-up volume. `AGENT_RUN_STORE_BACKEND=redis` stores each Run snapshot under an independent Redis key and uses atomic version compare-and-set writes; configure `REDIS_URL` and `AGENT_RUN_STORE_REDIS_PREFIX`. The Redis backend is shared durable storage with per-Run CAS and version-aware Run/Session read refresh. Redis mode also shares idempotency reservations, Client Registry and global Task/LLM concurrency. Live Runtime instances and the default TaskResultStore remain process-local, while multi-Host orchestration DAGs, task outputs, Pending records, budgets and deadlines are persisted in shared Run snapshots and task lease checkpoints. In multi-Host mode, AgentTaskDispatcher now claims a Redis task execution lease before dispatch, renews it while the agent is running, checkpoints execution/Pending phases and carries the task ownership epoch in the agent execution context. MCP calls include this task epoch under the agent_fencing metadata. These leases prevent concurrent dispatch of the same task and mark interrupted non-idempotent writes uncertain. The scheduler persists the DAG and result snapshot before and after each task batch; after the owner worker lease expires, a replacement Host can atomically increment the Run owner epoch and rebuild a compatible checkpointed orchestration Runtime. Running Runs without a compatible recovery checkpoint, Runs that failed before their first checkpoint, and incompatible snapshots still fail closed with HTTP 503. The default in-memory ContextStorage is suitable only for development; production should select Redis or PostgreSQL and configure its timeout, retry and pool settings.

The Agent Host supports multiple independent single-process instances when every instance uses the shared Redis Run Store, Redis active-Run admission, Redis resource locks, Redis global concurrency, Redis Run quotas, and registers a unique `AGENT_HOST_WORKER_ID` with its direct `AGENT_HOST_PUBLIC_URL`, and shares an `AGENT_HOST_INTERNAL_TOKEN` of at least 32 characters with peer instances. Startup rejects worker registration unless all five shared backends are configured as `redis`. The URL must be the worker's root HTTP(S) origin, reachable by peer instances; do not use a load balancer URL or include a path prefix. Generate `AGENT_HOST_INTERNAL_TOKEN` with `openssl rand -hex 32` and use the same secret on every instance; do not expose it to clients. Because the secret is sent in an internal request header, use HTTPS or a trusted private network between Host instances. Setting the public URL without an explicit worker ID, or enabling registration without the Redis Run Store, fails startup. `AGENT_HOST_WORKER_LEASE_SECONDS`, `AGENT_HOST_WORKER_HEARTBEAT_SECONDS` and `AGENT_HOST_WORKER_REGISTRY_PREFIX` control registration. `AGENT_TASK_EXECUTION_LEASE_SECONDS` controls the per-task Redis lease duration (5–3600 seconds; default 30). Run snapshots record the accepting worker ID. Run reads, context/events queries, Session status, decisions, Client results and cancellation are forwarded to the owner while its lease is online; idempotency replay returns the shared accepted-Run snapshot without reconstructing a remote live Runtime. Original client authentication headers are preserved and checked again by the owner. A missing or expired owner lease triggers CAS takeover only when a compatible running orchestration checkpoint exists; otherwise the request fails closed with HTTP 503. A replacement Host increments the Run owner epoch before rehydrating the Runtime, and stale owners cannot update the Run snapshot or task lease. `AGENT_HOST_FORWARD_TIMEOUT_SECONDS` controls the forwarding timeout. Each instance must run one application process; `WEB_CONCURRENCY`, `UVICORN_WORKERS`, and `GUNICORN_WORKERS` values greater than one are rejected. When the Redis Run Store backend is enabled, Client registration, capability snapshots, heartbeat and disconnect state are stored in Redis under `RUN_CLIENT_REGISTRY_REDIS_PREFIX`; heartbeat expiry and offline transitions are checked atomically. The default file backend keeps the existing process-local Client Registry. When both `AGENT_RUN_STORE_BACKEND=redis` and `RESOURCE_LOCK_BACKEND=redis` are enabled, Run mutations and Session acceptance use Redis resource leases and refresh the Run snapshot again after acquiring the lease. The Redis backend rejects refresh of a Run currently marked running on another worker rather than reconstructing and mutating it locally. Final assistant Conversation persistence uses a durable `final_message_pending` outbox flag: the Host saves the intent before append, appends with a stable idempotency key, and reconciles the message by that key after a lost acknowledgement or restart. A failed Conversation append does not rewrite a completed Runtime result as a failed Run. The JSON Run Store rehydrates waiting Runs only. The Redis Run Store can resume a running Run only when its orchestration DAG/result checkpoint and Task lease state are compatible. Runs without the required first checkpoint, incompatible snapshots, and unsupported execution modes remain fail closed. Treat such Runs as interrupted and reconcile external side effects before retrying.

Do not assume Redis or PostgreSQL ContextStorage makes the Host multi-instance safe. Active-Run admission can use Redis leases by setting `RUN_ADMISSION_BACKEND=redis`; each accepted Run renews its lease until a terminal transition, and waiting Run leases are renewed during Host startup recovery. The default remains process-local memory. In Redis Run Store mode, idempotency reservations and Client registrations are shared through Redis; when Redis resource locking is enabled, Run mutation locks are also shared. Live Runtime instances and active asyncio tasks remain process-local; run-specific requests are forwarded to the owner while its lease is online, and a replacement Host reconstructs Runs only from compatible orchestration DAG/result checkpoints. Session deletion is forwarded to the active Run owner while its worker lease is online. If the owner worker lease is missing or expires, the delete route may fall back to a replacement Host; the replacement checks the Redis worker directory and may claim the Mongo deletion job only when the previous owner is no longer online. The job owner is atomically rebound to the replacement worker, and progress/completion/retry writes are conditional on the current worker owner so a stale worker cannot finalize a job after takeover. Checkpointed orchestration Run reads and mutations can trigger owner takeover after the previous worker is confirmed offline; legacy single-Agent Runs and active Runs without a compatible checkpoint fail closed. Session deletion retains its separate idempotent job takeover path. Session acceptance locks and MCP/REST/Skill resource locks can use Redis leases by setting `RESOURCE_LOCK_BACKEND=redis`; leases use ownership tokens, TTL renewal and monotonically increasing fencing tokens. The fencing token is validated against the current Redis counter immediately before dispatch. In Redis lock mode, write providers must declare `provider_fencing="atomic"` and implement `execute_fenced`; the Host rejects missing declarations or executors instead of falling back to ordinary writes. MCP providers declare `x-agent-fencing: atomic` and receive the resource key, token and optional operation ID through `_meta.agent_fencing` over HTTP or stdio. The downstream provider must still compare the token and commit the side effect atomically in its authoritative store; a declaration alone is not proof of conformance. See [Provider fencing contract](provider-fencing-contract.md) and require provider-specific conformance tests. Set `GLOBAL_CONCURRENCY_BACKEND=redis` to enforce `MAX_AGENT_TASK_CONCURRENCY_GLOBAL` (default 8) and `MAX_LLM_CONCURRENCY_GLOBAL` (default 2) through shared Redis lease semaphores. In single-process mode, the defaults use in-memory limiters. Per-Run Task concurrency is controlled by `AGENT_ORCHESTRATION_MAX_PARALLEL_TASKS` (default 4), and per-Agent concurrency by `AGENT_ORCHESTRATION_MAX_PARALLEL_PER_AGENT` (default 2); do not configure a separate `MAX_AGENT_TASK_CONCURRENCY_PER_RUN` value. Configure `GLOBAL_CONCURRENCY_REDIS_PREFIX` and `GLOBAL_CONCURRENCY_LEASE_SECONDS`; each in-flight slot is renewed while held and released on exit. A multi-instance deployment requires shared Run snapshots, idempotency reservations, Client Registry, active-Run leases, quota/global concurrency controls, owner-worker forwarding and provider-side stale-worker rejection.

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
- Tools and background work: `MAX_TOOL_CALLS_PER_RUN`, `MAX_AGENT_TASK_CONCURRENCY_GLOBAL`, `MAX_BACKGROUND_TASK_CONCURRENCY`, `MAX_BACKGROUND_TASK_QUEUE_SIZE`.
- MCP: `MCP_REQUEST_TIMEOUT_SECONDS`, `MCP_MAX_RESPONSE_CHARS`.
- Agent orchestration concurrency: `AGENT_ORCHESTRATION_MAX_PARALLEL_TASKS` (default 4) and `AGENT_ORCHESTRATION_MAX_PARALLEL_PER_AGENT` (default 2); these settings are server-owned and are not accepted in Run request payloads.
- Global concurrency: `MAX_AGENT_TASK_CONCURRENCY_GLOBAL` (default 8), `MAX_LLM_CONCURRENCY_GLOBAL` (default 4), `GLOBAL_CONCURRENCY_BACKEND`, `GLOBAL_CONCURRENCY_REDIS_PREFIX`, `GLOBAL_CONCURRENCY_LEASE_SECONDS`; Redis mode shares the Task and LLM global concurrency ceilings across Hosts.
- Run Store, idempotency, Client Registry and Runtime worker routing: `AGENT_RUN_STORE_BACKEND=file|redis`, `AGENT_RUN_STORE_REDIS_PREFIX`, `AGENT_RUN_STORE_ENABLED`, `AGENT_RUN_STORE_PATH`, `RUN_IDEMPOTENCY_REDIS_PREFIX`, `RUN_IDEMPOTENCY_RESERVATION_LEASE_SECONDS`, `RUN_CLIENT_REGISTRY_REDIS_PREFIX`, `AGENT_HOST_WORKER_ID`, `AGENT_HOST_PUBLIC_URL`, `AGENT_HOST_INTERNAL_TOKEN`, `AGENT_HOST_WORKER_LEASE_SECONDS`, `AGENT_HOST_WORKER_HEARTBEAT_SECONDS`, `AGENT_HOST_WORKER_REGISTRY_PREFIX`, `AGENT_HOST_FORWARD_TIMEOUT_SECONDS`; multi-instance mode uses the shared `REDIS_URL`, per-Run optimistic CAS versions, atomic idempotency reservations, shared Client state and owner-worker forwarding.
- Persistence: `CONVERSATION_STORE_TIMEOUT_SECONDS`, `CONTEXT_STORAGE_BACKEND`, `CONTEXT_STORAGE_TIMEOUT_SECONDS`, retry and pool settings.
- Retention: `CONVERSATION_RETENTION_DAYS`, Redis ContextStorage TTL, legal hold and deletion job settings.

The default `RUN_QUOTA_BACKEND=memory` enforces user and Session quotas within one process. Set `RUN_QUOTA_BACKEND=redis` with the shared `REDIS_URL` to enforce those quotas atomically across instances; Redis unavailability fails closed. Multi-instance deployments must also enable Redis Run Store, active-Run admission, resource locks and global concurrency, and configure owner-worker registration.

Do not raise limits solely to remove a quota error. Check active work, queue backlog, token use, memory pressure, and provider capacity first.

## Agent one-click regression

Run the Agent workflow regression from the repository root:

```bash
python scripts/test_agent.py
```

The Python runner executes focused pytest groups for planning, delegation, DAG scheduling, task dispatch, Pending/resume, cancellation, result aggregation, Host API, authorization, task leases, worker recovery and resource limits. It runs locally and does not require GitHub Actions or a shell-specific test implementation. Third-party services are managed only by the repository's `docker-compose.env.yml`. The runner never starts containers or creates test services. Reuse the existing Compose Redis service; if it is not running, start that declared service with `docker compose -f docker-compose.env.yml up -d redis` rather than creating another Redis container.

Optional checks:

```bash
REDIS_URL=redis://:123123@127.0.0.1:6379/0 LLP_RUN_REDIS_INTEGRATION=1 python scripts/test_agent.py
OPENAI_BASE_URL=http://127.0.0.1:8000/v1 OPENAI_MODEL="your-model-id" LLP_RUN_REAL_PLANNER_EVAL=1 python scripts/test_agent.py
LLP_RUN_LOCAL_AGENT_SMOKE=1 python scripts/test_agent.py
LLP_RUN_GPU_CHECK=1 python scripts/test_agent.py
LLP_RUN_FULL_TEST_SUITE=1 python scripts/test_agent.py
```

The real Planner evaluation sends decision cases to the configured OpenAI-compatible model endpoint. It validates planning decisions and plan structure; it does not by itself prove that an entire Agent Run executed through every real external tool. The local Agent smoke test uses the configured project model runtime. The GPU check verifies that the selected Python environment can execute a PyTorch tensor operation on its CUDA/ROCm device. Run it in the WSL ROCm environment for AMD GPU verification. The full pytest option runs the repository test suite after the focused Agent checks.

## Agent resource-limit regression

Run the local regression suite from the repository root:

```bash
python scripts/test_agent.py
```

The default run covers DAG scheduling, per-Agent and global Task concurrency, LLM budget/global concurrency, observability events, RuntimeFactory policy and HTTP rejection of client concurrency overrides.

Optional checks:

```bash
REDIS_URL=redis://:123123@127.0.0.1:6379/0 LLP_RUN_REDIS_INTEGRATION=1 python scripts/test_agent.py
LLP_RUN_FULL_TEST_SUITE=1 python scripts/test_agent.py
OPENAI_BASE_URL=http://127.0.0.1:8000/v1 OPENAI_MODEL="your-model-id" LLP_RUN_REAL_PLANNER_EVAL=1 python scripts/test_agent.py
```

The Redis check uses two independent Redis clients to verify shared global capacity. The real Planner evaluation requires an available OpenAI-compatible endpoint and records its results under `artifacts/planner-decision-evaluation.jsonl`. The real endpoint evaluation checks Planner decisions; it does not replace production GPU load testing or Provider-specific concurrency validation.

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
5. Start the registered single-process Host instances with unique worker IDs and direct URLs. Verify `/health/ready`, worker leases, Run/Session ownership, owner forwarding, pending expiry and idempotency lookups before accepting traffic.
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
