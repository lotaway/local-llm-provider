# Agent Session Release and Compatibility Plan

## Release principles

- Preserve the existing `POST /v1/agents/runs` entry point, Run status vocabulary, HITL decision endpoint, and Client Execution result contract.
- Keep Session continuity in durable Conversation and ContextSnapshot data. Never reuse an old AgentRuntime or RuntimeState to continue a new Run.
- Keep the Agent Run Store authoritative for pending approval and Client Execution recovery.
- Make migrations repeatable and observable. Do not delete or rewrite legacy waiting Run records during a rollout.
- Keep multi-worker deployment disabled until shared Run coordination and fencing are implemented.

## Phase A: Persistence and API compatibility

**Scope:** Session repository, append-only Conversation messages, idempotent Run acceptance, history API, owner-scoped deletion.

**Enablement:** Deploy the schema/index additions and new API endpoints while retaining existing Run request fields. Require idempotency keys for authenticated Run acceptance.

**Acceptance:** Repository uniqueness tests, Run acceptance/recovery tests, owner-isolation tests, deletion and legal-hold tests, backup/restore rehearsal.

**Rollback:** Stop accepting new Agent Runs if authoritative Conversation or Run persistence is unavailable. Restore database and Run Store from a compatible backup. Keep old waiting Run records intact; retry with the original idempotency key.

## Phase B: Context snapshots and Session continuity

**Scope:** Build a fresh ContextSnapshot for each Run from committed Conversation history and authenticated owner-scoped references.

**Enablement:** Start with `context_policy.mode=current_only` for controlled validation, then use `continue` or `window` with bounded `history_limit` after token and latency measurements. Summary and Memory retrieval remain optional derived context.

**Acceptance:** Sequence/version consistency, no overlap between summary coverage and recent history, token-budget tests, untrusted-context tests, and sequential-Run continuity tests.

**Rollback:** Set the request context policy back to `current_only`; retain Conversation records and ContextSnapshots. Do not delete history or reuse prior RuntimeState.

## Phase C: Summary and Long-term Memory

**Scope:** Versioned Session Summaries, asynchronous Memory extraction, scoped retrieval and derived index rebuilds.

**Enablement:** Enable extraction and retrieval independently. Keep raw Conversation as the source of truth. Use bounded retrieval limits and timeouts.

**Acceptance:** Summary version/replay tests, Memory ownership/scope tests, extraction retry tests, deletion propagation tests, and index rebuild verification.

**Rollback:** Omit Summary and Memory context while preserving raw Conversation. Pause extraction workers; do not delete source messages.

## Phase D: Multi-Agent DAG and resource concurrency

**Scope:** Structured AgentTask DAG, bounded per-Run/global concurrency, Pending task registry, resource locks, aggregation and cancellation.

**Enablement:** Start with one task worker per Run and a low global concurrency. Increase `MAX_AGENT_TASK_CONCURRENCY_PER_RUN` and `MAX_AGENT_TASK_CONCURRENCY_GLOBAL` only after pressure tests and latency/error baselines.

**Acceptance:** Dependency ordering, independent task concurrency, multiple Pending correlation, resource conflict, cancellation, retry and uncertain side-effect tests.

**Rollback:** Route new work through the existing sequential Agent path. Preserve active Pending records and reconcile uncertain writes before resuming.

## Phase E: Multi-instance coordination

This phase is **not enabled** by the current implementation. It requires:

- Shared durable Run and idempotency repositories.
- Atomic per-Session admission and state transitions.
- Leases with owner, expiry, renewal and monotonically increasing fencing tokens.
- Stale-worker rejection after lease loss.
- Shared Client registration and Pending ownership.
- Partition and crash recovery tests.

Do not increase `WEB_CONCURRENCY`, `UVICORN_WORKERS`, or `GUNICORN_WORKERS` above one until all requirements pass.

## Release gates

Every phase requires: CI green, TODO test-reference guard green, migration rehearsal, backup/restore verification, observability review, and a documented rollback owner. Do not advance a phase while a waiting Run, uncertain side effect, or deletion/legal-hold job cannot be safely reconciled.
