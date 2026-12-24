# Provider fencing contract

## Host contract

When Redis resource locking is enabled, `CallableToolAgent` applies fencing to write-capable tools:

- A write provider must declare `provider_fencing="atomic"`.
- Its callable must implement `execute_fenced(query, task, context, resource_key, fencing_token, operation_id, run_id, task_id, run_owner_epoch, task_epoch)`; the Run/Task arguments are optional only for non-distributed calls.
- The Host validates the token immediately before dispatch and fails closed when the declaration, executor, or current-token validation is missing.
- During the call, the execution context contains `_resource_fencing_key` and `_resource_fencing_token`. When a distributed Task lease is active, the provider also receives `run_id`, `task_id`, `run_owner_epoch`, and `task_epoch` as explicit arguments; malformed epochs are rejected before provider invocation.
- The Host does not fall back to the ordinary callable for a write operation when Redis fencing is active.

MCP providers may declare `x-agent-fencing: atomic`. The MCP HTTP/stdio adapter passes the resource key, fencing token, and stable operation ID through `_meta.agent_fencing`. In distributed AgentTaskDispatcher execution, the same metadata also contains `task_execution: { run_id, task_id, worker_id, epoch, run_owner_epoch }`. A provider that supports task takeover must persist the highest accepted `(run_owner_epoch, task_epoch)` pair for each `(run_id, task_id)` and atomically reject a lexicographically older pair at the side-effect commit boundary. The task and Run owner epochs supplement resource fencing; they do not replace the resource-scoped token or operation idempotency. A higher Run owner epoch permits a replacement Host to claim the task before the previous task lease TTL expires, so providers must reject the previous epoch pair even if the old worker is still executing.

The Host-side check prevents dispatch with a token that is already stale at check time. It does not make an external side effect atomic with that check.


## Authoritative operation reconciliation

A non-idempotent write tool may declare an optional read-only status tool in its MCP annotations:

- `x-agent-fencing: atomic`
- `x-agent-reconciliation-tool: get_operation_status`

The named reconciliation tool must be registered on the same MCP connection and classified as `read`. Its input schema must accept `operation_id`, `resource_key`, `run_id`, `task_id`, `run_owner_epoch`, and `task_epoch`. It may additionally accept the original operation descriptor.

The reconciliation tool returns one of:

- `{"outcome":"completed","result":...,"evidence_ref":"..."}`
- `{"outcome":"not_applied","evidence_ref":"..."}`
- `{"outcome":"unknown"}`

The provider must make this query authoritative for the operation ID and fencing identity. A timeout, malformed response, missing evidence reference, or unavailable status tool is treated as unknown and falls back to the operator Pending flow. The Host never interprets a missing record as not-applied unless the provider contract explicitly guarantees that conclusion.

## Provider requirements

A provider that performs a mutation and claims stale-worker protection MUST:

1. Implement the fenced execution contract and read the resource key and token supplied by the Host.
2. Persist the highest accepted fencing token for each resource in the same authoritative store that protects the mutation.
3. Compare the incoming resource token with the stored token and apply the mutation in one atomic transaction or conditional write.
4. When Run/Task epochs are supplied, persist the highest accepted `(run_owner_epoch, task_epoch)` pair for each `(run_id, task_id)` in the authoritative store.
5. Compare both Run/Task epochs and the resource token in the same side-effect transaction; reject stale values without applying the mutation.
6. Enforce operation idempotency independently from fencing: repeated calls with the same operation ID must not duplicate the mutation and must return the recorded operation outcome.
7. Return a distinct stale-fencing error so the Host can report and observe the rejection.

A provider must not claim atomic fencing if it only calls the Host's Redis validator before sending a request to another service. A worker can lose its lease after that check and before the downstream side effect.

## Provider implementation patterns

For a provider whose mutation is stored in SQL, perform the token comparison and mutation in one database transaction, using a per-resource fencing row and a conditional update. For a provider backed by Redis, use a Lua script or another atomic Redis operation that compares the token and applies the mutation together.

For an HTTP or MCP integration, the adapter may transmit the resource key, token, and operation ID only when the downstream service explicitly implements this contract. A header, tool argument, MCP metadata field, or `provider_fencing="atomic"` declaration by itself provides no protection; the downstream service must persist and enforce the token atomically.

Read-only tools do not need a fencing token. Write tools that cannot enforce this contract must not be described as protected against stale workers.

## Required provider conformance tests

- A valid token can apply a mutation.
- A later token supersedes an earlier token for the same resource.
- A stale token is rejected and does not mutate provider state.
- Concurrent mutations cannot interleave token validation and state changes.
- Duplicate requests are independently protected by an idempotency key.
- The provider verifies that the resource key and operation ID are bound to the intended mutation.