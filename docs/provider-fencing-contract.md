# Provider fencing contract

## Host contract

When a write-capable tool acquires a Redis resource lease, `CallableToolAgent` validates the fencing token immediately before provider dispatch and adds these values to the provider execution context:

- `_resource_fencing_key`: the opaque resource key used by the Host lock manager.
- `_resource_fencing_token`: the monotonically increasing integer token issued for that resource lease.

The Host-side validation prevents dispatch with a token that is already stale at the time of the check. It does not make a remote side effect atomic with that check.

When a fencing token exists, the Host also requires the tool to declare `provider_fencing="atomic"` and expose an `execute_fenced` method. Missing declaration or executor is a fail-closed tool error; the Host never falls back to the ordinary callable path.

## Provider requirements

A provider that performs a mutation and claims stale-worker protection MUST:

1. Read both fencing context values from the execution context.
2. Persist the highest accepted fencing token for each resource in the same authoritative store that protects the mutation.
3. Compare the incoming token with the stored token and apply the mutation in one atomic transaction or conditional write.
4. Reject an incoming token lower than the stored token without applying the mutation.
5. Keep operation idempotency separate from fencing; repeated calls with the same valid token can still duplicate a side effect.
6. Return a distinct stale-fencing error so the Host can report and observe the rejection.

A provider must not claim atomic fencing if it only calls the Host's Redis validator before sending a request to another service. A worker can lose its lease after that check and before the downstream side effect.

## Provider implementation patterns

For a provider whose mutation is stored in SQL, perform the token comparison and mutation in one database transaction, using a per-resource fencing row and a conditional update. For a provider backed by Redis, use a Lua script or another atomic Redis operation that compares the token and applies the mutation together.

For an HTTP or MCP integration, the adapter may transmit the resource key and token only when the downstream service explicitly implements this contract. A header or tool argument by itself provides no protection; the downstream service must persist and enforce the token atomically.

### MCP declaration and metadata

An MCP write tool advertises support with the annotation `x-agent-fencing: atomic`. The Host forwards the token using standard request metadata:

```json
{
  "_meta": {
    "agent_fencing": {
      "resource_key": "mcp:provider:resource",
      "token": 42,
      "operation_id": "operation-1"
    }
  }
}
```

HTTP and stdio MCP transports preserve this metadata. The MCP server must validate the token and commit the mutation atomically. Merely accepting or ignoring the metadata does not satisfy the contract.

Read-only tools do not need a fencing token. In Redis lock mode, write tools that cannot enforce this contract are rejected before provider dispatch. In memory lock mode, no fencing token is issued and the existing callable path remains available.

## Required provider tests

- A valid token can apply a mutation.
- A later token supersedes an earlier token for the same resource.
- A stale token is rejected and does not mutate provider state.
- Concurrent mutations cannot interleave token validation and state changes.
- Duplicate requests are independently protected by an idempotency key.
