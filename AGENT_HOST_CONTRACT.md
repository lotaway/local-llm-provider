# Agent Host M1 Contract

## Endpoints

- `POST /v1/agents/runs`
- `GET /v1/agents/runs/{run_id}`
- `POST /v1/agents/runs/{run_id}/decisions`
- `POST /v1/agents/runs/{run_id}/client-results`
- `GET /v1/agents/sessions/{session_id}/status`

## Run Response

```json
{
  "run_id": "string",
  "session_id": "string",
  "status": "running|completed|failed|waiting_human|waiting_client|max_iterations",
  "current_agent": "string",
  "pending": "object|null",
  "pending_human": "object|null",
  "pending_client_execution": "object|null",
  "state": {}
}
```

## Pending Human

Required fields: `pending_id`, `session_id`, `run_id`, `kind`, `action`, `tool`, `task`, `arguments`, `status`, `expires_at`, `resume_strategy`. Operation-capable pending also carries `effect`, `arguments_fingerprint`, `tool_schema_version`, and the registered `operation` snapshot. Authorization pending may carry `provider`, `scope`, and `authorize_url`; write-outcome pending may carry `request_correlation_id`.
Kinds: `tool_approval`, `mcp_auth_required`, `operation_approval`, `write_outcome_confirmation`.

## Capability Kinds

Capabilities may use `SKILL`, `MCP`, or `REST`. REST capabilities are server-side callable tools with a fixed provider endpoint and an input schema. They are not MCP tools and do not imply an MCP server connection.

## Pending Client Execution

Required fields: `pending_id`, `execution_id`, `session_id`, `run_id`, `kind`, `action`, `tool`, `task`, `arguments`, `execution_location`, `status`, `expires_at`, `resume_strategy`.
`kind/action`: `client_execution_required`.

## Decision Request

```json
{
  "session_id": "string",
  "pending_id": "string",
  "decision": "approve|reject|authorization_completed|cancel|mark_completed|confirm_retry",
  "feedback": "string",
  "data": {}
}
```

## Pending Kind and Decision Mapping

The Runtime validates the decision against the current pending kind. A globally valid decision is not valid for every pending.

| Pending Kind | Allowed Decisions |
| --- | --- |
| `mcp_auth_required` | `authorization_completed`, `reject`, `cancel` |
| `operation_approval` | `approve`, `reject`, `cancel` |
| `tool_approval` | `approve`, `reject`, `cancel` |
| `write_outcome_confirmation` | `mark_completed`, `confirm_retry`, `cancel` |

Unknown decision strings are rejected by HTTP request validation with `422`. A decision that is globally valid but incompatible with the current pending kind is rejected with `409`. An incompatible decision must not consume or clear the pending.

`authorization_completed` confirms identity only. It resumes a read operation through the normal execution path or creates a new `operation_approval` pending for a write operation. It never approves a business write.

Figma REST authorization uses the existing `mcp_auth_required` pending kind for compatibility, with `action=provider_auth_required` and `provider=figma`. It uses the REST transport and REST audit events; it does not create an MCP server or emit MCP tool events.

`operation_approval` and `tool_approval` require an `approve` decision for the current pending id. The Runtime creates an internal, expiring, single-use approval record bound to the run, session, pending, tool, and canonical arguments fingerprint. Request data cannot create or replace this record. The tool still passes the PermissionManager policy gate.

`write_outcome_confirmation` uses `mark_completed` when the user confirms the write already succeeded, `confirm_retry` when the user has verified that the write did not occur and wants a new approval cycle, or `cancel` to stop. It does not accept `approve` or `reject`.

Pending operation metadata is a validation snapshot, not an HTTP execution instruction. The registered callable reconstructs the request from its original arguments and the Runtime rejects mismatched tool definitions, schemas, or operation snapshots.

## Client Result Request

```json
{
  "session_id": "string",
  "execution_id": "string",
  "success": true,
  "data": {},
  "error": "string"
}
```

## Errors

- `404`: run/session not found
- `400`: invalid state or invalid result payload
- `409`: session/pending/execution mismatch, incompatible pending decision, or duplicate-conflict state
- `422`: invalid decision value

## State Rules

- `waiting_human` and `waiting_client` are mutually exclusive.
- Decision/result submission is idempotent for the same pending/execution id.
- Mismatched session or pending/execution id is rejected.

## Session Context Assembly

Each accepted Run receives a new ContextSnapshot assembled from owner-scoped, user-visible Conversation messages. The current Run input is counted separately and is not duplicated in its history window. Previous messages are selected newest-first under the active model tokenizer's context window, then restored to chronological order.

The assembler records the maximum observed Conversation sequence, source message IDs, generation time, policy version, token counts, and truncation reason. It does not mutate Conversation records or restore RuntimeState, private contexts, pending actions, MCP connections, or Skill instances.

The server owns the runtime context policy. Client-supplied Run context cannot override its policy version, reserved token budget, or model context window. The initial policy reserves 1024 tokens for system instructions, developer constraints, and generation overhead. An input that cannot fit the remaining budget is rejected rather than silently truncated.

The first implementation intentionally provides recent Conversation history only. Session summaries and long-term memory references remain separate follow-up tasks and are not represented by fabricated empty records.

## Runtime Environment Context Boundary

Runtime environment context is rebuilt by RuntimeFactory for every Run and is identified by `runtime_environment_version`. The runtime environment key set contains only current-run capabilities and resources: MCP registry, available MCP/Figma tools, available Skills, capabilities, planning hints, and the environment version.

Conversation context uses separate typed keys: `conversation_history`, `session_summary`, `relevant_memories`, and `context_snapshot`. These keys are not part of the runtime environment preservation allowlist. Resetting a Runtime preserves only its current runtime environment; it does not carry Conversation Context or private Agent state forward.

When a waiting Run is rehydrated, the newly created Runtime's environment replaces all persisted environment values. This refreshes Skills, MCP resources, capability declarations, and planning hints under current configuration and authorization. Runtime environment keys are removed from persisted Run snapshots; Conversation Context and snapshot metadata remain separate.

## Context Snapshot Consistency and Audit

Context assembly first captures the latest committed, owner-scoped user-visible Conversation sequence, then reads messages strictly below the next sequence. Messages appended after the captured version are excluded from that Run's snapshot. The snapshot records its sequence version, source message IDs, assembly duration, input/history token counts, per-source token counts, policy version, and truncation reason.

The authenticated Run owner can retrieve snapshot metadata through `GET /v1/agents/runs/{run_id}/context`. The endpoint returns metadata only; Conversation text and memory contents remain excluded from this audit response and from the ordinary Run response.

## Explicit Run Context Policy

Run requests accept a typed `context_policy` object. The backward-compatible default is `continue`, which includes up to 100 recent user-visible messages. `current_only` excludes prior Conversation messages. `window` includes only the requested bounded history count from 1 to 100.

The server maps these modes to a versioned runtime policy. Client-provided `context.runtime_policy` values are ignored and cannot override system/developer instructions, permissions, safety rules, token reserves, or model context limits. The policy mode and effective history limit are stored in the ContextSnapshot metadata and included in the Run idempotency fingerprint.
