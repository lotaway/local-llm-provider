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

Required fields: `pending_id`, `session_id`, `run_id`, `kind`, `action`, `tool`, `task`, `arguments`, `status`, `expires_at`, `resume_strategy`.
Kinds: `tool_approval`, `mcp_auth_required`.

## Pending Client Execution

Required fields: `pending_id`, `execution_id`, `session_id`, `run_id`, `kind`, `action`, `tool`, `task`, `arguments`, `execution_location`, `status`, `expires_at`, `resume_strategy`.
`kind/action`: `client_execution_required`.

## Decision Request

```json
{
  "session_id": "string",
  "pending_id": "string",
  "decision": "approve|reject|authorization_completed|cancel",
  "feedback": "string",
  "data": {}
}
```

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
- `409`: session/pending/execution mismatch or duplicate-conflict state

## State Rules

- `waiting_human` and `waiting_client` are mutually exclusive.
- Decision/result submission is idempotent for the same pending/execution id.
- Mismatched session or pending/execution id is rejected.
