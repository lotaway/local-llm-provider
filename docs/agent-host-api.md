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
| GET | `/v1/agents/metrics` | Read aggregate Run and task metrics; admin only |
| POST | `/v1/agents/runs/{run_id}/decisions` | Submit a decision for the current pending action |
| POST | `/v1/agents/runs/{run_id}/client-results` | Submit a result for the matching Client Execution |
| POST | `/v1/agents/runs/{run_id}/cancel` | Cancel a Run |

A Run request accepts `query` or `messages`, optional `session_id`, `idempotency_key`, `context`, `client_capabilities`, `context_policy`, `orchestration_policy`, and `background`. Every accepted Run enters the main Agent orchestration lifecycle; clients cannot select a starting Agent or switch execution modes. The request policy may only narrow the server Agent allowlist and task/concurrency limits.

### Idempotency and Session selection

- Supply a trimmed `Idempotency-Key` header or the `idempotency_key` body field. If both are present, they must match.
- The key is scoped to the authenticated owner and Session. Reuse the same key only for the same logical request and payload.
- If `session_id` is omitted, the server derives a stable Session ID from the authenticated owner and idempotency key. A retry therefore resolves to the same Session.
- If `session_id` is supplied, it must identify an active Session owned by the caller.
- An empty `session_id` is invalid; it is not treated as omission.
- The current Run input is the last user message in `messages`. Earlier committed messages remain in Conversation history.

### Run status semantics

`queued`, `running`, `waiting_human`, and `waiting_client` are non-terminal states. A waiting Run is still active and blocks another Run in the same Session. Only a successfully completed Run produces a user-visible assistant Conversation message. Pending approval and Client Execution payloads are Run state, not Conversation messages.

The Run response exposes a safe projection containing Run/Session identity, status, current Agent, pending action summaries, and a filtered state view. It does not expose private context, credentials, live transports, or internal tool objects.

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


## Run lifecycle events

`GET /v1/agents/runs/{run_id}/events` returns the ordered lifecycle event feed for an authorized Run.

- `limit` accepts 1–500 events and defaults to 100.
- `after_event_id` is an exclusive cursor; the response includes `next_event_id` and `has_more`.
- If the cursor has expired from the bounded event history, `cursor_expired` is true and the response starts from the oldest retained event. Fetch the Run resource again to refresh its current state.
- Event records include task/run IDs, event type, timestamp, status, duration, retry count, and allowlisted metadata.
- Raw prompts, task inputs, result references, pending IDs, credentials, private contexts, and unfiltered error messages are not part of the public event schema.

Lifecycle event types include `plan_created`, `plan_revised`, `task_queued`, `task_started`, `task_waiting`, `task_retry`, `task_completed`, `task_failed`, `task_cancelled`, `run_completed`, `run_failed`, and `run_cancelled`.

A structured streaming consumer may implement `emit_event(payload)` or `on_event(payload)` to receive lifecycle events without mixing them into plain-text token chunks.
