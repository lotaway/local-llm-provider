# External authorization and MCP access

This project is a **single-user client**. Credentials are stored per provider, not per end user.
MCP servers run independently; this repository only connects to them over stdio, HTTP, or SSE.

## Configuration

Set the connection config path and define one or more connections:

```bash
LLP_MCP_CONNECTIONS_FILE=/path/to/mcp.yaml
LLP_MCP_DEFAULT_SAFETY=MEDIUM
```

`mcp.yaml`:

```yaml
connections:
  - name: github_remote
    transport: http
    url: https://api.githubcopilot.com/mcp/
    auth: github
    scopes: ["repo", "read:user"]
    redirect_uri: http://localhost:8434/auth/github/callback
    read_only: false
    max_response_chars: 24000
    tools:
      - search_repositories
      - get_file_contents
      - create_or_update_file
```

`transport` accepts `stdio`, `http`, and `sse`. `auth` selects the credential provider used to
inject `Authorization: Bearer <token>` into HTTP/SSE requests. `${auth:<provider>}` in `env`
resolves to the same credential for local stdio servers. `tools` is an allowlist; discovered
tools outside it are ignored. Each entry may set `allow`, `safety`, `read_only`, and
`requires_human`. `read_only: true` drops write tools for the whole connection.

## GitHub OAuth App registration

Using GitHub Remote MCP with standard OAuth requires a pre-registered GitHub OAuth App (or GitHub App). Dynamic Client Registration is not used.

1. Open GitHub Developer Settings:
   - Personal account: `https://github.com/settings/developers`
   - Organization: `https://github.com/organizations/<org>/settings/applications`
2. Create an **OAuth App** (or use a GitHub App if you need installation-level access).
3. Set the callback URL to match your local service, for example:
   - `http://localhost:8434/auth/github/callback`
4. Copy the **Client ID** and **Client Secret** into `.env`:

```env
GITHUB_CLIENT_ID=<client-id>
GITHUB_CLIENT_SECRET=<client-secret>
GITHUB_BASE_URL=https://github.com
```

5. In your MCP connection config, set `auth`, `scopes`, and `redirect_uri`:

```yaml
connections:
  - name: github
    transport: http
    url: https://api.githubcopilot.com/mcp/
    auth: github
    scopes: ["repo", "read:user"]
    redirect_uri: http://localhost:8434/auth/github/callback
```

When authorization is required, the agent generates an authorize URL and opens the system browser. After the user completes GitHub authorization, the callback stores the token and the pending MCP tool call can be replayed.

## OAuth Callback Deployment Model

- **Local localhost callback (supported, default):** server exposes `/auth/{provider}/callback` on localhost. Best for local desktop/dev. PKCE state/verifier remain server-side.
- **Remote HTTPS callback (supported with deployment config):** deploy the same callback endpoint behind HTTPS with a stable public domain and matching provider redirect URI. Requires secure cookie/proxy/TLS hardening at deployment layer.
- **Client receives code (not supported in M1):** would require moving PKCE verifier/state binding to client-safe handoff and a new exchange contract. Current server-side state store does not support this mode.

## Credentials

| Variable | Purpose |
| --- | --- |
| `GITHUB_CLIENT_ID` / `GITHUB_CLIENT_SECRET` | GitHub OAuth App / GitHub App credentials for standard OAuth |
| `GITHUB_BASE_URL` | GitHub Enterprise Server base URL; defaults to `https://github.com` |
| `FIGMA_CLIENT_ID` / `FIGMA_CLIENT_SECRET` | Figma private OAuth app credentials |
| `FIGMA_REDIRECT_URI` | Figma callback URL; defaults to `http://localhost:8434/auth/figma/callback` |
| `FIGMA_ALLOWED_SCOPES` | Space-separated allowlist mirroring the scopes enabled on the Figma OAuth app |
| `LLP_AUTH_CREDENTIALS_FILE` | Token store, default `.auth/credentials.json` |
| `LLP_AUTH_FLOWS_FILE` | Short-lived OAuth state store, default `.auth/oauth_flows.json` |
| `LLP_AUTH_AUDIT_FILE` | JSONL audit log, default `.auth/audit.jsonl` |

Token files are written atomically with `0600` permissions. The `/auth/*/callback`,
`/auth/*/device`, and `/auth/*/device/poll` endpoints are public so a browser or CLI can finish
a flow; every other `/auth/*` endpoint requires the same admin token as `/v1/*`.

Agent Host Adapter endpoints are exposed under `/v1/agents/*` and are protected by the same `/v1`
admin-token middleware. Remote clients should not receive the server admin token as a long-lived
shared secret; local single-user mode may store it in OS secure storage on the client host, while
remote deployments should introduce a revocable, least-privilege client credential layer before
exposing Agent APIs beyond a trusted network.

## Figma OAuth and REST API

Figma uses a private OAuth app and Authorization Code + PKCE. Personal access tokens and plan access tokens are not used. Configure the app callback and scopes to exactly match `FIGMA_REDIRECT_URI` and `FIGMA_ALLOWED_SCOPES`. If the redirect variable is omitted, the local callback `http://localhost:8434/auth/figma/callback` is used. Explicit redirect values must match the registered callback exactly.

Required configuration:

```env
FIGMA_CLIENT_ID=<client-id>
FIGMA_CLIENT_SECRET=<client-secret>
FIGMA_REDIRECT_URI=http://localhost:8434/auth/figma/callback
FIGMA_ALLOWED_SCOPES=current_user:read file_metadata:read file_content:read file_comments:read file_comments:write file_versions:read folders:read folder_metadata:read library_content:read library_assets:read selections:read
```

The app must be a private OAuth app owned by the user's Figma team. Existing OAuth apps must be republished using Figma's updated publishing flow introduced in November 2025; private apps are limited to the associated organization and do not require Figma review. `FIGMA_ALLOWED_SCOPES` is an explicit mirror of the scopes enabled in the Figma app. The provider rejects missing configuration, unregistered redirect URIs, and scopes outside this allowlist. The client secret is sent with HTTP Basic authentication to the token and refresh endpoints; it is never placed in request bodies, status responses, pending payloads, or audit records. The configured refresh endpoint follows the current implementation task contract. Figma's changelog recommends the shared `/v1/oauth/token` endpoint for refresh, while its current OAuth documentation still describes `/v1/oauth/refresh`; the changelog says the legacy endpoint remains supported for now. Revisit this before Figma retires the legacy route.

Figma shares the existing `/auth/{provider}/*` routes, credential store, status, revoke, and audit lifecycle. Device flow and installation tokens are unsupported and return HTTP 400 with `unsupported_auth_flow`. Figma has no remote revoke endpoint; revoke removes the local credential and records an audit event. To revoke the app grant at Figma, the user must disconnect it in Figma's authorized-app settings.

The `task_figma` agent registers REST callables in the shared callable tool registry. It does not create an MCP server or use MCP transport/auth events. The API host is fixed to `https://api.figma.com`; each callable declares its method, endpoint id, path template, query/body schema, effect, and permission. LLM arguments cannot provide an arbitrary URL, host, method, or path.

Available REST tool groups include current-user profile, file metadata/content/nodes, comments, file versions, folders/files, published components/styles, and component/style metadata. Comment creation is non-idempotent and requires independent approval. The `selections:read` scope is listed by Figma, but the published REST OpenAPI specification currently exposes no corresponding selection endpoint; no guessed endpoint is registered. The selection tool remains deferred until Figma documents a REST endpoint. If a request may have reached Figma but its result cannot be confirmed, the run enters `write_outcome_confirmation`; it is never automatically retried. When durable Agent Run storage is enabled, non-idempotent REST writes persist a recovery-confirmation pending and a pre-consumed approval checkpoint before the HTTP request. If that checkpoint cannot be saved, the write is not sent. After a restart, the pending can be resolved with `mark_completed`, `confirm_retry`, or `cancel` without replaying the original request.

## OAuth endpoints

| Method | Path | Description |
| --- | --- | --- |
| GET | `/auth/{provider}/authorize?redirect_uri=&scopes=` | Start Web Authorization Code + PKCE; returns `state` and `authorize_url` |
| GET | `/auth/{provider}/callback?state=&code=` | Exchange the code, save the token, return metadata only |
| POST | `/auth/{provider}/device?scopes=` | Start Device Code Flow; returns `user_code` and `verification_uri` |
| GET | `/auth/{provider}/device/poll?device_code=` | Poll until completion; returns `status: pending` or token metadata |
| POST | `/auth/{provider}/refresh` | Refresh the stored token |
| POST | `/auth/{provider}/revoke` | Revoke and delete the stored token |
| POST | `/auth/{provider}/installation` | GitHub App installation token from `app_id`, `installation_id`, `private_key` |
| GET | `/auth/{provider}/status` | Token metadata without secrets |

Example CLI device flow:

```bash
curl -X POST "http://localhost:8434/auth/github/device?scopes=repo"
curl "http://localhost:8434/auth/github/device/poll?device_code=<device_code>"
```

For GitHub App access, send the PEM private key in the `private_key` JSON field. The client signs
a short-lived app JWT and exchanges it for an installation token; no user PAT is required.

## Protocol, pagination, and truncation

Connections negotiate `2025-03-26`, `2024-11-05`, then `2024-10-07` during `initialize`.
`tools/list` follows `nextCursor` across pages. `max_response_chars` truncates large tool results
and records `{"truncated": true, ...}` instead of flooding the agent context. A `401` triggers
WWW-Authenticate/RFC9728 metadata logging and one token refresh + retry.

## Write approval and audit

Write-like tools require the PermissionManager gate and an independent approval. The runtime stores the exact tool name, arguments, operation snapshot, and canonical arguments fingerprint. Agent decisions are submitted with `session_id`, `run_id`, `pending_id`, and a decision compatible with the pending kind:

| Pending kind | Allowed decisions |
| --- | --- |
| `mcp_auth_required` | `authorization_completed`, `reject`, `cancel` |
| `operation_approval` | `approve`, `reject`, `cancel` |
| `tool_approval` | `approve`, `reject`, `cancel` |
| `write_outcome_confirmation` | `mark_completed`, `confirm_retry`, `cancel` |

`authorization_completed` confirms identity only. Read operations resume through the normal execution path; write operations create a new `operation_approval` pending and do not execute until independently approved. Approval credentials are internal, expiring, single-use records bound to run/session/pending/tool/arguments. The tool still passes the PermissionManager policy gate. A non-idempotent write with an unknown outcome requires `mark_completed`, `confirm_retry`, or `cancel`; it is never blindly replayed. Globally unknown decisions return HTTP 422; a decision incompatible with the pending kind returns HTTP 409 without consuming the pending. Decision handling is idempotent for previously decided pending ids. REST and MCP tool events use separate audit semantics. Access tokens are never written to audit records.

## Agent HITL browser behavior

When MCP auth is required, the runtime returns a HITL pending payload containing `authorize_url`.
Automatic browser opening is disabled by default. Set `LLP_AUTH_OPEN_BROWSER=true` only for trusted
local desktop sessions where the agent process shares the user's browser session. Remote or
container deployments should leave it disabled and let the Host/client open the URL after explicit
user confirmation.

No proxy MCP server is hosted here, so there is no token passthrough layer to maintain. The client
injects credentials only into the endpoint selected in the connection config.

## Adding another provider

Provider code is split by platform:

- `infrastructure/external_auth/providers/base.py`: shared `Token`, `DeviceGrant`, and `AuthProvider`
- `infrastructure/external_auth/providers/github.py`: GitHub-specific implementation
- `infrastructure/external_auth/providers/__init__.py`: `PROVIDERS` registry and `build_provider()`

To add a new platform:

1. Add env token fallbacks in `infrastructure/external_auth/credentials.py`.
2. Create `infrastructure/external_auth/providers/<platform>.py` with an `AuthProvider` subclass.
3. Register it in `infrastructure/external_auth/providers/__init__.py`:

   ```python
   from infrastructure.external_auth.providers.figma import FigmaProvider

   PROVIDERS = {"github": GitHubProvider, "figma": FigmaProvider}
   ```

4. Point a connection at it with `auth: <provider>` and the desired `scopes`.

The routes, token store, transport injection, policy filtering, and audit log are shared; no
per-user identity or multi-user changes are needed for Tencent Docs, Figma, or Google Docs.

Figma implementation references:

- <https://developers.figma.com/docs/rest-api/oauth-apps/>
- <https://developers.figma.com/docs/rest-api/authentication/>
- <https://developers.figma.com/docs/rest-api/changelog/>
- <https://developers.figma.com/docs/rest-api/republish-oauth-apps/>

