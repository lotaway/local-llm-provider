# Security and Sensitive Data Handling

## Secrets and credential storage

- Keep `.env`, `.admin`, `.auth/`, MCP connection configuration, and client credential files outside source control. The repository ignores the local secret files; deployments must also protect mounted configuration files.
- Set `ADMIN_TOKEN` through a secret manager in production. If the generated `.admin` file is used, it is created with POSIX mode `0600`; an existing file with broader permissions is rejected.
- OAuth access and refresh tokens are stored in the encrypted `.auth/credentials.json` envelope. Set `LLP_AUTH_ENCRYPTION_KEY` from a secret manager before authorizing providers. The key must be backed up separately from the encrypted credential file.
- Client credential files use the `llp-client-credentials` encrypted envelope and `LLP_CLIENT_CREDENTIALS_ENCRYPTION_KEY`. If the dedicated key is unset, `LLP_AUTH_ENCRYPTION_KEY` is used. POSIX credential files must have mode `0600`.
- Plaintext client credential files are rejected by default. For a controlled migration only, set `LLP_ALLOW_PLAINTEXT_CLIENT_CREDENTIALS=true`, migrate the file to the encrypted envelope, then remove the override. Never enable this setting in production.
- Generate a Fernet key with `python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"`. Store it in a secret manager; do not commit it or place it in logs.
- MCP configuration should reference provider credentials with `${auth:provider}` or secrets injected by the process environment with `${env:VARIABLE_NAME}`; do not embed tokens in `env` values. Sensitive environment variable names reject literal values. MCP configuration errors log only connection identity and transport type, not the configuration payload.

## Redaction boundaries

Conversation messages, Run snapshots, API responses, Agent traces, tool observations, and OAuth audit events use the shared sensitive-data redaction utilities. Known credential keys, common token formats, authorization headers, private keys, credentials embedded in database connection URLs, and local filesystem paths are redacted before supported persistence boundaries.

The encrypted CredentialStore is the only supported persistence location for OAuth provider credentials. Access tokens, refresh tokens, API keys, MCP credentials, and other secrets must not be copied into Conversation messages, Session summaries, Long-term Memory, Context Snapshots, Run snapshots, Agent private context, traces, audit fields, logs, or API error details. The encrypted credential envelope is an intentional exception to the no-plaintext-persistence rule; its encryption key must remain outside the credential file and backups.

Redaction is a defense-in-depth control, not a substitute for secret management. Do not place passwords, access tokens, private keys, database connection strings, or other secrets in user prompts, tool output, Agent descriptions, or metadata. New persistence and logging paths must use the shared redaction functions and add negative tests containing representative secrets.

## Transport encryption

- Expose the API over HTTPS in production. When TLS terminates at a reverse proxy or ingress, restrict the application port to that trusted network and configure the proxy to forward requests only from trusted upstreams.
- Use TLS for remote MongoDB, PostgreSQL, Redis, Elasticsearch, Milvus, Neo4j, and object-storage connections whenever those services cross a host or network trust boundary. Use the database vendor's certificate validation rather than disabling verification.
- Do not expose unauthenticated database, cache, model-provider, or MCP endpoints to public networks.

## Encryption at rest and backups

- Enable the storage engine's encryption-at-rest feature or encrypted volume for persistent database and object-storage volumes. The application-level OAuth and client-credential encryption does not encrypt Conversation, Run, Memory, or RAG database contents.
- Encrypt database dumps, filesystem snapshots, and object-storage backups before they leave the trusted storage boundary. Protect backup encryption keys separately and restrict restore permissions.
- Retain encryption keys for as long as corresponding backups must remain restorable. Test restore procedures without copying keys into the backup archive.

## Operational controls

- Restrict access to the process account, secret manager, mounted configuration, database credentials, logs, traces, and backups.
- Rotate compromised credentials immediately. Re-encrypt credential files when rotating encryption keys; retain the old key only for the controlled migration window.
- Review logs and traces for unexpected secret exposure after adding a new integration or persistence path.
- Run the authentication, sensitive-data, snapshot-redaction, trace-redaction, Conversation-redaction, and MCP loader security tests before release.


## Runtime resource quotas

The Agent Host applies bounded defaults to Run input/context payloads, client execution results, HITL decision data, Conversation messages and metadata, Session pagination, Context Snapshots, Session Summaries, memory retrieval, task DAG size, task concurrency, LLM requests/tokens and active Runs. Limits can be tuned through the corresponding variables in `.env.example`; configured values are clamped or rejected within implementation-defined safe ranges.

- Keep the active Run limits enabled in production. They are process-local admission controls and do not replace shared-store coordination in multi-instance deployments.
- Keep per-Run LLM request/token/concurrency budgets and the global model-call concurrency limit enabled.
- Avoid raising payload and task limits to compensate for malformed client requests. Return the stable quota validation error and correct the caller.
- Configure reverse proxies with a request-body size limit as an outer boundary; application model validators enforce limits for the supported Agent payloads.
