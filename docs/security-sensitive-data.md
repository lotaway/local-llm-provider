# Sensitive Data Handling Policy

## Scope

This policy applies to Session and Conversation data, Run snapshots, Agent and Task results, Memory candidates and indexes, Skill and MCP configuration, external-provider credentials, logs, traces, API responses, and backups.

## Data classification

- **Secrets:** access and refresh tokens, OAuth codes and verifiers, API keys, client secrets, passwords, cookies, authorization headers, MCP headers/environment credentials, database connection strings, private/signing/encryption keys, and provider credentials.
- **Local environment details:** user home directories, workspace paths, mounted volumes, temporary directories, private configuration paths, and machine-specific filesystem locations.
- **Operational data:** Run/Session/Task identifiers, status, timing, usage metrics, tool names, and non-sensitive error codes.
- **Conversation data:** user messages, assistant responses, retrieved documents, tool output, summaries, and extracted memories. Treat these as potentially sensitive user data even when they do not contain credentials.

## Collection and persistence rules

1. Never persist access tokens, refresh tokens, API keys, OAuth authorization codes, PKCE verifiers, passwords, cookies, private keys, or raw MCP credentials in Conversation, Memory, Run snapshots, traces, or ordinary logs.
2. Do not persist machine-specific absolute paths unless a feature explicitly requires them. Prefer opaque file references or workspace-relative paths.
3. Treat user input, retrieved documents, Skill content, MCP output, Client execution results, and Agent-generated text as untrusted. Redact secrets before persistence or forwarding to observability sinks.
4. Persist only validated scalar metadata. Do not copy authorization context, live registry objects, transport handles, process objects, or provider credential objects into snapshots.
5. Keep OAuth credentials in the credential store. Persist them only in encrypted form using the configured Fernet key. Keep encryption keys outside the repository and outside the encrypted credential file.
6. Never use a redacted value as an authentication credential or as an input to an external tool call. Redaction is a persistence and disclosure boundary, not a credential transformation.

## Redaction requirements

The shared policy implementation is `domain.sensitive_data`. Use its structured and text redaction functions at persistence and disclosure boundaries:

- Conversation messages and metadata before repository writes.
- Run snapshots before ContextStorage writes and Run API responses.
- Agent traces, tool arguments, observations, final answers, and audit events before storage.
- Memory candidates and corrections before repository writes and index updates.
- Untrusted context envelopes before they are supplied to downstream model prompts.
- Error messages and externally visible diagnostic payloads before returning or persisting them.

Structured fields must be redacted by normalized key names, including camelCase, snake_case, and header-style names. Text scanning must cover common bearer/basic credentials, provider token formats, JWTs, database URL credentials, private-key blocks, and credential assignments. Persisted text must also remove local absolute paths.

If a new provider or integration introduces a credential format, add its key names and text pattern to the shared policy and add regression tests. Do not add one-off redaction logic to individual routes.

## Transport encryption

- Public and remote API traffic must use HTTPS with TLS 1.2 or newer. Plain HTTP is limited to loopback development endpoints.
- Reverse proxies must redirect or reject public HTTP requests and must not forward client-supplied identity headers without replacing them with authenticated values.
- Remote MongoDB, Redis, PostgreSQL, Elasticsearch, Milvus, and Neo4j connections must use TLS with certificate verification enabled.
- OAuth redirect URIs must use HTTPS outside explicitly configured loopback desktop flows.

## Encryption at rest and key management

- Production database volumes, object storage, and filesystem volumes containing Conversation, Memory, Run, audit, or credential data must use platform/database encryption at rest.
- OAuth credentials persisted by the external-auth credential store must use Fernet encryption. Configure `LLP_AUTH_ENCRYPTION_KEY` from a secret manager; use `LLP_CLIENT_CREDENTIALS_ENCRYPTION_KEY` when client credentials require a separate key.
- Keep encryption keys separate from database backups and credential backups. Restrict key access to the service identity and authorized operators.
- Rotate keys through an explicit decrypt-and-re-encrypt migration. Do not silently fall back to plaintext when a key is missing or invalid.
- Production must keep `LLP_ALLOW_PLAINTEXT_CLIENT_CREDENTIALS=false`. Plaintext credential migration is a temporary, controlled operation only.
- Encrypt backups, restrict restore permissions, audit backup access, and apply the same retention and deletion requirements to backup copies. A deletion request must document the backup expiry boundary.

## Operational controls

- Logs and traces must use Session, Run, and Task identifiers for correlation, not credentials or raw private context.
- Error responses expose stable error codes and safe summaries, not raw provider exceptions, request headers, credentials, or local paths.
- Access to audit records and administrative diagnostics must be separately authorized and audited.
- Redaction failures must fail closed for credential-bearing payloads rather than persisting the original value.
- Security tests must verify both positive preservation of safe data and negative absence of secret values across each persistence and disclosure boundary.

## Implementation references

- `domain/sensitive_data.py`: shared key detection, text scanning, structured redaction, persisted-data redaction, and public-data filtering.
- `infrastructure/external_auth`: encrypted provider credential persistence and redacted authentication audit events.
- `tests/test_sensitive_data.py`
- `tests/test_runtime_snapshot_redaction.py`
- `tests/test_trace_redaction.py`
- `tests/test_conversation_service_redaction.py`
- `tests/test_untrusted_context_redaction.py`
- `tests/test_memory_extraction_redaction.py`
