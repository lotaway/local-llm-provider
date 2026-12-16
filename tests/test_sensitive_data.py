import json

from domain.sensitive_data import (
    contains_sensitive_data,
    is_sensitive_key,
    redact_persisted_data,
    redact_persisted_text,
    redact_public_data,
    redact_sensitive_data,
    redact_sensitive_text,
)


def test_sensitive_key_detection_handles_camel_case_and_cloud_credentials():
    for key in (
        "accessToken",
        "refreshToken",
        "apiKey",
        "clientSecret",
        "awsAccessKeyId",
        "AWS_SECRET_ACCESS_KEY",
        "x-api-key",
        "mcp_headers",
    ):
        assert is_sensitive_key(key)


def test_sensitive_text_redaction_handles_provider_tokens_and_json_values():
    value = json.dumps({
        "apiKey": "secret-value",
        "accessToken": "access-value",
        "awsAccessKeyId": "AKIA1234567890123456",
    })

    redacted = redact_sensitive_text(value)

    assert "secret-value" not in redacted
    assert "access-value" not in redacted
    assert "AKIA1234567890123456" not in redacted
    assert json.loads(redacted)["apiKey"] == "[REDACTED]"
    for token in (
        "ghp_abcdefghijklmnopqrstuvwxyz123456",
        "xoxb-123456789012345678901234",
        "sk_live_12345678901234567890",
        "ya29.abcdefghijklmnopqrstuvwxyz1234",
        "eyJabcdefghijk.abcdefghijk.abcdefghijk",
    ):
        assert "[REDACTED" in redact_sensitive_text(token)


def test_sensitive_data_redaction_handles_nested_objects_and_untrusted_strings():
    value = {
        "headers": {"Authorization": "Bearer token-value", "X-Internal-Auth": "custom-secret"},
        "mcp": {"clientSecret": "secret-value"},
        "output": "use apiKey=raw-key-value",
    }

    redacted = redact_sensitive_data(value)

    assert redacted["headers"] == "[REDACTED]"
    assert redacted["mcp"]["clientSecret"] == "[REDACTED]"
    assert "raw-key-value" not in redacted["output"]
    assert contains_sensitive_data(value)


def test_persisted_data_redacts_local_home_paths_and_secrets():
    value = {
        "path": r"C:\Users\57669\workspace\project\secret.txt",
        "message": "opened /home/developer/private/config.json with apiKey=secret-value",
    }

    redacted = redact_persisted_data(value)

    assert "[LOCAL_PATH]" in redacted["path"]
    assert "[LOCAL_PATH]" in redacted["message"]
    assert "secret-value" not in redacted["message"]
    assert "57669" not in redacted["path"]
    assert redact_persisted_text("/Users/developer/.ssh/id_rsa") == "[LOCAL_PATH]"


def test_database_connection_credentials_are_redacted_from_persisted_text():
    for value in (
        "mongodb+srv://app-user:db-password@cluster.example.net/app",
        "postgresql://app-user:db-password@db.example.net:5432/app",
        "redis://default:redis-password@cache.example.net:6379/0",
    ):
        redacted = redact_persisted_text(value)
        assert "db-password" not in redacted
        assert "redis-password" not in redacted
        assert "[REDACTED]@" in redacted


def test_database_connection_string_fields_are_sensitive():
    for key in (
        "connectionString",
        "database_url",
        "MONGODB_URI",
        "postgres_url",
        "redis_url",
        "dsn",
    ):
        assert is_sensitive_key(key)

    redacted = redact_persisted_data({
        "connectionString": "postgresql://app:secret@db.example.net/app",
        "safe": "retained",
    })

    assert redacted["connectionString"] == "[REDACTED]"
    assert redacted["safe"] == "retained"


def test_auth_audit_events_redact_credentials_and_local_paths(tmp_path, monkeypatch):
    from infrastructure.external_auth import audit

    audit_file = tmp_path / "audit.jsonl"
    monkeypatch.setenv("LLP_AUTH_AUDIT_FILE", str(audit_file))

    audit.emit(
        "provider.authorized",
        accessToken="access-secret",
        details="connected to mongodb+srv://app:db-secret@cluster.example.net/app",
        config_path="/Users/developer/.config/provider.json",
    )

    records = audit.tail()

    assert len(records) == 1
    assert records[0]["accessToken"] == "[REDACTED]"
    assert "access-secret" not in str(records)
    assert "db-secret" not in str(records)
    assert "[LOCAL_PATH]" in records[0]["config_path"]


def test_public_data_redaction_omits_sensitive_field_names():
    result = redact_public_data({
        "apiKey": "secret-value",
        "nested": {"refreshToken": "refresh-value", "safe": "kept"},
    })

    assert "apiKey" not in result
    assert "refreshToken" not in result["nested"]
    assert result["nested"]["safe"] == "kept"


def test_persisted_text_redacts_common_system_and_temporary_paths():
    for value in (
        "/tmp/private/provider-config.json",
        "/root/.ssh/id_rsa",
        "/workspace/project/.env",
        "/mnt/data/private/input.json",
    ):
        redacted = redact_persisted_text(value)
        assert redacted == "[LOCAL_PATH]"


def test_signing_encryption_and_encrypted_pem_secrets_are_redacted():
    for key in (
        "privateKeyPem",
        "sshKey",
        "signingKey",
        "encryptionKey",
        "fernetKey",
        "jwtSecret",
        "webhookSecret",
    ):
        assert is_sensitive_key(key)

    private_key = (
        "-----BEGIN ENCRYPTED PRIVATE KEY-----\\n"
        "MIIEvQIBADANBgkqhkiG9w0BAQEFAASC\\n"
        "-----END ENCRYPTED PRIVATE KEY-----"
    )
    redacted = redact_persisted_text(private_key)

    assert "MIIEvQIB" not in redacted
    assert redacted == "[REDACTED PRIVATE KEY]"


def test_sensitive_text_redacts_authorization_query_and_environment_secrets():
    value = (
        "Authorization: Bearer ghp_abcdefghijklmnopqrstuvwxyz123456 "
        "https://example.test/callback?api_key=query-secret-value "
        "MCP_CLIENT_SECRET=environment-secret-value"
    )

    redacted = redact_persisted_text(value)

    assert "ghp_abcdefghijklmnopqrstuvwxyz123456" not in redacted
    assert "query-secret-value" not in redacted
    assert "environment-secret-value" not in redacted


def test_application_log_filter_redacts_formatted_messages_exceptions_and_extra_fields():
    import logging

    from infrastructure.logging.sensitive_data_filter import SensitiveDataLogFilter

    record = logging.LogRecord(
        "agent.test",
        logging.ERROR,
        "/Users/developer/project/main.py",
        10,
        "request failed with token=%s at /Users/developer/private/config.json",
        ("log-secret-value",),
        None,
    )
    record.apiKey = "extra-secret-value"

    assert SensitiveDataLogFilter().filter(record) is True

    rendered = record.getMessage()
    assert "log-secret-value" not in rendered
    assert "/Users/developer" not in rendered
    assert record.apiKey == "[REDACTED]"
