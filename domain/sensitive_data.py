import re
from collections.abc import Mapping


SENSITIVE_KEYS = {
    "access_token",
    "refresh_token",
    "id_token",
    "token",
    "api_key",
    "api_token",
    "apikey",
    "accesstoken",
    "refreshtoken",
    "authorization",
    "headers",
    "proxy_authorization",
    "authorization_header",
    "password",
    "passwd",
    "secret",
    "secret_key",
    "client_secret",
    "clientsecret",
    "aws_access_key_id",
    "aws_secret_access_key",
    "aws_session_token",
    "credentials",
    "credential",
    "private_key",
    "privatekey",
    "private_key_pem",
    "ssh_key",
    "signing_key",
    "encryption_key",
    "fernet_key",
    "jwt_secret",
    "webhook_secret",
    "cookie",
    "set_cookie",
    "mcp_headers",
    "mcp_env",
    "mcp_credentials",
    "authorization_code",
    "oauth_state",
    "code_verifier",
    "device_code",
    "user_code",
    "verifier",
    "client_assertion",
    "connection_string",
    "database_url",
    "db_url",
    "dsn",
    "mongo_uri",
    "mongodb_uri",
    "postgres_url",
    "redis_url",
}
SENSITIVE_SUFFIXES = (
    "_token",
    "_client_secret",
    "_api_key",
    "_password",
    "_secret",
    "_secret_key",
    "_secret_access_key",
    "_access_key",
    "_access_key_id",
    "_session_token",
    "_private_key",
    "_private_key_pem",
    "_signing_key",
    "_encryption_key",
    "_fernet_key",
    "_jwt_secret",
    "_webhook_secret",
    "_credential",
    "_cookie",
    "_authorization",
    "_headers",
    "_connection_string",
    "_database_url",
    "_db_url",
    "_dsn",
    "_mongo_uri",
    "_mongodb_uri",
    "_postgres_url",
    "_redis_url",
)
SENSITIVE_TEXT_PATTERNS = (
    (re.compile(r"(?i)\b(?:Bearer|Basic)\s+[A-Za-z0-9._~+/-]+=*"), "[REDACTED]"),
    (
        re.compile(
            r"""(?i)(["']?)(access[_-]?token|refresh[_-]?token|api[_-]?key|api[_-]?token|client[_-]?secret|aws[_-]?access[_-]?key[_-]?id|aws[_-]?secret[_-]?access[_-]?key|aws[_-]?session[_-]?token|password|passwd|token|secret|credential)(["']?)(\s*[:=]\s*)(["']?)([^"'\s,;]+)(["']?)"""
        ),
        r"\1\2\3\4\5[REDACTED]\7",
    ),
    (
        re.compile(r"(?i)\b(?:gh[pousr]_[A-Za-z0-9_]{20,}|github_pat_[A-Za-z0-9_]{20,}|xox[baprs]-[A-Za-z0-9-]{20,})\b"),
        "[REDACTED TOKEN]",
    ),
    (
        re.compile(
            r"(?i)\b(?:sk-(?:proj-|ant-)?[A-Za-z0-9_-]{20,}|sk_(?:live|test)_[A-Za-z0-9]{16,}|"
            r"AIza[0-9A-Za-z_-]{30,}|AKIA[0-9A-Z]{16}|ya29\.[0-9A-Za-z_-]{20,})\b"
        ),
        "[REDACTED TOKEN]",
    ),
    (
        re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"),
        "[REDACTED JWT]",
    ),
    (
        re.compile(r"(?i)([a-z][a-z0-9+.-]*://)[^:/\s]+:[^@/\s]+@"),
        r"\1[REDACTED]@",
    ),
    (
        re.compile(
            r"-----BEGIN (?:RSA |EC |OPENSSH |DSA |ENCRYPTED )?PRIVATE KEY-----.*?-----END (?:RSA |EC |OPENSSH |DSA |ENCRYPTED )?PRIVATE KEY-----",
            re.DOTALL,
        ),
        "[REDACTED PRIVATE KEY]",
    ),
)
LOCAL_PATH_PATTERNS = (
    re.compile(r"(?i)\b[A-Z]:\\[^\s,;:'\"<>|?*]+"),
    re.compile(r"(?<![A-Za-z0-9])/(?:Users|home|Volumes|private/var|var/folders)/[^/\s]+(?:/[^\s,;:'\"<>]+)*"),
    re.compile(r"(?<![A-Za-z0-9])/(?:root|tmp|workspace|app|srv|opt|etc|run/user|mnt|proc|sys)/[^/\s]+(?:/[^\s,;:'\"<>]+)*"),
    re.compile(r"(?<![A-Za-z0-9])~/[^\s,;:'\"<>]+"),
    re.compile(r"(?<![A-Za-z0-9])/mnt/[a-z]/Users/[^/\s]+(?:/[^\s,;:'\"<>]+)*", re.IGNORECASE),
)


def normalize_sensitive_key(key) -> str:
    value = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", str(key).strip())
    value = re.sub(r"[^A-Za-z0-9]+", "_", value).strip("_").lower()
    return value


def is_sensitive_key(key) -> bool:
    normalized = normalize_sensitive_key(key)
    compact = normalized.replace("_", "")
    return (
        normalized in SENSITIVE_KEYS
        or compact in SENSITIVE_KEYS
        or normalized.endswith(SENSITIVE_SUFFIXES)
    )


def redact_sensitive_text(value: str) -> str:
    result = value
    for pattern, replacement in SENSITIVE_TEXT_PATTERNS:
        result = pattern.sub(replacement, result)
    return result


def redact_persisted_text(value: str) -> str:
    result = redact_sensitive_text(value)
    for pattern in LOCAL_PATH_PATTERNS:
        result = pattern.sub("[LOCAL_PATH]", result)
    return result


def contains_sensitive_data(value) -> bool:
    if isinstance(value, Mapping):
        return any(
            is_sensitive_key(key) or contains_sensitive_data(item)
            for key, item in value.items()
        )
    if isinstance(value, (list, tuple)):
        return any(contains_sensitive_data(item) for item in value)
    if isinstance(value, str):
        return redact_sensitive_text(value) != value
    if hasattr(value, "model_dump"):
        return contains_sensitive_data(value.model_dump())
    return False


def redact_sensitive_data(value, additional_sensitive_keys=()):
    additional = {
        normalize_sensitive_key(key)
        for key in additional_sensitive_keys
    }
    if isinstance(value, Mapping):
        return {
            str(key): "[REDACTED]"
            if is_sensitive_key(key) or normalize_sensitive_key(key) in additional
            else redact_sensitive_data(item, additional)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [redact_sensitive_data(item, additional) for item in value]
    if isinstance(value, str):
        return redact_sensitive_text(value)
    if hasattr(value, "model_dump"):
        return redact_sensitive_data(value.model_dump(), additional)
    return value


def redact_persisted_data(value, additional_sensitive_keys=()):
    additional = {
        normalize_sensitive_key(key)
        for key in additional_sensitive_keys
    }
    if isinstance(value, Mapping):
        return {
            str(key): "[REDACTED]"
            if is_sensitive_key(key) or normalize_sensitive_key(key) in additional
            else redact_persisted_data(item, additional)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [redact_persisted_data(item, additional) for item in value]
    if isinstance(value, str):
        return redact_persisted_text(value)
    if hasattr(value, "model_dump"):
        return redact_persisted_data(value.model_dump(), additional)
    return value


def redact_public_data(value, additional_sensitive_keys=()):
    additional = {
        normalize_sensitive_key(key)
        for key in additional_sensitive_keys
    }
    if isinstance(value, Mapping):
        return {
            str(key): redact_public_data(item, additional)
            for key, item in value.items()
            if not is_sensitive_key(key) and normalize_sensitive_key(key) not in additional
        }
    if isinstance(value, (list, tuple)):
        return [redact_public_data(item, additional) for item in value]
    if isinstance(value, str):
        return redact_persisted_text(value)
    if hasattr(value, "model_dump"):
        return redact_public_data(value.model_dump(), additional)
    return value
