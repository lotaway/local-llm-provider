import re
from collections.abc import Mapping


SENSITIVE_KEYS = {
    "access_token",
    "refresh_token",
    "id_token",
    "token",
    "api_key",
    "api_token",
    "authorization",
    "proxy_authorization",
    "password",
    "passwd",
    "secret",
    "secret_key",
    "credentials",
    "credential",
    "private_key",
    "cookie",
    "set_cookie",
}
SENSITIVE_SUFFIXES = (
    "_token",
    "_client_secret",
    "_api_key",
    "_password",
    "_secret",
    "_secret_key",
    "_private_key",
    "_credential",
    "_cookie",
    "_authorization",
)
SENSITIVE_TEXT_PATTERNS = (
    (re.compile(r"(?i)\b(?:Bearer|Basic)\s+[A-Za-z0-9._~+/-]+=*"), "[REDACTED]"),
    (
        re.compile(
            r"""(?i)\b(access[_-]?token|refresh[_-]?token|api[_-]?key|api[_-]?token|client[_-]?secret|password|token|secret|credential)\b(\s*[:=]\s*)['"]?([^\s,'";]+)"""
        ),
        r"\1\2[REDACTED]",
    ),
    (
        re.compile(
            r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----.*?-----END (?:RSA |EC |OPENSSH )?PRIVATE KEY-----",
            re.DOTALL,
        ),
        "[REDACTED PRIVATE KEY]",
    ),
)


def is_sensitive_key(key) -> bool:
    normalized = str(key).strip().lower().replace("-", "_")
    return normalized in SENSITIVE_KEYS or normalized.endswith(SENSITIVE_SUFFIXES)


def redact_sensitive_text(value: str) -> str:
    result = value
    for pattern, replacement in SENSITIVE_TEXT_PATTERNS:
        result = pattern.sub(replacement, result)
    return result


def redact_sensitive_data(value, additional_sensitive_keys=()):
    additional = {
        str(key).strip().lower().replace("-", "_")
        for key in additional_sensitive_keys
    }
    if isinstance(value, Mapping):
        return {
            str(key): "[REDACTED]"
            if is_sensitive_key(key) or str(key).strip().lower().replace("-", "_") in additional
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
