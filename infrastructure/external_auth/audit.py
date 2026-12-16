import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from domain.sensitive_data import redact_persisted_data


AUDIT_SENSITIVE_KEYS = {"state", "code", "authorization_code", "device_code", "user_code", "oauth_state"}


def emit(event: str, **fields: Any) -> None:
    path = Path(os.getenv("LLP_AUTH_AUDIT_FILE", ".auth/audit.jsonl"))
    path.parent.mkdir(parents=True, exist_ok=True)
    record = redact_sensitive_data(
        {
            "at": datetime.now(timezone.utc).isoformat(),
            "event": event,
            **fields,
        },
        AUDIT_SENSITIVE_KEYS,
    )
    descriptor = os.open(path, os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o600)
    try:
        if hasattr(os, "fchmod"):
            os.fchmod(descriptor, 0o600)
        handle = os.fdopen(descriptor, "a", encoding="utf-8")
        descriptor = -1
        with handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
    finally:
        if descriptor >= 0:
            os.close(descriptor)


def tail(limit: int = 100) -> list:
    path = Path(os.getenv("LLP_AUTH_AUDIT_FILE", ".auth/audit.jsonl"))
    if not path.is_file():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    return [
        redact_sensitive_data(json.loads(line), AUDIT_SENSITIVE_KEYS)
        for line in lines[-limit:]
        if line.strip()
    ]
