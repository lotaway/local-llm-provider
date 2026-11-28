import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def emit(event: str, **fields: Any) -> None:
    path = Path(os.getenv("LLP_AUTH_AUDIT_FILE", ".auth/audit.jsonl"))
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "at": datetime.now(timezone.utc).isoformat(),
        "event": event,
        **fields,
    }
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")


def tail(limit: int = 100) -> list:
    path = Path(os.getenv("LLP_AUTH_AUDIT_FILE", ".auth/audit.jsonl"))
    if not path.is_file():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines[-limit:] if line.strip()]
