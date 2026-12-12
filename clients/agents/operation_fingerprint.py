import hashlib
import json
import math
from typing import Any


def normalize_json_value(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("non-finite numbers are not valid operation arguments")
        return int(value) if value.is_integer() else value
    if isinstance(value, list):
        return [normalize_json_value(item) for item in value]
    if isinstance(value, dict):
        if any(not isinstance(key, str) for key in value):
            raise TypeError("operation argument object keys must be strings")
        return {key: normalize_json_value(value[key]) for key in sorted(value)}
    raise TypeError(f"unsupported operation argument type: {type(value).__name__}")


def arguments_fingerprint(value: Any) -> str:
    normalized = normalize_json_value(value)
    payload = json.dumps(normalized, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
