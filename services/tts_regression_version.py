import hashlib
import json
import os
import subprocess
from typing import Any, Dict, Optional

from constants import TTS_AUDIO_SAMPLE_RATE

GIT_SHA_ENV = "TTS_REGRESSION_GIT_SHA"
UNKNOWN_SHA = "unknown"


def git_sha() -> str:
    configured = os.getenv(GIT_SHA_ENV, "").strip()
    if configured:
        return configured[:12]
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short=12", "HEAD"],
            capture_output=True, text=True, timeout=2, check=True,
        )
        return result.stdout.strip() or UNKNOWN_SHA
    except (OSError, subprocess.SubprocessError):
        return UNKNOWN_SHA


def default_snapshot() -> Dict[str, Any]:
    return {
        "sample_rate": TTS_AUDIO_SAMPLE_RATE,
        "checkpoint": os.getenv("TTS_MODEL_CHECKPOINT", ""),
    }


def build_version(snapshot: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    config = default_snapshot()
    config.update(snapshot or {})
    sha = git_sha()
    digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode("utf-8")).hexdigest()[:10]
    return {"version": f"{sha}-{digest}", "git_sha": sha, "config": config}
