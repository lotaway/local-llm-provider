import json
import os
import secrets
import logging
from typing import Any, Dict, List

logger = logging.getLogger(__name__)

ADMIN_TOKEN = None


def ensure_admin_token():
    global ADMIN_TOKEN
    env_token = os.getenv("ADMIN_TOKEN", "").strip()
    if env_token:
        if len(env_token) < 16:
            raise ValueError("ADMIN_TOKEN is too short (min 16 chars)")
        ADMIN_TOKEN = env_token
        logger.info("Loaded admin token from ADMIN_TOKEN environment variable")
        return
    token_file = ".admin"
    if os.path.exists(token_file):
        with open(token_file, "r") as f:
            token = f.read().strip()
            if token and token.startswith("sk-") and len(token) >= 32:
                ADMIN_TOKEN = token
                logger.info(f"Loaded admin token from {token_file}")
                return
    token = f"sk-{secrets.token_hex(16)}"
    with open(token_file, "w") as f:
        f.write(token)
    os.chmod(token_file, 0o600)
    ADMIN_TOKEN = token
    logger.info(f"Generated new admin token and saved to {token_file}")


def get_multimodal_headers():
    global ADMIN_TOKEN
    headers = {"Content-Type": "application/json"}
    MULTIMODAL_ADMIN_TOKEN = os.getenv("MULTIMODAL_ADMIN_TOKEN", ADMIN_TOKEN)
    if MULTIMODAL_ADMIN_TOKEN is None:
        raise ValueError("MULTIMODAL_ADMIN_TOKEN is not set")
    headers["Authorization"] = f"Bearer {MULTIMODAL_ADMIN_TOKEN}"
    return headers


def load_client_credentials() -> List[Dict[str, Any]]:
    path = os.getenv("LLP_CLIENT_CREDENTIALS_FILE", "").strip()
    if not path or not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        return [item for item in data if isinstance(item, dict)]
    return []


def _authorized_capabilities(item: Dict[str, Any]) -> List[str]:
    caps = item.get("authorized_capabilities")
    if caps is None:
        caps = item.get("client_capabilities")
    if not isinstance(caps, list):
        return []
    return [str(c) for c in caps]


def resolve_token(token: str):
    if token and token == ADMIN_TOKEN:
        return {
            "client_id": "admin",
            "role": "admin",
            "token_id": "admin",
            "authorized_capabilities": ["*"],
        }
    for item in load_client_credentials():
        if item.get("revoked") is True:
            continue
        if token and token == str(item.get("token") or ""):
            return {
                "client_id": str(item.get("id") or item.get("client_id") or "client"),
                "role": str(item.get("role") or "client"),
                "token_id": str(item.get("id") or item.get("token_id") or ""),
                "authorized_capabilities": _authorized_capabilities(item),
            }
    return None


def is_authorized_token(token: str) -> bool:
    return resolve_token(token) is not None


ensure_admin_token()
