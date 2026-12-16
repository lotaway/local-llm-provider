import hmac
import json
import os
import secrets
import stat
import logging

from cryptography.fernet import Fernet, InvalidToken
from typing import Any, Dict, List

logger = logging.getLogger(__name__)

ADMIN_TOKEN = None


def _secure_compare(left: str, right: str) -> bool:
    return bool(left and right and hmac.compare_digest(
        str(left).encode("utf-8"), str(right).encode("utf-8")
    ))


def _assert_private_file(path: str) -> None:
    if os.name == "nt":
        return
    mode = stat.S_IMODE(os.stat(path).st_mode)
    if mode & 0o077:
        raise PermissionError(f"Credential file permissions must be 0600 or stricter: {path}")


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
        _assert_private_file(token_file)
        with open(token_file, "r", encoding="utf-8") as f:
            token = f.read().strip()
            if token and token.startswith("sk-") and len(token) >= 32:
                ADMIN_TOKEN = token
                logger.info("Loaded admin token from protected token file")
                return
    token = f"sk-{secrets.token_hex(16)}"
    descriptor = os.open(token_file, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as f:
        f.write(token)
    if os.name != "nt":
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
    _assert_private_file(path)
    with open(path, "r", encoding="utf-8") as f:
        stored = json.load(f)
    if isinstance(stored, dict) and stored.get("format") == "llp-client-credentials":
        key = os.getenv("LLP_CLIENT_CREDENTIALS_ENCRYPTION_KEY", "").strip()
        if not key:
            key = os.getenv("LLP_AUTH_ENCRYPTION_KEY", "").strip()
        if not key:
            raise RuntimeError("Client credentials encryption key is required")
        try:
            data = json.loads(Fernet(key.encode("ascii")).decrypt(
                str(stored.get("ciphertext") or "").encode("ascii")
            ).decode("utf-8"))
        except (InvalidToken, UnicodeEncodeError, ValueError) as error:
            raise RuntimeError("Client credentials file cannot be decrypted") from error
    elif os.getenv("LLP_ALLOW_PLAINTEXT_CLIENT_CREDENTIALS", "").strip().lower() in {"1", "true", "yes"}:
        data = stored
    else:
        raise RuntimeError(
            "Client credentials must use the encrypted format; set LLP_ALLOW_PLAINTEXT_CLIENT_CREDENTIALS=true only for migration"
        )
    if isinstance(data, list):
        return [item for item in data if isinstance(item, dict)]
    raise ValueError("Client credentials payload must be a JSON array")


def _authorized_capabilities(item: Dict[str, Any]) -> List[str]:
    caps = item.get("authorized_capabilities")
    if caps is None:
        caps = item.get("client_capabilities")
    if not isinstance(caps, list):
        return []
    return [str(c) for c in caps]


def resolve_token(token: str):
    if _secure_compare(token, ADMIN_TOKEN):
        return {
            "client_id": "admin",
            "role": "admin",
            "token_id": "admin",
            "authorized_capabilities": ["*"],
        }
    for item in load_client_credentials():
        if item.get("revoked") is True:
            continue
        stored_token = str(item.get("token") or "")
        if _secure_compare(token, stored_token):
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
