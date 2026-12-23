from __future__ import annotations

import hashlib
import time
import uuid
from dataclasses import dataclass
from typing import Any, Literal


@dataclass(frozen=True)
class IdempotencyReservation:
    owner_id: str
    session_id: str
    idempotency_key: str
    fingerprint: str
    token: str
    expires_at: float


@dataclass(frozen=True)
class IdempotencyReservationResult:
    status: Literal["acquired", "in_progress", "existing", "conflict", "missing"]
    reservation: IdempotencyReservation | None = None
    run_id: str | None = None


_RESERVE_SCRIPT = """
local current = redis.call("GET", KEYS[1])
local fingerprint = ARGV[1]
local token = ARGV[2]
local ttl = tonumber(ARGV[3])
if current then
    local existing = cjson.decode(current)
    if existing.fingerprint ~= fingerprint then
        return {-1, existing.run_id or ""}
    end
    if existing.run_id and existing.run_id ~= "" then
        return {0, existing.run_id}
    end
    return {1, ""}
end
redis.call("SET", KEYS[1], cjson.encode({
    fingerprint = fingerprint,
    token = token,
    run_id = ""
}), "PX", ttl)
return {2, ""}
"""

_COMMIT_SCRIPT = """
local current = redis.call("GET", KEYS[1])
if not current then
    return 0
end
local existing = cjson.decode(current)
if existing.token ~= ARGV[1] or existing.fingerprint ~= ARGV[2] then
    return 0
end
existing.run_id = ARGV[3]
redis.call("SET", KEYS[1], cjson.encode(existing))
return 1
"""

_RELEASE_SCRIPT = """
local current = redis.call("GET", KEYS[1])
if not current then
    return 0
end
local existing = cjson.decode(current)
if existing.token ~= ARGV[1] or (existing.run_id and existing.run_id ~= "") then
    return 0
end
redis.call("DEL", KEYS[1])
return 1
"""

_LOOKUP_SCRIPT = """
local current = redis.call("GET", KEYS[1])
if not current then
    return {0, "", ""}
end
local existing = cjson.decode(current)
if existing.fingerprint ~= ARGV[1] then
    return {-1, existing.run_id or "", ""}
end
if existing.run_id and existing.run_id ~= "" then
    return {1, existing.run_id, ""}
end
return {2, "", ""}
"""


class RedisIdempotencyReservations:
    def __init__(self, client: Any, key_prefix: str = "agent_idempotency:", lease_seconds: int = 900):
        if lease_seconds < 30:
            raise ValueError("idempotency reservation lease must be at least 30 seconds")
        self.client = client
        self.key_prefix = key_prefix.rstrip(":") or "agent_idempotency"
        self.lease_seconds = lease_seconds

    def reserve(
        self,
        owner_id: str,
        session_id: str,
        idempotency_key: str,
        fingerprint: str,
    ) -> IdempotencyReservationResult:
        if not all(isinstance(value, str) and value for value in (owner_id, session_id, idempotency_key, fingerprint)):
            raise ValueError("idempotency reservation identity is incomplete")
        token = uuid.uuid4().hex
        result = self.client.eval(
            _RESERVE_SCRIPT,
            1,
            self._key(owner_id, session_id, idempotency_key),
            fingerprint,
            token,
            self.lease_seconds * 1000,
        )
        status = int(result[0])
        run_id = str(result[1] or "")
        if status == -1:
            return IdempotencyReservationResult("conflict", run_id=run_id or None)
        if status == 0:
            return IdempotencyReservationResult("existing", run_id=run_id)
        if status == 1:
            return IdempotencyReservationResult("in_progress")
        if status != 2:
            raise RuntimeError("idempotency reservation returned an invalid status")
        return IdempotencyReservationResult(
            "acquired",
            IdempotencyReservation(
                owner_id,
                session_id,
                idempotency_key,
                fingerprint,
                token,
                time.time() + self.lease_seconds,
            ),
        )

    def commit(self, reservation: IdempotencyReservation, run_id: str) -> bool:
        if not run_id:
            raise ValueError("accepted Run ID is required")
        return bool(self.client.eval(
            _COMMIT_SCRIPT,
            1,
            self._key(reservation.owner_id, reservation.session_id, reservation.idempotency_key),
            reservation.token,
            reservation.fingerprint,
            run_id,
        ))

    def release(self, reservation: IdempotencyReservation) -> bool:
        return bool(self.client.eval(
            _RELEASE_SCRIPT,
            1,
            self._key(reservation.owner_id, reservation.session_id, reservation.idempotency_key),
            reservation.token,
        ))

    def lookup(
        self,
        owner_id: str,
        session_id: str,
        idempotency_key: str,
        fingerprint: str,
    ) -> IdempotencyReservationResult:
        result = self.client.eval(
            _LOOKUP_SCRIPT,
            1,
            self._key(owner_id, session_id, idempotency_key),
            fingerprint,
        )
        status = int(result[0])
        run_id = str(result[1] or "")
        if status == -1:
            return IdempotencyReservationResult("conflict", run_id=run_id or None)
        if status == 0:
            return IdempotencyReservationResult("missing")
        if status == 1:
            return IdempotencyReservationResult("existing", run_id=run_id)
        if status == 2:
            return IdempotencyReservationResult("in_progress")
        raise RuntimeError("idempotency lookup returned an invalid status")

    def _key(self, owner_id: str, session_id: str, idempotency_key: str) -> str:
        identity = "\0".join((owner_id, session_id, idempotency_key))
        digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()
        return f"{self.key_prefix}:reservation:{digest}"
