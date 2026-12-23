import json
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from application.runtime.idempotency_reservation import (
    IdempotencyReservation,
    RedisIdempotencyReservations,
)
from interfaces.http.routes.agent_run_acceptance import AgentRunAcceptanceMixin


class FakeRedis:
    def __init__(self):
        self.values = {}

    def eval(self, script, numkeys, key, *args):
        current = self.values.get(key)
        existing = json.loads(current) if current is not None else None
        if "existing.fingerprint ~= fingerprint" in script:
            fingerprint, token, ttl = args
            if existing:
                if existing["fingerprint"] != fingerprint:
                    return [-1, existing.get("run_id", "")]
                if existing.get("run_id"):
                    return [0, existing["run_id"]]
                return [1, ""]
            self.values[key] = json.dumps({
                "fingerprint": fingerprint,
                "token": token,
                "run_id": "",
            })
            return [2, ""]
        if "existing.run_id = ARGV[3]" in script:
            token, fingerprint, run_id = args
            if not existing or existing["token"] != token or existing["fingerprint"] != fingerprint:
                return 0
            existing["run_id"] = run_id
            self.values[key] = json.dumps(existing)
            return 1
        if "existing.token ~= ARGV[1]" in script:
            token = args[0]
            if not existing or existing["token"] != token or existing.get("run_id"):
                return 0
            self.values.pop(key)
            return 1
        fingerprint = args[0]
        if not existing:
            return [0, "", ""]
        if existing["fingerprint"] != fingerprint:
            return [-1, existing.get("run_id", ""), ""]
        if existing.get("run_id"):
            return [1, existing["run_id"], ""]
        return [2, "", ""]


def test_reservation_is_acquired_and_committed_to_run_id():
    manager = RedisIdempotencyReservations(FakeRedis())

    result = manager.reserve("owner-1", "session-1", "request-1", "fingerprint-1")

    assert result.status == "acquired"
    assert result.reservation is not None
    assert manager.commit(result.reservation, "run-1")
    assert manager.lookup("owner-1", "session-1", "request-1", "fingerprint-1").run_id == "run-1"


def test_same_idempotency_key_with_different_fingerprint_conflicts():
    manager = RedisIdempotencyReservations(FakeRedis())
    reservation = manager.reserve("owner-1", "session-1", "request-1", "fingerprint-1").reservation

    result = manager.reserve("owner-1", "session-1", "request-1", "fingerprint-2")

    assert reservation is not None
    assert result.status == "conflict"


def test_duplicate_pending_reservation_does_not_create_second_owner():
    manager = RedisIdempotencyReservations(FakeRedis())
    first = manager.reserve("owner-1", "session-1", "request-1", "fingerprint-1")
    second = manager.reserve("owner-1", "session-1", "request-1", "fingerprint-1")

    assert first.status == "acquired"
    assert second.status == "in_progress"
    assert second.reservation is None


def test_release_only_removes_uncommitted_reservation_owned_by_token():
    manager = RedisIdempotencyReservations(FakeRedis())
    first = manager.reserve("owner-1", "session-1", "request-1", "fingerprint-1")
    assert first.reservation is not None

    assert manager.release(first.reservation)
    assert manager.reserve("owner-1", "session-1", "request-1", "fingerprint-1").status == "acquired"


def test_committed_reservation_cannot_be_released():
    manager = RedisIdempotencyReservations(FakeRedis())
    result = manager.reserve("owner-1", "session-1", "request-1", "fingerprint-1")
    assert result.reservation is not None
    assert manager.commit(result.reservation, "run-1")

    assert not manager.release(result.reservation)
    assert manager.reserve("owner-1", "session-1", "request-1", "fingerprint-1").run_id == "run-1"


def test_lookup_distinguishes_missing_reservation_from_in_progress():
    manager = RedisIdempotencyReservations(FakeRedis())

    result = manager.lookup("owner-1", "session-1", "request-1", "fingerprint-1")

    assert result.status == "missing"


class ReservationHarness(AgentRunAcceptanceMixin):
    def __init__(self, result):
        self.idempotency_reservations = ReservationManager(result)
        self.committed = []
        self.released = []
        self.prepared = False

    def _resolve_session_id(self, session_id, client_id):
        return session_id or "session-1"

    async def _reserve_run_slot(self, owner_id):
        return "slot"

    async def _release_run_slot(self, reservation):
        self.released.append(reservation)

    @asynccontextmanager
    async def _session_start_lock_for(self, session_id):
        yield

    def _prepare_run_locked(self, req, client_id, client_identity, session_id, before_start, active_run_reservation=None):
        self.prepared = True
        return {"run_id": "run-accepted"}, "query", {}

    def _start_background(self, record, query, start_agent, context):
        return {"run_id": record["run_id"]}


class ReservationManager:
    def __init__(self, result):
        self.result = result
        self.committed = []

    def reserve(self, owner_id, session_id, key, fingerprint):
        return self.result

    def commit(self, reservation, run_id):
        self.committed.append((reservation, run_id))
        return True

    def release(self, reservation):
        return True


@pytest.mark.asyncio
async def test_run_acceptance_commits_idempotency_reservation_after_run_creation():
    reservation = IdempotencyReservation("owner-1", "session-1", "request-1", "fingerprint-1", "token-1", 0)
    harness = ReservationHarness(SimpleNamespace(status="acquired", reservation=reservation))

    request = SimpleNamespace(
        session_id="session-1",
        idempotency_key="request-1",
        _idempotency_fingerprint="fingerprint-1",
        background=True,
        start_agent="qa",
    )

    result = await harness.start_run(request, client_id="owner-1")

    assert result["run_id"] == "run-accepted"
    assert harness.prepared
    assert harness.idempotency_reservations.committed == [(reservation, "run-accepted")]


@pytest.mark.asyncio
async def test_run_acceptance_rejects_duplicate_in_progress_reservation():
    harness = ReservationHarness(SimpleNamespace(status="in_progress", reservation=None))
    harness.get_run_by_idempotency_key = lambda *args: None
    request = SimpleNamespace(
        session_id="session-1",
        idempotency_key="request-1",
        _idempotency_fingerprint="fingerprint-1",
        background=True,
        start_agent="qa",
    )

    with pytest.raises(HTTPException) as error:
        await harness.start_run(request, client_id="owner-1")

    assert getattr(error.value, "status_code", None) == 409
    assert not harness.prepared


def test_idempotency_reservations_are_shared_across_manager_instances():
    client = FakeRedis()
    first = RedisIdempotencyReservations(client)
    second = RedisIdempotencyReservations(client)

    acquired = first.reserve("owner-1", "session-1", "request-1", "fingerprint-1")
    duplicate = second.reserve("owner-1", "session-1", "request-1", "fingerprint-1")

    assert acquired.status == "acquired"
    assert duplicate.status == "in_progress"
    assert acquired.reservation is not None
    assert first.commit(acquired.reservation, "run-1")
    resolved = second.reserve("owner-1", "session-1", "request-1", "fingerprint-1")

    assert resolved.status == "existing"
    assert resolved.run_id == "run-1"
