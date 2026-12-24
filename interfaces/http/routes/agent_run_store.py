import asyncio
import json
from fastapi import HTTPException
import logging
import math
import os
import tempfile
import time
from typing import Any, Dict, Optional

from clients.agents.agent_runtime import RUNTIME_ENVIRONMENT_CONTEXT_KEYS
from domain.sensitive_data import (
    is_sensitive_key,
    redact_persisted_data,
    redact_persisted_text,
    redact_public_data,
)


logger = logging.getLogger(__name__)
AGENT_RUN_STORE_SCHEMA_VERSION = 2
AGENT_RUN_STORE_SERIALIZATION_VERSION = 1
AGENT_RUNTIME_STATE_SCHEMA_VERSION = 1
SHARED_RUN_STORE_METADATA_ID = "__agent_run_store_metadata__"


class AgentRunStoreMixin:
    def _store_file(self) -> str:
        if self.store_path:
            return self.store_path
        return os.path.join(os.getenv("DATA_PATH", "."), "agent_runs.json")

    def _save_owned_run_checkpoint(self, run_id: str) -> bool:
        if not self.store_enabled or getattr(self, "run_store_backend", "file") != "redis":
            return False
        try:
            with self._store_lock:
                record = self.runs.get(run_id)
                if not isinstance(record, dict):
                    return False
                snapshot = self._snapshot_record(record)
                if snapshot is None:
                    return False
                version = self._store_versions.get(run_id, 0)
                self._store_versions[run_id] = self.shared_run_store.save(
                    run_id,
                    snapshot,
                    version,
                )
            return True
        except Exception as error:
            logger.error("Failed to persist owned Run checkpoint", extra={"error_type": type(error).__name__})
            return False

    def _save_store(self) -> bool:
        if not self.store_enabled:
            return False
        try:
            with self._store_lock:
                payload = self._build_store_payload()
                if getattr(self, "run_store_backend", "file") == "redis":
                    self._save_redis_store_payload(payload)
                else:
                    self._write_store_payload(payload)
            return True
        except Exception as error:
            logger.error("Failed to persist agent runs", extra={"error_type": type(error).__name__})
            return False

    def _save_redis_store_payload(self, payload: Dict[str, Any]) -> None:
        store = self.shared_run_store
        versions = self._store_versions
        active_ids = set()
        for snapshot in payload["runs"]:
            run_id = str(snapshot["run_id"])
            active_ids.add(run_id)
            version = store.save(run_id, snapshot, versions.get(run_id, 0))
            versions[run_id] = version
        for run_id in set(versions) - active_ids - {SHARED_RUN_STORE_METADATA_ID}:
            store.delete(run_id, versions[run_id])
            versions.pop(run_id, None)
        metadata_version = store.save(
            SHARED_RUN_STORE_METADATA_ID,
            {
                "schema_version": payload["schema_version"],
                "serialization_version": payload["serialization_version"],
                "session_latest": payload["session_latest"],
            },
            versions.get(SHARED_RUN_STORE_METADATA_ID, 0),
        )
        versions[SHARED_RUN_STORE_METADATA_ID] = metadata_version

    def _build_store_payload(self) -> Dict[str, Any]:
        payload = {
            "schema_version": AGENT_RUN_STORE_SCHEMA_VERSION,
            "serialization_version": AGENT_RUN_STORE_SERIALIZATION_VERSION,
            "session_latest": self.session_latest,
            "runs": [],
        }
        for record in self.runs.values():
            snapshot = self._snapshot_record(record)
            if snapshot is None and self._has_runtime_state(record):
                raise RuntimeError("Run snapshot could not be serialized")
            if snapshot is not None:
                payload["runs"].append(snapshot)
        return payload

    @staticmethod
    def _has_runtime_state(record: Dict[str, Any]) -> bool:
        return record.get("runtime") is not None or isinstance(record.get("runtime_state"), dict)

    def _write_store_payload(self, payload: Dict[str, Any]) -> None:
        path = self._store_file()
        directory = os.path.dirname(path) or "."
        os.makedirs(directory, exist_ok=True)
        descriptor, temporary_path = tempfile.mkstemp(
            prefix=f".{os.path.basename(path)}.",
            suffix=".tmp",
            dir=directory,
        )
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
                json.dump(payload, stream, ensure_ascii=False)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary_path, path)
            if os.name != "nt":
                directory_fd = os.open(directory, os.O_RDONLY)
                try:
                    os.fsync(directory_fd)
                finally:
                    os.close(directory_fd)
        finally:
            if os.path.exists(temporary_path):
                os.unlink(temporary_path)

    def _json_safe(self, value: Any, depth: int = 0) -> Any:
        if depth > 32:
            return redact_persisted_text(str(value))
        if isinstance(value, str):
            return redact_persisted_text(value)
        if value is None or isinstance(value, (int, float, bool)):
            return value
        if isinstance(value, dict):
            return self._json_safe_mapping(value, depth)
        if isinstance(value, (list, tuple, set)):
            return [self._json_safe(item, depth + 1) for item in list(value)[:200]]
        return self._json_safe_object(value)

    def _json_safe_mapping(self, value: Dict[Any, Any], depth: int) -> Dict[str, Any]:
        result = {}
        for key, item in value.items():
            if is_sensitive_key(key) or str(key) in {
                "authorization_context",
                "client_identity",
                "credentials",
                "headers",
                "mcp_env",
                "mcp_headers",
            } or self._is_runtime_object(key, item):
                continue
            result[str(key)] = self._json_safe(item, depth + 1)
        return result

    @staticmethod
    def _is_runtime_object(key: Any, value: Any) -> bool:
        excluded = {"mcp_registry", "registry", "transport", "process", "client"}
        safe_types = (str, int, float, bool, list, dict)
        return str(key) in excluded and not isinstance(value, safe_types)

    @staticmethod
    def _json_safe_object(value: Any) -> Any:
        try:
            json.dumps(value)
            return value
        except (TypeError, ValueError):
            return redact_persisted_text(str(value))

    def _sanitize_runtime_state(
        self,
        state_dict: Dict[str, Any],
        preserve_final_result: bool = False,
    ) -> Dict[str, Any]:
        safe = self._json_safe(state_dict)
        if not isinstance(safe, dict):
            return {}
        self._remove_runtime_context(safe)
        context = safe.get("context")
        if isinstance(context, dict):
            for key in ("session_summary", "relevant_memories"):
                context.pop(key, None)
        status = str(safe.get("status") or "")
        final_result = safe.pop("final_result", None)
        safe["final_result_available"] = (
            final_result is not None or bool(safe.get("final_result_available"))
        )
        if (
            preserve_final_result
            and status == "completed"
            and final_result is not None
            and self._final_result_fits_message_limit(final_result)
        ):
            safe["final_result"] = final_result
        safe.pop("history", None)
        context = safe.get("context")
        pending = isinstance(context, dict) and bool(
            context.get("pending_human_tool") or context.get("pending_client_execution")
        )
        if status not in {"running", "waiting_human", "waiting_client"}:
            safe["context"] = {}
            safe.pop("private_contexts", None)
        elif status == "running" and not pending:
            safe.pop("private_contexts", None)
        return safe

    @staticmethod
    def _remove_runtime_context(state: Dict[str, Any]) -> None:
        context = state.get("context")
        if isinstance(context, dict):
            for key in RUNTIME_ENVIRONMENT_CONTEXT_KEYS:
                context.pop(key, None)

    @staticmethod
    def _bound_history(state: Dict[str, Any]) -> None:
        history = state.get("history")
        if isinstance(history, list) and len(history) > 200:
            state["history"] = history[-200:]

    def _snapshot_record(self, record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        try:
            return self._build_snapshot(record)
        except Exception:
            return None

    def _build_snapshot(self, record: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "schema_version": AGENT_RUN_STORE_SCHEMA_VERSION,
            "runtime_state_schema_version": AGENT_RUNTIME_STATE_SCHEMA_VERSION,
            "run_id": record.get("run_id"),
            "session_id": record.get("session_id"),
            "client_id": record.get("client_id", ""),
            "owner_id": record.get("owner_id") or record.get("client_id", ""),
            "runtime_owner_worker_id": record.get("runtime_owner_worker_id"),
            "runtime_owner_epoch": record.get("runtime_owner_epoch", 1),
            "active_run_reservation": self._json_safe(record.get("active_run_reservation")),
            "idempotency_key": record.get("idempotency_key"),
            "idempotency_fingerprint": record.get("idempotency_fingerprint"),
            "final_message_id": record.get("final_message_id"),
            "final_message_pending": bool(record.get("final_message_pending")),
            "runtime_state": self._snapshot_runtime_state(record),
            "orchestration": self._orchestration_projection(record)["orchestration"],
            "tasks": self._orchestration_projection(record)["tasks"],
            "response": self._json_safe(record.get("stored_response") or {}),
            "decisions": self._json_safe(list(record.get("decisions") or [])),
            "client_results": self._json_safe(list(record.get("client_results") or [])),
            "events": self._json_safe(list(record.get("events") or [])[-2000:]),
        }

    def _snapshot_runtime_state(self, record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        runtime = record.get("runtime")
        if runtime is not None:
            try:
                return self._sanitize_runtime_state(
                    runtime.get_state().to_dict(),
                    preserve_final_result=not bool(record.get("final_message_id")),
                )
            except Exception:
                return None
        state = record.get("runtime_state")
        return (
            self._sanitize_runtime_state(
                state,
                preserve_final_result=not bool(record.get("final_message_id")),
            )
            if isinstance(state, dict)
            else None
        )

    async def takeover_offline_runtime(
        self,
        run_id: str,
        client_id: str = "",
        client_identity: Optional[Dict[str, Any]] = None,
    ) -> bool:
        if getattr(self, "run_store_backend", "file") != "redis":
            return False
        try:
            stored = await asyncio.to_thread(self.shared_run_store.get, run_id)
        except Exception as error:
            raise HTTPException(status_code=503, detail="Shared Run state is unavailable") from error
        if stored is None:
            return False
        version, snapshot = stored
        if not isinstance(snapshot, dict):
            raise HTTPException(status_code=503, detail="Shared Run snapshot is invalid")
        self._assert_owner(snapshot, client_id, client_identity)
        response = snapshot.get("stored_response") or snapshot.get("response") or {}
        runtime_state = snapshot.get("runtime_state") or {}
        status = str(response.get("status") or runtime_state.get("status") or "")
        if status not in {"running", "waiting_human", "waiting_client"}:
            return False
        owner_id = str(snapshot.get("runtime_owner_worker_id") or "").strip()
        if not owner_id:
            raise HTTPException(status_code=503, detail="Active Run owner is not recorded")
        local_record = (getattr(self, "runs", {}) or {}).get(run_id)
        local_task = (getattr(self, "tasks", {}) or {}).get(run_id)
        if owner_id == self.runtime_worker_id:
            if local_task is not None and not local_task.done():
                return False
            local_runtime = local_record.get("runtime") if isinstance(local_record, dict) else None
            if local_runtime is not None:
                active_runtime_task = getattr(local_runtime, "_active_run_task", None)
                if active_runtime_task is not None and not active_runtime_task.done():
                    return False
                if status in {"waiting_human", "waiting_client"}:
                    return False
        registry = getattr(self, "runtime_worker_registry", None)
        if registry is None:
            raise HTTPException(status_code=503, detail="Runtime worker registry is unavailable")
        try:
            worker = await asyncio.to_thread(registry.get, owner_id)
        except Exception as error:
            raise HTTPException(status_code=503, detail="Runtime worker registry is unavailable") from error
        try:
            expires_at = float((worker or {}).get("expires_at") or 0)
        except (TypeError, ValueError):
            expires_at = 0
        if (
            owner_id != self.runtime_worker_id
            and isinstance(worker, dict)
            and worker.get("status") == "online"
            and expires_at > time.time()
        ):
            return False
        single_checkpoint = (runtime_state.get("context") or {}).get("single_agent_checkpoint") if isinstance(runtime_state, dict) else None
        deadline_at_unix = single_checkpoint.get("deadline_at_unix") if isinstance(single_checkpoint, dict) else None
        deadline_invalid = deadline_at_unix is not None and (
            isinstance(deadline_at_unix, bool)
            or not isinstance(deadline_at_unix, (int, float))
            or not math.isfinite(deadline_at_unix)
        )
        deadline_expired = (
            deadline_at_unix is not None
            and not deadline_invalid
            and deadline_at_unix <= time.time()
        )
        if status == "running" and (deadline_invalid or deadline_expired):
            deadline_error = (
                "single_agent_run_deadline_invalid"
                if deadline_invalid
                else "single_agent_run_deadline_exceeded"
            )
            runtime_state["status"] = "failed"
            runtime_state["error_message"] = deadline_error
            response["status"] = "failed"
            response["error"] = deadline_error
            expired_snapshot = dict(snapshot)
            expired_snapshot["runtime_state"] = runtime_state
            expired_snapshot["response"] = response
            try:
                new_version = await asyncio.to_thread(
                    self.shared_run_store.save,
                    run_id,
                    expired_snapshot,
                    version,
                )
            except Exception as error:
                raise HTTPException(status_code=409, detail="Run deadline failure persistence conflicted") from error
            self._store_versions[run_id] = new_version
            expired_record = self._restore_run_record(expired_snapshot)
            if expired_record is not None:
                self.runs[run_id] = expired_record
            return
        if not self._is_resumable_state({"stored_response": response, "runtime_owner_epoch": snapshot.get("runtime_owner_epoch"), "runtime_owner_worker_id": snapshot.get("runtime_owner_worker_id")}, runtime_state):
            raise HTTPException(status_code=503, detail="Offline Runtime has no safe recovery checkpoint")
        try:
            owner_epoch = snapshot.get("runtime_owner_epoch", 1)
            if isinstance(owner_epoch, bool) or not isinstance(owner_epoch, int) or owner_epoch < 1:
                raise ValueError("Run owner epoch is invalid")
            claimed = dict(snapshot)
            claimed["runtime_owner_worker_id"] = self.runtime_worker_id
            claimed["runtime_owner_epoch"] = owner_epoch + 1
            claimed["runtime_owner_claimed_at"] = time.time()
            new_version = await asyncio.to_thread(
                self.shared_run_store.save,
                run_id,
                claimed,
                version,
            )
        except Exception as error:
            raise HTTPException(status_code=409, detail="Another worker claimed Runtime recovery") from error
        self._store_versions[run_id] = new_version
        record = self._restore_run_record(claimed)
        if record is None:
            raise HTTPException(status_code=503, detail="Claimed Run snapshot could not be restored")
        record["runtime_owner_worker_id"] = self.runtime_worker_id
        record["runtime_owner_epoch"] = owner_epoch + 1
        self.runs[run_id] = record
        runtime = self._rehydrate_runtime(record)
        if runtime is None:
            raise HTTPException(status_code=409, detail="Offline Runtime recovery could not be initialized")
        runtime_status = getattr(runtime.state.status, "value", str(runtime.state.status))
        if runtime_status == "failed":
            persist = getattr(runtime, "_persist_callback", None)
            if callable(persist):
                try:
                    await asyncio.to_thread(persist)
                except Exception:
                    logger.error("Failed to persist Single-Agent recovery failure", extra={"run_id": run_id})
            return
        if runtime_status == "running":
            runtime._run_prepared = True
        from application.runtime.active_run_admission import (
            ActiveRunReservation,
            ActiveRunLimitExceeded,
        )
        saved_reservation = record.get("active_run_reservation")
        reservation = None
        if isinstance(saved_reservation, dict):
            try:
                reservation = ActiveRunReservation(
                    owner_id=str(saved_reservation["owner_id"]),
                    token=str(saved_reservation["token"]),
                    expires_at=float(saved_reservation["expires_at"]),
                    lease_seconds=int(saved_reservation["lease_seconds"]),
                    owner_key=str(saved_reservation["owner_key"]),
                    global_key=str(saved_reservation["global_key"]),
                )
            except (KeyError, TypeError, ValueError):
                reservation = None
        if reservation is None or not await asyncio.to_thread(self.active_run_admission.renew, reservation):
            try:
                reservation = await asyncio.to_thread(
                    self.active_run_admission.reserve,
                    str(record.get("client_id") or "anonymous"),
                    self._active_run_limit("MAX_ACTIVE_RUNS_PER_CLIENT", 4, 256),
                    self._active_run_limit("MAX_ACTIVE_RUNS_GLOBAL", 64, 4096),
                )
            except ActiveRunLimitExceeded as error:
                raise HTTPException(status_code=503, detail="Recovered Run exceeds active admission limits") from error
        record["active_run_reservation"] = self._serialize_active_run_reservation(reservation)
        snapshot_payload = self._snapshot_record(record)
        if snapshot_payload is None:
            raise HTTPException(status_code=503, detail="Recovered Run snapshot could not be serialized")
        try:
            new_version = await asyncio.to_thread(
                self.shared_run_store.save,
                run_id,
                snapshot_payload,
                self._store_versions[run_id],
            )
        except Exception as error:
            raise HTTPException(status_code=503, detail="Recovered Run ownership could not be persisted") from error
        self._store_versions[run_id] = new_version
        self._start_active_run_lease(record, reservation)
        if runtime_status == "running":
            initial_input = runtime.state.context.get("initial_input")
            if initial_input is None:
                raise HTTPException(status_code=409, detail="Recovered Run has no original input")
            self._start_background(
                record,
                initial_input,
                runtime.state.current_agent or "qa",
                runtime.state.context,
            )
        return True

    @staticmethod
    def _final_result_fits_message_limit(value: Any) -> bool:
        try:
            limit = int(os.getenv("CONVERSATION_MESSAGE_MAX_BYTES", "65536"))
            if limit < 1:
                return False
            serialized = json.dumps(
                value,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            return len(serialized.encode("utf-8")) <= limit
        except (TypeError, ValueError, OverflowError):
            return False

    def _read_runtime_state(self, runtime: Any) -> Optional[Dict[str, Any]]:
        try:
            return self._sanitize_runtime_state(runtime.get_state().to_dict())
        except Exception:
            return None

    def _load_store(self) -> None:
        try:
            if getattr(self, "run_store_backend", "file") == "redis":
                self._load_redis_store()
                return
            path = self._store_file()
            if not os.path.exists(path):
                return
            with open(path, "r", encoding="utf-8") as stream:
                data = json.load(stream)
            data = self._migrate_store_payload(data)
            self.session_latest = data.get("session_latest") or {}
            self._restore_run_records(data.get("runs") or [])
        except Exception as error:
            if getattr(self, "run_store_backend", "file") == "redis":
                raise RuntimeError("Shared Run Store could not be loaded") from error
            logger.error("Failed to load agent run store", extra={"error_type": type(error).__name__})

    def _load_redis_store(self) -> None:
        store = self.shared_run_store
        metadata = store.get(SHARED_RUN_STORE_METADATA_ID)
        if metadata is not None:
            version, payload = metadata
            self._store_versions[SHARED_RUN_STORE_METADATA_ID] = version
            migrated = self._migrate_store_payload(payload)
            self.session_latest = migrated.get("session_latest") or {}
        records = []
        for run_id, version, snapshot in store.list():
            if run_id == SHARED_RUN_STORE_METADATA_ID:
                continue
            records.append(snapshot)
            self._store_versions[run_id] = version
        self._restore_run_records(records)

    def _refresh_shared_session_latest(self) -> None:
        if getattr(self, "run_store_backend", "file") != "redis":
            return
        try:
            metadata = self.shared_run_store.get(SHARED_RUN_STORE_METADATA_ID)
        except Exception as error:
            raise HTTPException(status_code=503, detail="Shared Session index is unavailable") from error
        if metadata is None:
            return
        version, payload = metadata
        if version <= self._store_versions.get(SHARED_RUN_STORE_METADATA_ID, 0):
            return
        try:
            migrated = self._migrate_store_payload(payload)
            session_latest = migrated.get("session_latest") or {}
            if not isinstance(session_latest, dict):
                raise ValueError("Shared Session index is invalid")
        except Exception as error:
            raise HTTPException(status_code=503, detail="Shared Session index is invalid") from error
        self.session_latest = session_latest
        self._store_versions[SHARED_RUN_STORE_METADATA_ID] = version

    def _refresh_shared_run_record(self, run_id: str) -> Optional[Dict[str, Any]]:
        local = self.runs.get(run_id)
        if getattr(self, "run_store_backend", "file") != "redis":
            return local
        try:
            stored = self.shared_run_store.get(run_id)
        except Exception as error:
            raise HTTPException(status_code=503, detail="Shared Run state is unavailable") from error
        if stored is None:
            return local
        version, snapshot = stored
        if version <= self._store_versions.get(run_id, 0):
            return local
        response = (
            snapshot.get("stored_response")
            or snapshot.get("response")
            or (local or {}).get("stored_response")
            or {}
        )
        runtime_state = snapshot.get("runtime_state") or (local or {}).get("runtime_state") or {}
        status = str(response.get("status") or runtime_state.get("status") or "")
        active_task = (getattr(self, "tasks", None) or {}).get(run_id)
        if status == "running" or (active_task is not None and not active_task.done()):
            raise HTTPException(
                status_code=409,
                detail="Run state is owned by another worker and cannot be refreshed safely",
            )
        try:
            restored = self._restore_run_record(snapshot)
            if restored is None:
                raise ValueError("Shared Run snapshot is invalid")
        except Exception as error:
            raise HTTPException(status_code=503, detail="Shared Run snapshot is invalid") from error
        self.runs[run_id] = restored
        self._store_versions[run_id] = version
        return restored

    @staticmethod
    def _migrate_store_payload(data: Dict[str, Any]) -> Dict[str, Any]:
        if not isinstance(data, dict):
            raise ValueError("Run Store payload must be an object")
        version = int(data.get("schema_version", 1))
        serialization_version = int(data.get("serialization_version", 1))
        if version < 1 or version > AGENT_RUN_STORE_SCHEMA_VERSION:
            raise ValueError(f"Unsupported Run Store schema version: {version}")
        if serialization_version != AGENT_RUN_STORE_SERIALIZATION_VERSION:
            raise ValueError(f"Unsupported Run Store serialization version: {serialization_version}")
        if version == 1:
            migrated = dict(data)
            migrated["schema_version"] = AGENT_RUN_STORE_SCHEMA_VERSION
            migrated["serialization_version"] = AGENT_RUN_STORE_SERIALIZATION_VERSION
            migrated["runs"] = [
                {
                    **item,
                    "schema_version": AGENT_RUN_STORE_SCHEMA_VERSION,
                    "runtime_state_schema_version": item.get(
                        "runtime_state_schema_version", AGENT_RUNTIME_STATE_SCHEMA_VERSION
                    ),
                }
                for item in data.get("runs") or []
                if isinstance(item, dict)
            ]
            return migrated
        return data

    def _restore_run_records(self, records: list[Dict[str, Any]]) -> None:
        if not isinstance(records, list):
            logger.error("Run Store records must be a list")
            return
        for item in records:
            try:
                record = self._restore_run_record(item)
            except Exception as error:
                logger.error("Failed to restore an individual Run record", extra={"error_type": type(error).__name__})
                continue
            if record is not None:
                self.runs[record["run_id"]] = record

    def _restore_run_record(self, item: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if not isinstance(item, dict):
            return None
        run_id = str(item.get("run_id") or "")
        session_id = str(item.get("session_id") or "")
        try:
            schema_version = int(item.get("schema_version", AGENT_RUN_STORE_SCHEMA_VERSION))
            runtime_state_version = int(
                item.get("runtime_state_schema_version", AGENT_RUNTIME_STATE_SCHEMA_VERSION)
            )
        except (TypeError, ValueError):
            return None
        if (
            not run_id
            or not session_id
            or schema_version != AGENT_RUN_STORE_SCHEMA_VERSION
        ):
            return None
        runtime_state = item.get("runtime_state")
        response = self._normalize_stored_response(item.get("response") or {})
        if runtime_state is not None and not isinstance(runtime_state, dict):
            runtime_state = None
            response = self._recovery_failure_response(
                run_id, session_id, "Invalid Run recovery snapshot"
            )
        elif isinstance(runtime_state, dict):
            if runtime_state_version != AGENT_RUNTIME_STATE_SCHEMA_VERSION:
                runtime_state = None
                response = self._recovery_failure_response(
                    run_id, session_id, "Unsupported Run recovery snapshot version"
                )
            else:
                try:
                    runtime_state = self._normalize_runtime_state(runtime_state)
                except (TypeError, ValueError, AttributeError):
                    runtime_state = None
                    response = self._recovery_failure_response(
                        run_id, session_id, "Invalid Run recovery state"
                    )
        runtime_owner_epoch = item.get("runtime_owner_epoch", 1)
        if isinstance(runtime_owner_epoch, bool) or not isinstance(runtime_owner_epoch, int) or runtime_owner_epoch < 1:
            return None
        return {
            "run_id": run_id,
            "session_id": session_id,
            "client_id": str(item.get("client_id") or ""),
            "owner_id": str(item.get("owner_id") or item.get("client_id") or ""),
            "runtime_owner_epoch": runtime_owner_epoch,
            "runtime_owner_worker_id": (
                str(item.get("runtime_owner_worker_id"))
                if item.get("runtime_owner_worker_id")
                else None
            ),
            "active_run_reservation": (
                self._json_safe(item.get("active_run_reservation"))
                if isinstance(item.get("active_run_reservation"), dict)
                else None
            ),
            "idempotency_key": item.get("idempotency_key"),
            "idempotency_fingerprint": item.get("idempotency_fingerprint"),
            "final_message_id": item.get("final_message_id"),
            "final_message_pending": bool(item.get("final_message_pending")),
            "runtime": None,
            "state": None,
            "stored_response": response,
            "runtime_state": runtime_state,
            "orchestration": self._json_safe(item.get("orchestration") or {}),
            "tasks": self._json_safe(item.get("tasks") or []),
            "decisions": list(item.get("decisions") or []),
            "client_results": list(item.get("client_results") or []),
            "events": list(item.get("events") or [])[-2000:],
        }

    @staticmethod
    def _recovery_failure_response(run_id: str, session_id: str, message: str) -> Dict[str, Any]:
        return {
            "run_id": run_id,
            "session_id": session_id,
            "status": "failed",
            "error": message,
            "state": {"status": "failed", "error_message": message},
        }

    @staticmethod
    def _normalize_runtime_state(state: Dict[str, Any]) -> Dict[str, Any]:
        if not isinstance(state, dict):
            raise ValueError("Run recovery state must be an object")
        normalized = dict(state)
        status = str(normalized.get("status") or "")
        context = normalized.get("context")
        if not isinstance(context, dict):
            raise ValueError("Run recovery context must be an object")
        human = context.get("pending_human_tool")
        client = context.get("pending_client_execution")
        if human and client:
            pending = None
            failure = "Run recovery contains conflicting pending operations"
        elif status == "running":
            pending = human or client
            failure = "Interrupted by server restart" if pending is None else ""
            if pending is not None:
                status = "waiting_human" if human else "waiting_client"
        elif status == "waiting_human":
            pending = human
            failure = "" if isinstance(pending, dict) else "Pending human decision is missing"
        elif status == "waiting_client":
            pending = client
            failure = "" if isinstance(pending, dict) else "Pending client execution is missing"
        elif status in {"completed", "failed", "max_iterations"}:
            pending = None
            failure = (
                "Terminal Run snapshot contains pending operations"
                if human or client
                else ""
            )
        else:
            pending = None
            failure = "Run recovery status is unsupported"
        if pending is not None:
            pending_id = (
                pending.get("pending_id")
                if isinstance(pending, dict)
                else None
            )
            if status == "waiting_client" and isinstance(pending, dict):
                pending_id = pending.get("execution_id") or pending_id
            if not isinstance(pending, dict) or not isinstance(pending_id, str) or not pending_id.strip():
                failure = "Pending recovery payload is invalid"
            else:
                expires_at = pending.get("expires_at")
                if expires_at is not None:
                    try:
                        expiry = float(expires_at)
                        if not math.isfinite(expiry) or expiry <= time.time():
                            failure = "Pending operation expired before Run recovery"
                    except (TypeError, ValueError):
                        failure = "Pending operation expiry is invalid"
        if failure:
            context.pop("pending_human_tool", None)
            context.pop("pending_client_execution", None)
            normalized["status"] = "failed"
            normalized["error_message"] = failure
            normalized["private_contexts"] = {}
            return normalized
        normalized["status"] = status
        if status != "running":
            normalized["error_message"] = ""
        return normalized

    @staticmethod
    def _normalize_stored_response(response: Dict[str, Any]) -> Dict[str, Any]:
        if not isinstance(response, dict):
            return {}
        status = str(response.get("status") or "failed")
        if status == "running":
            return AgentRunStoreMixin._mark_interrupted(response)
        if status in {"waiting_human", "waiting_client"}:
            response.setdefault("state", {})
            if isinstance(response["state"], dict):
                response["state"]["error_message"] = response["state"].get("error_message") or ""
        return response

    @staticmethod
    def _mark_interrupted(response: Dict[str, Any]) -> Dict[str, Any]:
        response["status"] = "failed"
        state = response.setdefault("state", {})
        if isinstance(state, dict):
            state["status"] = "failed"
            state["error_message"] = "Interrupted by server restart"
        response["error"] = "Interrupted by server restart"
        return response

    def get_run_events(
        self,
        run_id: str,
        client_id: str = "",
        client_identity: Optional[Dict[str, Any]] = None,
        after_event_id: Optional[str] = None,
        limit: int = 100,
    ) -> Dict[str, Any]:
        record = self.runs.get(run_id)
        if not record:
            raise HTTPException(status_code=404, detail="Run not found")
        self._assert_owner(record, client_id, client_identity)
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 500:
            raise HTTPException(status_code=422, detail="event_limit_out_of_range")
        events = list(record.get("events") or [])
        runtime = record.get("runtime")
        observability = getattr(runtime, "task_observability", None) if runtime is not None else None
        if observability is not None:
            existing_ids = {event.get("event_id") for event in events}
            serialize = getattr(self, "_serialize_task_event", None)
            if callable(serialize):
                for event in observability.events(run_id):
                    serialized = serialize(event)
                    if serialized.get("event_id") not in existing_ids:
                        events.append(serialized)
                        existing_ids.add(serialized.get("event_id"))
                events.sort(key=lambda event: (event.get("timestamp") or 0, event.get("event_id") or ""))
        if len(events) > 2000:
            events = events[-2000:]
        cursor_expired = False
        if after_event_id:
            cursor = next((index for index, event in enumerate(events) if event.get("event_id") == after_event_id), None)
            if cursor is None:
                cursor_expired = bool(events)
            else:
                events = events[cursor + 1:]
        page = events[:limit]
        return redact_public_data({
            "run_id": run_id,
            "events": page,
            "next_event_id": page[-1].get("event_id") if page else after_event_id,
            "has_more": len(events) > len(page),
            "cursor_expired": cursor_expired,
        })

    def _response(self, record: Dict[str, Any]) -> Dict[str, Any]:
        runtime = record.get("runtime")
        if runtime is not None:
            response = self._runtime_response(record, runtime)
        else:
            runtime_state = record.get("runtime_state")
            if isinstance(runtime_state, dict):
                response = self._runtime_state_response(record, runtime_state)
            else:
                response = self._stored_response(record)
        projection = self._orchestration_projection(record)
        if projection["orchestration"] is not None:
            response["orchestration"] = projection["orchestration"]
            if (
                projection["orchestration"].get("status") == "failed"
                and response.get("status") in {"waiting_human", "waiting_client"}
            ):
                response["status"] = "failed"
                state = response.get("state")
                if isinstance(state, dict):
                    state["status"] = "failed"
                    state["error_message"] = "pending_expired"
        response["tasks"] = projection["tasks"]
        return redact_public_data(response)

    def _persist_recovered_pending_projection(self, record, response):
        if record.get("runtime") is not None or response.get("status") != "failed":
            return False
        orchestration = response.get("orchestration")
        runtime_state = record.get("runtime_state")
        if (
            not isinstance(orchestration, dict)
            or orchestration.get("status") != "failed"
            or not isinstance(runtime_state, dict)
        ):
            return False
        tasks = response.get("tasks") or []
        if any(
            isinstance(task, dict) and task.get("status") in {"waiting_human", "waiting_client"}
            for task in tasks
        ):
            return False
        context = runtime_state.get("context")
        if not isinstance(context, dict):
            return False
        task_errors = {
            str(task.get("task_id")): str(task.get("error_summary") or "")
            for task in tasks
            if isinstance(task, dict) and task.get("task_id")
        }
        pending_records = context.get("task_pending_records") or []
        for pending in pending_records:
            if not isinstance(pending, dict):
                continue
            error = task_errors.get(str(pending.get("task_id") or ""))
            if error in {"pending_expired", "pending_interrupted"}:
                pending["status"] = "expired"
                if error == "pending_interrupted":
                    pending.setdefault("task_outcome", {
                        "error": "claimed_action_interrupted",
                        "side_effect_state": "uncertain",
                    })
        record["tasks"] = [dict(task) for task in tasks if isinstance(task, dict)]
        record["orchestration"] = dict(orchestration)
        runtime_state["status"] = "failed"
        state = response.get("state")
        runtime_state["error_message"] = (
            str(state.get("error_message") or "pending_expired")
            if isinstance(state, dict)
            else "pending_expired"
        )
        context["orchestration_status"] = "failed"
        context["pending_tasks"] = []
        context["orchestration_pending_tasks"] = []
        context["orchestration_waiting_task_ids"] = []
        context.pop("pending_human_tool", None)
        context.pop("pending_client_execution", None)
        stored = record.get("stored_response")
        if isinstance(stored, dict):
            stored["status"] = "failed"
            stored_state = stored.setdefault("state", {})
            if isinstance(stored_state, dict):
                stored_state["status"] = "failed"
                stored_state["error_message"] = runtime_state["error_message"]
            stored["orchestration"] = dict(orchestration)
            stored["tasks"] = [dict(task) for task in tasks if isinstance(task, dict)]
        return True

    def _orchestration_projection(self, record: Dict[str, Any]) -> Dict[str, Any]:
        runtime = record.get("runtime")
        orchestrator = getattr(runtime, "orchestrator", None) if runtime is not None else None
        run_state = getattr(orchestrator, "run_state", None)
        if run_state is None:
            tasks = [dict(item) for item in record.get("tasks") or [] if isinstance(item, dict)]
            runtime_state = record.get("runtime_state") or {}
            context = runtime_state.get("context") if isinstance(runtime_state, dict) else {}
            pending_records = context.get("task_pending_records") if isinstance(context, dict) else []
            pending_by_task = {
                str(item.get("task_id")): item
                for item in pending_records or []
                if isinstance(item, dict) and item.get("task_id")
            }
            for task in tasks:
                pending = pending_by_task.get(str(task.get("task_id") or ""))
                if pending is None or task.get("status") not in {"waiting_human", "waiting_client"}:
                    continue
                pending_status = str(pending.get("status") or "pending")
                expires_at = pending.get("expires_at")
                if pending_status == "pending" and isinstance(expires_at, (int, float)) and not isinstance(expires_at, bool) and expires_at <= time.time():
                    pending_status = "expired"
                outcome = pending.get("task_outcome") or {}
                interrupted = (
                    pending_status == "claimed"
                    or isinstance(outcome, dict) and outcome.get("error") == "claimed_action_interrupted"
                )
                if pending_status in {"expired", "claimed"}:
                    task["status"] = "failed"
                    task["progress"] = 100
                    task["error_summary"] = "pending_interrupted" if interrupted else "pending_expired"
                elif pending_status == "cancelled":
                    task["status"] = "cancelled"
                    task["progress"] = 100
                    task["error_summary"] = (
                        "side_effect_uncertain"
                        if isinstance(outcome, dict) and outcome.get("error") == "claimed_action_interrupted"
                        else ""
                    )
            orchestration = dict(record.get("orchestration") or {})
            statuses = [str(task.get("status") or "") for task in tasks]
            waiting_human = sum(status == "waiting_human" for status in statuses)
            waiting_client = sum(status == "waiting_client" for status in statuses)
            failed = sum(status == "failed" for status in statuses)
            completed = sum(status == "succeeded" for status in statuses)
            skipped = sum(status == "skipped" for status in statuses)
            orchestration.update({
                "failed_count": failed,
                "completed_count": completed,
                "waiting_human_count": waiting_human,
                "waiting_client_count": waiting_client,
            })
            if "cancelled" in statuses and all(
                status in {"succeeded", "failed", "cancelled", "skipped"} for status in statuses
            ):
                orchestration["status"] = "cancelled"
            elif failed and not waiting_human and not waiting_client and all(
                status in {"succeeded", "failed", "cancelled", "skipped"} for status in statuses
            ):
                orchestration["status"] = "partial_success" if completed or skipped else "failed"
            elif waiting_human:
                orchestration["status"] = "waiting_human"
            elif waiting_client:
                orchestration["status"] = "waiting_client"
            return {"orchestration": orchestration, "tasks": tasks}

        state = runtime.get_state()
        pending_records = state.context.get("task_pending_records") or []
        pending_by_id = {
            str(item.get("pending_id")): item
            for item in pending_records
            if isinstance(item, dict) and item.get("pending_id")
        }
        statuses = []
        projected_statuses = {}
        for task in run_state.tasks:
            status = str(getattr(task.status, "value", task.status))
            pending = pending_by_id.get(str(getattr(task, "pending_id", "") or ""))
            if pending is not None and status in {"waiting_human", "waiting_client"}:
                pending_status = str(pending.get("status") or "pending")
                expires_at = pending.get("expires_at")
                if pending_status == "pending" and isinstance(expires_at, (int, float)) and not isinstance(expires_at, bool) and expires_at <= time.time():
                    pending_status = "expired"
                if pending_status in {"expired", "claimed"}:
                    status = "failed"
                elif pending_status == "cancelled":
                    status = "cancelled"
            statuses.append(status)
            projected_statuses[str(task.task_id)] = status
        completed = sum(status == "succeeded" for status in statuses)
        failed = sum(status == "failed" for status in statuses)
        skipped = sum(status == "skipped" for status in statuses)
        waiting_human = sum(status == "waiting_human" for status in statuses)
        waiting_client = sum(status == "waiting_client" for status in statuses)
        phase = str(getattr(run_state.phase, "value", run_state.phase))
        if phase == "complete":
            run_status = "partial_success" if failed or skipped else "completed"
        elif phase == "fail":
            run_status = "failed"
        elif phase == "cancel":
            run_status = "cancelled"
        elif waiting_human:
            run_status = "waiting_human"
        elif waiting_client:
            run_status = "waiting_client"
        elif phase == "replan":
            run_status = "replanning"
        elif failed and all(status in {"succeeded", "failed", "cancelled", "skipped"} for status in statuses):
            run_status = "partial_success" if completed or skipped else "failed"
        else:
            run_status = "running"

        progress_by_status = {
            "pending": 0,
            "ready": 0,
            "running": 50,
            "waiting_human": 50,
            "waiting_client": 50,
            "succeeded": 100,
            "failed": 100,
            "cancelled": 100,
            "skipped": 100,
        }
        allowed_statuses = set(progress_by_status)
        tasks = []
        for task in run_state.tasks:
            status = projected_statuses.get(str(task.task_id), str(getattr(task.status, "value", task.status)))
            if status not in allowed_statuses:
                status = "unknown"
            pending = pending_by_id.get(str(getattr(task, "pending_id", "") or ""))
            pending_status = str(pending.get("status") or "") if pending is not None else ""
            pending_expired = (
                pending_status == "expired"
                or (
                    pending_status == "pending"
                    and isinstance(pending.get("expires_at"), (int, float))
                    and not isinstance(pending.get("expires_at"), bool)
                    and pending.get("expires_at") <= time.time()
                )
            ) if pending is not None else False
            pending_outcome = pending.get("task_outcome") or {} if pending is not None else {}
            task_error = str(getattr(task, "error", None) or getattr(task, "error_code", "") or "")
            interrupted = (
                pending_status == "claimed"
                or task_error == "pending_interrupted"
                or isinstance(pending_outcome, dict) and pending_outcome.get("error") == "claimed_action_interrupted"
            )
            side_effect_uncertain = getattr(task, "side_effect_state", "") == "uncertain"
            error_code = (
                "side_effect_uncertain"
                if status in {"cancelled", "failed"} and side_effect_uncertain
                else "pending_interrupted"
                if status == "failed" and interrupted
                else "pending_expired"
                if status == "failed" and pending_expired
                else ""
            )
            error = error_code or str(getattr(task, "error_code", "") or "").split(":", 1)[0].strip()
            if not error or len(error) > 80 or not all(char.isalnum() or char in "._-" for char in error):
                error = "task_failed" if getattr(task, "error_code", None) else ""
            started_at = getattr(task, "started_at", None)
            finished_at = getattr(task, "finished_at", None)
            tasks.append({
                "task_id": str(task.task_id)[:128],
                "agent_name": str(task.agent_name)[:128],
                "status": status,
                "progress": progress_by_status.get(status, 0),
                "started_at": started_at.isoformat() if hasattr(started_at, "isoformat") else None,
                "finished_at": finished_at.isoformat() if hasattr(finished_at, "isoformat") else None,
                "error_summary": error,
            })

        return {
            "orchestration": {
                "status": run_status,
                "phase": phase,
                "task_count": len(tasks),
                "completed_count": completed,
                "failed_count": failed,
                "skipped_count": skipped,
                "waiting_human_count": waiting_human,
                "waiting_client_count": waiting_client,
                "replan_count": len(getattr(orchestrator, "replan_records", ())),
            },
            "tasks": tasks,
        }

    def _runtime_state_response(
        self, record: Dict[str, Any], state: Dict[str, Any]
    ) -> Dict[str, Any]:
        context = state.get("context") or {}
        pending_human = self._with_ids(context.get("pending_human_tool"), record)
        pending_client = self._with_ids(context.get("pending_client_execution"), record)
        return {
            "run_id": record["run_id"],
            "session_id": record["session_id"],
            "final_message_id": record.get("final_message_id"),
            "status": str(state.get("status") or "failed"),
            "current_agent": state.get("current_agent"),
            "pending": pending_human or pending_client,
            "pending_human": pending_human,
            "pending_client_execution": pending_client,
            "state": self._public_state_from_dict(state),
        }

    @staticmethod
    def _public_state_from_dict(state: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "status": str(state.get("status") or "failed"),
            "current_agent": state.get("current_agent"),
            "iteration_count": state.get("iteration_count", 0),
            "iteration_count_round": state.get("iteration_count_round", 0),
            "max_iterations": state.get("max_iterations", 0),
            "error_message": state.get("error_message") or "",
            "has_final_result": state.get("final_result") is not None or bool(state.get("final_result_available")),
        }

    @staticmethod
    def _stored_response(record: Dict[str, Any]) -> Dict[str, Any]:
        response = record.get("stored_response") or {}
        response.setdefault("run_id", record.get("run_id"))
        response.setdefault("session_id", record.get("session_id"))
        response.setdefault("final_message_id", record.get("final_message_id"))
        return response

    def _runtime_response(self, record: Dict[str, Any], runtime: Any) -> Dict[str, Any]:
        state = runtime.get_state()
        pending_human = self._with_ids(state.context.get("pending_human_tool"), record)
        pending_client = self._with_ids(state.context.get("pending_client_execution"), record)
        return {
            "run_id": record["run_id"],
            "session_id": record["session_id"],
            "final_message_id": record.get("final_message_id"),
            "status": state.status.value,
            "current_agent": state.current_agent,
            "pending": pending_human or pending_client,
            "pending_human": pending_human,
            "pending_client_execution": pending_client,
            "state": self._public_state(state),
        }

    @staticmethod
    def _public_state(state) -> Dict[str, Any]:
        return {
            "status": state.status.value,
            "current_agent": state.current_agent,
            "iteration_count": getattr(state, "iteration_count", 0),
            "iteration_count_round": getattr(state, "iteration_count_round", 0),
            "max_iterations": getattr(state, "max_iterations", 0),
            "error_message": getattr(state, "error_message", "") or "",
            "has_final_result": getattr(state, "final_result", None) is not None,
        }

    @staticmethod
    def _with_ids(
        pending: Optional[Dict[str, Any]], record: Dict[str, Any]
    ) -> Optional[Dict[str, Any]]:
        if not isinstance(pending, dict):
            return pending
        enriched = dict(pending)
        enriched.setdefault("session_id", record["session_id"])
        enriched.setdefault("run_id", record["run_id"])
        return enriched
