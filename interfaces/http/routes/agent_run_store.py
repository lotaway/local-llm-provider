import json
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


class AgentRunStoreMixin:
    def _store_file(self) -> str:
        if self.store_path:
            return self.store_path
        return os.path.join(os.getenv("DATA_PATH", "."), "agent_runs.json")

    def _save_store(self) -> bool:
        if not self.store_enabled:
            return False
        try:
            with self._store_lock:
                self._write_store_payload(self._build_store_payload())
            return True
        except Exception as error:
            logger.error("Failed to persist agent runs", extra={"error_type": type(error).__name__})
            return False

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

    def _sanitize_runtime_state(self, state_dict: Dict[str, Any]) -> Dict[str, Any]:
        safe = self._json_safe(state_dict)
        if not isinstance(safe, dict):
            return {}
        self._remove_runtime_context(safe)
        context = safe.get("context")
        if isinstance(context, dict):
            for key in ("session_summary", "relevant_memories"):
                context.pop(key, None)
        final_result = safe.pop("final_result", None)
        safe["final_result_available"] = (
            final_result is not None or bool(safe.get("final_result_available"))
        )
        safe.pop("history", None)
        context = safe.get("context")
        status = str(safe.get("status") or "")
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
            "idempotency_key": record.get("idempotency_key"),
            "idempotency_fingerprint": record.get("idempotency_fingerprint"),
            "final_message_id": record.get("final_message_id"),
            "runtime_state": self._snapshot_runtime_state(record),
            "task_status": self._task_status_snapshot(record),
            "task_events": self._task_events_snapshot(record),
            "response": self._json_safe(record.get("stored_response") or {}),
            "decisions": self._json_safe(list(record.get("decisions") or [])),
            "client_results": self._json_safe(list(record.get("client_results") or [])),
        }

    def _snapshot_runtime_state(self, record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        runtime = record.get("runtime")
        if runtime is not None:
            return self._read_runtime_state(runtime)
        state = record.get("runtime_state")
        return self._sanitize_runtime_state(state) if isinstance(state, dict) else None

    def _read_runtime_state(self, runtime: Any) -> Optional[Dict[str, Any]]:
        try:
            return self._sanitize_runtime_state(runtime.get_state().to_dict())
        except Exception:
            return None

    def _load_store(self) -> None:
        path = self._store_file()
        if not os.path.exists(path):
            return
        try:
            with open(path, "r", encoding="utf-8") as stream:
                data = json.load(stream)
            data = self._migrate_store_payload(data)
            self.session_latest = data.get("session_latest") or {}
            self._restore_run_records(data.get("runs") or [])
        except Exception as error:
            logger.error("Failed to load agent run store", extra={"error_type": type(error).__name__})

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
        return {
            "run_id": run_id,
            "session_id": session_id,
            "client_id": str(item.get("client_id") or ""),
            "owner_id": str(item.get("owner_id") or item.get("client_id") or ""),
            "idempotency_key": item.get("idempotency_key"),
            "idempotency_fingerprint": item.get("idempotency_fingerprint"),
            "final_message_id": item.get("final_message_id"),
            "runtime": None,
            "state": None,
            "stored_response": response,
            "runtime_state": runtime_state,
            "task_status": self._normalize_task_status(item.get("task_status")),
            "task_events": self._normalize_task_events(item.get("task_events")),
            "decisions": list(item.get("decisions") or []),
            "client_results": list(item.get("client_results") or []),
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
            pendings = [(human, "waiting_human"), (client, "waiting_client")]
            status = "waiting_human"
            failure = ""
        elif human:
            pendings = [(human, "waiting_human")]
            status = "waiting_human"
            failure = ""
        elif client:
            pendings = [(client, "waiting_client")]
            status = "waiting_client"
            failure = ""
        else:
            pendings = []
            failure = ""
            if status == "running":
                if AgentRunStoreMixin._has_durable_final_task_result(normalized, context):
                    status = "completed"
                    orchestration_state = context.get("orchestration_state")
                    if isinstance(orchestration_state, dict):
                        orchestration_state["phase"] = "completed"
                    context.setdefault("task_aggregation", {"status": "ready", "failures": {}, "optional_failures": {}})
                else:
                    failure = "Interrupted by server restart"
            elif status in {"waiting_human", "waiting_client"}:
                failure = "Pending operation is missing"
            elif status not in {"completed", "failed", "max_iterations", "cancelled"}:
                failure = "Run recovery status is unsupported"
        if status in {"completed", "failed", "max_iterations", "cancelled"} and pendings:
            failure = "Terminal Run snapshot contains pending operations"
        if pendings:
            for pending, pending_status in pendings:
                pending_id = pending.get("pending_id") if isinstance(pending, dict) else None
                if pending_status == "waiting_client" and isinstance(pending, dict):
                    pending_id = pending.get("execution_id") or pending_id
                if not isinstance(pending, dict) or not isinstance(pending_id, str) or not pending_id.strip():
                    failure = "Pending recovery payload is invalid"
                    break
                expires_at = pending.get("expires_at")
                if expires_at is not None:
                    try:
                        expiry = float(expires_at)
                        if not math.isfinite(expiry) or expiry <= time.time():
                            failure = "Pending operation expired before Run recovery"
                            break
                    except (TypeError, ValueError):
                        failure = "Pending operation expiry is invalid"
                        break
        pending_tasks = context.get("pending_tasks")
        if pending_tasks is not None and (
            not isinstance(pending_tasks, list)
            or len(pending_tasks) > 64
            or any(not isinstance(item, dict) or not isinstance(item.get("pending_id"), str) for item in pending_tasks)
        ):
            failure = "Pending task list is invalid"
        if status in {"completed", "failed", "max_iterations", "cancelled"} and pending_tasks:
            failure = "Terminal Run snapshot contains pending tasks"
        if failure:
            context.pop("pending_human_tool", None)
            context.pop("pending_client_execution", None)
            context.pop("pending_tasks", None)
            normalized["status"] = "failed"
            normalized["error_message"] = failure
            normalized["private_contexts"] = {}
            return normalized
        normalized["status"] = status
        if status != "running":
            normalized["error_message"] = ""
        return normalized

    @staticmethod
    def _has_durable_final_task_result(state: Dict[str, Any], context: Dict[str, Any]) -> bool:
        final_result = state.get("final_result")
        dag = context.get("task_dag")
        tasks = dag.get("tasks") if isinstance(dag, dict) else None
        if not isinstance(final_result, str) or not final_result.strip() or not isinstance(tasks, list) or not tasks:
            return False
        terminal = {"succeeded", "failed", "skipped", "cancelled"}
        for task in tasks:
            if not isinstance(task, dict) or task.get("status") not in terminal:
                return False
            if task.get("required", True) and task.get("status") != "succeeded":
                return False
        return True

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

    def _task_status_snapshot(self, record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        runtime = record.get("runtime")
        if runtime is not None:
            getter = getattr(runtime, "task_status_snapshot", None)
            if callable(getter):
                snapshot = getter()
                if isinstance(snapshot, dict):
                    return self._normalize_task_status(snapshot)
        stored = record.get("task_status")
        if isinstance(stored, dict):
            return self._normalize_task_status(stored)
        state = record.get("runtime_state")
        context = state.get("context") if isinstance(state, dict) else None
        dag = context.get("task_dag") if isinstance(context, dict) else None
        if not isinstance(dag, dict):
            return None
        aggregation = context.get("task_aggregation") or {}
        return self._normalize_task_status({
            "run_id": dag.get("run_id"),
            "session_id": record.get("session_id"),
            "run_status": state.get("status"),
            "execution_mode": context.get("execution_mode"),
            "orchestration_phase": (context.get("orchestration_state") or {}).get("phase"),
            "plan_version": context.get("plan_version"),
            "tasks": dag.get("tasks") or [],
            "aggregation": aggregation,
        })

    @staticmethod
    def _normalize_task_status(snapshot):
        if not isinstance(snapshot, dict):
            return None
        tasks = []
        task_items = snapshot.get("tasks")
        if not isinstance(task_items, (list, tuple)):
            task_items = []
        for task in task_items:
            if not isinstance(task, dict):
                continue
            dependencies = task.get("dependencies")
            if not isinstance(dependencies, (list, tuple)):
                dependencies = []
            tasks.append({
                "task_id": str(task.get("task_id") or "")[:128],
                "agent_name": str(task.get("agent_name") or "")[:128],
                "status": str(task.get("status") or "")[:32],
                "dependencies": [str(value)[:128] for value in dependencies[:32]],
                "priority": task.get("priority", 0),
                "retry_count": task.get("retry_count", 0),
                "started_at": task.get("started_at"),
                "finished_at": task.get("finished_at"),
                "error_code": redact_persisted_text(str(task.get("error_code") or ""))[:256] or None,
                "side_effect_state": str(task.get("side_effect_state") or "none")[:32],
            })
        aggregation = snapshot.get("aggregation")
        if not isinstance(aggregation, dict):
            aggregation = {}
        failures = aggregation.get("failures")
        if not isinstance(failures, dict):
            failures = {}
        optional_failures = aggregation.get("optional_failures")
        if not isinstance(optional_failures, dict):
            optional_failures = {}
        retryable = aggregation.get("retryable_task_ids")
        if not isinstance(retryable, (list, tuple)):
            retryable = []
        return {
            "run_id": str(snapshot.get("run_id") or "")[:128],
            "session_id": str(snapshot.get("session_id") or "")[:128],
            "run_status": str(snapshot.get("run_status") or "")[:32],
            "execution_mode": str(snapshot.get("execution_mode") or "")[:32],
            "orchestration_phase": str(snapshot.get("orchestration_phase") or "")[:32],
            "plan_version": snapshot.get("plan_version"),
            "tasks": tasks[:64],
            "aggregation": {
                "status": str(aggregation.get("status") or "")[:32],
                "failures": {
                    str(key)[:128]: redact_persisted_text(str(value))[:256]
                    for key, value in failures.items()
                },
                "optional_failures": {
                    str(key)[:128]: redact_persisted_text(str(value))[:256]
                    for key, value in optional_failures.items()
                },
                "retryable_task_ids": [str(value)[:128] for value in retryable[:64]],
            },
        }

    def _task_events_snapshot(self, record):
        runtime = record.get("runtime")
        observability = getattr(runtime, "task_observability", None)
        if observability is not None:
            try:
                run_id = str(record.get("run_id") or "")
                snapshot = observability.event_snapshot(run_id, limit=500)
                return self._normalize_task_events(snapshot.get("events"))
            except Exception:
                pass
        return self._normalize_task_events(record.get("task_events"))

    @staticmethod
    def _normalize_task_events(events):
        if not isinstance(events, list):
            return []
        normalized = []
        for event in events[-500:]:
            if not isinstance(event, dict):
                continue
            metadata = event.get("metadata")
            if not isinstance(metadata, dict):
                metadata = {}
            normalized.append({
                "event_id": str(event.get("event_id") or "")[:128],
                "run_id": str(event.get("run_id") or "")[:128],
                "session_id": str(event.get("session_id") or "")[:128],
                "task_id": str(event.get("task_id") or "")[:128] or None,
                "agent_name": str(event.get("agent_name") or "")[:128] or None,
                "event_type": str(event.get("event_type") or "")[:64],
                "timestamp": event.get("timestamp"),
                "status": str(event.get("status") or "")[:32] or None,
                "duration_ms": event.get("duration_ms"),
                "queue_wait_ms": event.get("queue_wait_ms"),
                "error_code": redact_persisted_text(str(event.get("error_code") or ""))[:256] or None,
                "retry_count": event.get("retry_count"),
                "metadata": {
                    str(key)[:64]: redact_persisted_text(str(value))[:256] if isinstance(value, str) else value
                    for key, value in metadata.items()
                    if key in {
                        "model_id", "tool_name", "error_code", "attempt", "dependency_count",
                        "prompt_tokens", "completion_tokens", "total_tokens", "estimated_cost",
                        "effect", "side_effect_state", "retry_count", "plan_version",
                        "task_count", "replan_count", "reason_code", "execution_mode",
                        "pending_count", "optional_failure_count",
                    } and (isinstance(value, (str, int, float, bool)) or value is None)
                },
            })
        return normalized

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
        return redact_public_data(response)

    def _runtime_state_response(
        self, record: Dict[str, Any], state: Dict[str, Any]
    ) -> Dict[str, Any]:
        context = state.get("context") or {}
        pending_human = self._with_ids(context.get("pending_human_tool"), record)
        pending_client = self._with_ids(context.get("pending_client_execution"), record)
        pending_tasks = self._with_ids_list(context.get("pending_tasks"), record)
        return {
            "run_id": record["run_id"],
            "session_id": record["session_id"],
            "final_message_id": record.get("final_message_id"),
            "status": str(state.get("status") or "failed"),
            "current_agent": state.get("current_agent"),
            "pending": pending_human or pending_client,
            "pending_human": pending_human,
            "pending_client_execution": pending_client,
            "pending_tasks": pending_tasks,
            "task_status": self._task_status_snapshot(record),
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

    def _stored_response(self, record: Dict[str, Any]) -> Dict[str, Any]:
        response = record.get("stored_response") or {}
        response.setdefault("run_id", record.get("run_id"))
        response.setdefault("session_id", record.get("session_id"))
        response.setdefault("final_message_id", record.get("final_message_id"))
        response.setdefault("task_status", self._task_status_snapshot(record))
        return response

    def _runtime_response(self, record: Dict[str, Any], runtime: Any) -> Dict[str, Any]:
        state = runtime.get_state()
        pending_human = self._with_ids(state.context.get("pending_human_tool"), record)
        pending_client = self._with_ids(state.context.get("pending_client_execution"), record)
        pending_tasks = self._with_ids_list(state.context.get("pending_tasks"), record)
        return {
            "run_id": record["run_id"],
            "session_id": record["session_id"],
            "final_message_id": record.get("final_message_id"),
            "status": state.status.value,
            "current_agent": state.current_agent,
            "pending": pending_human or pending_client,
            "pending_human": pending_human,
            "pending_client_execution": pending_client,
            "pending_tasks": pending_tasks,
            "task_status": self._task_status_snapshot(record),
            "state": self._public_state(state),
        }

    @staticmethod
    def _public_state(state) -> Dict[str, Any]:
        return {
            "status": state.status.value,
            "current_agent": state.current_agent,
            "iteration_count": state.iteration_count,
            "iteration_count_round": state.iteration_count_round,
            "max_iterations": state.max_iterations,
            "error_message": state.error_message,
            "has_final_result": state.final_result is not None,
        }

    @staticmethod
    def _with_ids_list(pendings, record):
        if not isinstance(pendings, list):
            return []
        return [
            AgentRunStoreMixin._with_ids(item, record)
            for item in pendings
            if isinstance(item, dict)
        ]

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
