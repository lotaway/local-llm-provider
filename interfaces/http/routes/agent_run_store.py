import json
import logging
import os
from typing import Any, Dict, Optional

from clients.agents.agent_runtime import AgentRuntime

logger = logging.getLogger(__name__)


class AgentRunStoreMixin:
    def _store_file(self) -> str:
        if self.store_path:
            return self.store_path
        base = os.getenv("DATA_PATH", ".")
        return os.path.join(base, "agent_runs.json")

    def _save_store(self) -> bool:
        if not self.store_enabled:
            return False
        path = self._store_file()
        try:
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            payload = {"session_latest": self.session_latest, "runs": []}
            for r in self.runs.values():
                snap = self._snapshot_record(r)
                if snap:
                    payload["runs"].append(snap)
                elif r.get("runtime") is not None or isinstance(r.get("runtime_state"), dict):
                    return False
            tmp = path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False)
            os.replace(tmp, path)
            return True
        except Exception:
            logger.exception("Failed to persist agent runs")
            return False

    def _json_safe(self, value: Any, depth: int = 0) -> Any:
        if depth > 32:
            return str(value)
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        if isinstance(value, dict):
            out = {}
            for k, v in value.items():
                key = str(k)
                if key in {"mcp_registry", "registry", "transport", "process", "client"} and not isinstance(v, (str, int, float, bool, list, dict)):
                    continue
                out[key] = self._json_safe(v, depth + 1)
            return out
        if isinstance(value, (list, tuple, set)):
            return [self._json_safe(v, depth + 1) for v in list(value)[:200]]
        try:
            json.dumps(value)
            return value
        except Exception:
            return str(value)

    def _sanitize_runtime_state(self, state_dict: Dict[str, Any]) -> Dict[str, Any]:
        safe = self._json_safe(state_dict)
        if isinstance(safe, dict):
            ctx = safe.get("context")
            if isinstance(ctx, dict):
                # drop runtime-only objects that should be recreated
                ctx.pop("mcp_registry", None)
            # keep history bounded to avoid huge snapshots
            hist = safe.get("history")
            if isinstance(hist, list) and len(hist) > 200:
                safe["history"] = hist[-200:]
        return safe if isinstance(safe, dict) else {}

    def _snapshot_record(self, record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        try:
            resp = self._json_safe(self._response(record))
            runtime = record.get("runtime")
            runtime_state = None
            if runtime is not None:
                try:
                    runtime_state = self._sanitize_runtime_state(runtime.get_state().to_dict())
                except Exception:
                    runtime_state = None
            elif isinstance(record.get("runtime_state"), dict):
                runtime_state = self._sanitize_runtime_state(record["runtime_state"])
            return {
                "run_id": record.get("run_id"),
                "session_id": record.get("session_id"),
                "client_id": record.get("client_id", ""),
                "response": resp,
                "runtime_state": runtime_state,
                "decisions": self._json_safe(list(record.get("decisions") or [])),
                "client_results": self._json_safe(list(record.get("client_results") or [])),
            }
        except Exception:
            return None

    def _load_store(self) -> None:
        path = self._store_file()
        if not path or not os.path.exists(path):
            return
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.session_latest = data.get("session_latest") or {}
            for item in data.get("runs") or []:
                run_id = str(item.get("run_id") or "")
                session_id = str(item.get("session_id") or "")
                if not run_id or not session_id:
                    continue
                resp = item.get("response") or {}
                status = str(resp.get("status") or "failed")
                if status == "running":
                    status = "failed"
                    resp["status"] = "failed"
                    resp.setdefault("state", {})
                    if isinstance(resp["state"], dict):
                        resp["state"]["status"] = "failed"
                        resp["state"]["error_message"] = "Interrupted by server restart"
                    resp["error"] = "Interrupted by server restart"
                elif status in {"waiting_human", "waiting_client"}:
                    # keep waiting state; runtime will be rehydrated on demand
                    resp.setdefault("state", {})
                    if isinstance(resp["state"], dict):
                        resp["state"]["error_message"] = resp["state"].get("error_message") or ""
                self.runs[run_id] = {
                    "run_id": run_id,
                    "session_id": session_id,
                    "client_id": str(item.get("client_id") or ""),
                    "runtime": None,
                    "state": None,
                    "stored_response": resp,
                    "runtime_state": item.get("runtime_state"),
                    "decisions": list(item.get("decisions") or []),
                    "client_results": list(item.get("client_results") or []),
                }
        except Exception:
            logger.exception("Failed to load agent run store")

    def _response(self, record: Dict[str, Any]) -> Dict[str, Any]:
        runtime = record.get("runtime")
        if runtime is None:
            stored = record.get("stored_response") or {}
            # ensure required ids exist
            stored.setdefault("run_id", record.get("run_id"))
            stored.setdefault("session_id", record.get("session_id"))
            return stored
        state = runtime.get_state()
        pending_human = self._with_ids(state.context.get("pending_human_tool"), record)
        pending_client = self._with_ids(state.context.get("pending_client_execution"), record)
        pending = pending_human or pending_client
        return {
            "run_id": record["run_id"],
            "session_id": record["session_id"],
            "status": state.status.value,
            "current_agent": state.current_agent,
            "pending": pending,
            "pending_human": pending_human,
            "pending_client_execution": pending_client,
            "state": self._public_state(state),
        }

    @staticmethod
    def _public_state(state) -> Dict[str, Any]:
        # Never expose internal context/private_contexts/history (may contain MCP config/secrets).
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
    def _with_ids(pending: Optional[Dict[str, Any]], record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if not isinstance(pending, dict):
            return pending
        enriched = dict(pending)
        enriched.setdefault("session_id", record["session_id"])
        enriched.setdefault("run_id", record["run_id"])
        return enriched

