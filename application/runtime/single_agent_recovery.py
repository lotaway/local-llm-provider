from __future__ import annotations

import asyncio
import uuid
from typing import Any, Mapping

from clients.agents.agent_base import AgentResult, AgentStatus
from clients.agents.operation_fingerprint import arguments_fingerprint


class SingleAgentRunRecovery:
    def __init__(self, store, worker_id: str, lease_seconds: int = 30):
        if not worker_id or not worker_id.strip():
            raise ValueError("worker_id is required")
        if isinstance(lease_seconds, bool) or not isinstance(lease_seconds, int) or not 5 <= lease_seconds <= 3600:
            raise ValueError("lease_seconds must be between 5 and 3600")
        self.store = store
        self.worker_id = worker_id.strip()
        self.lease_seconds = lease_seconds

    async def execute(
        self,
        run_id: str,
        task_id: str,
        owner_epoch: int,
        agent,
        input_data: Any,
        context: dict[str, Any],
        private_context: Mapping[str, Any] | None,
        stream_callback=None,
    ) -> AgentResult:
        fingerprint = self._fingerprint(agent, run_id, task_id, input_data)
        record = await asyncio.to_thread(self.store.get, run_id, task_id)
        if record and record.get("status") == "completed":
            return await self._restore_completed(agent, record, fingerprint, input_data, context, stream_callback)
        if record and record.get("status") == "uncertain":
            checkpoint = record.get("checkpoint") or {}
            if not self._is_uncertain_write(checkpoint):
                raise RuntimeError("single-agent uncertain lease has no reconcilable write checkpoint")
            return self._uncertain_result(
                agent,
                run_id,
                task_id,
                int(record.get("run_owner_epoch") or owner_epoch),
                int(record.get("epoch") or 0),
                input_data,
                checkpoint,
            )
        lease = await asyncio.to_thread(
            self.store.claim,
            run_id,
            task_id,
            self.worker_id,
            self.lease_seconds,
            owner_epoch=owner_epoch,
        )
        if lease is None:
            raise RuntimeError("single-agent task lease is unavailable")
        checkpoint = lease.checkpoint or {}
        if isinstance(checkpoint, Mapping) and checkpoint.get("phase") in {
            "tool_execution_started",
            "tool_execution_completed",
            "reconciled_retry",
        }:
            self._validate_tool_checkpoint(agent, checkpoint, input_data)
        if self._is_uncertain_write(checkpoint):
            await asyncio.to_thread(self.store.release, lease, "uncertain", "single_agent_write_outcome_unknown")
            return self._uncertain_result(agent, run_id, task_id, owner_epoch, lease.epoch, input_data, checkpoint)
        previous_identity = {
            key: context.get(key)
            for key in ("task_id", "task_execution_epoch", "run_owner_epoch", "agent_fencing")
        }
        context.update({
            "task_id": task_id,
            "task_execution_epoch": lease.epoch,
            "run_owner_epoch": owner_epoch,
            "agent_fencing": {
                "run_id": run_id,
                "task_id": task_id,
                "worker_id": self.worker_id,
                "epoch": lease.epoch,
                "run_owner_epoch": owner_epoch,
            },
        })
        private = dict(private_context or {})
        if checkpoint:
            private["_agent_task_resume_checkpoint"] = checkpoint
        version = lease.checkpoint_version
        async def save_checkpoint(value):
            nonlocal version
            next_version = await asyncio.to_thread(
                self.store.save_checkpoint,
                lease,
                value,
                version,
            )
            if next_version is None:
                raise RuntimeError("single-agent checkpoint lease was lost")
            version = next_version
        try:
            if not checkpoint:
                await save_checkpoint({
                    "phase": "agent_execution_started",
                    "effect": "read",
                    "agent_name": agent.name,
                    "input_fingerprint": fingerprint,
                })
        except Exception:
            self._restore_identity(context, previous_identity)
            await self._release_interrupted(lease, version)
            raise
        private["_agent_task_checkpoint"] = save_checkpoint
        lost = asyncio.Event()
        renewal = asyncio.create_task(self._renew(lease, lost))
        execution = asyncio.create_task(agent.execute(input_data, context, private, stream_callback))
        lost_waiter = asyncio.create_task(lost.wait())
        try:
            done, _ = await asyncio.wait(
                {execution, lost_waiter},
                return_when=asyncio.FIRST_COMPLETED,
            )
            if lost_waiter in done and lost.is_set():
                execution.cancel()
                await asyncio.gather(execution, return_exceptions=True)
                raise RuntimeError("single-agent task lease was lost during execution")
            result = await execution
            await self._finish(lease, agent.name, result, fingerprint, save_checkpoint)
            return result
        except asyncio.CancelledError:
            await self._release_interrupted(lease, version)
            raise
        except Exception:
            await self._release_interrupted(lease, version)
            raise
        finally:
            renewal.cancel()
            lost_waiter.cancel()
            await asyncio.gather(renewal, lost_waiter, return_exceptions=True)
            self._restore_identity(context, previous_identity)

    async def _restore_completed(self, agent, record, fingerprint, input_data, context, stream_callback):
        checkpoint = record.get("checkpoint")
        if not isinstance(checkpoint, Mapping):
            raise RuntimeError("completed single-agent lease has no checkpoint")
        if checkpoint.get("phase") == "single_agent_result_completed":
            if checkpoint.get("agent_name") != agent.name or checkpoint.get("input_fingerprint") != fingerprint:
                raise RuntimeError("completed single-agent checkpoint identity mismatch")
            return AgentResult(
                AgentStatus(checkpoint.get("status", "success")),
                checkpoint.get("result_data"),
                str(checkpoint.get("message") or "Agent result restored from checkpoint"),
                metadata=dict(checkpoint.get("metadata") or {}),
                next_agent=checkpoint.get("next_agent"),
            )
        if checkpoint.get("phase") == "tool_execution_completed":
            self._validate_tool_checkpoint(agent, checkpoint, input_data)
            return AgentResult(
                AgentStatus.SUCCESS,
                checkpoint.get("observation"),
                "Tool result restored from checkpoint",
                metadata={
                    "side_effect_state": checkpoint.get("side_effect_state", "none"),
                    "quality_score": checkpoint.get("quality_score", 1.0),
                },
                next_agent="verification",
            )
        previous_identity = {
            key: context.get(key)
            for key in ("task_id", "task_execution_epoch", "run_owner_epoch", "agent_fencing")
        }
        context.update({
            "task_id": record.get("task_id"),
            "task_execution_epoch": record.get("epoch"),
            "run_owner_epoch": record.get("run_owner_epoch"),
            "agent_fencing": {
                "run_id": record.get("run_id"),
                "task_id": record.get("task_id"),
                "worker_id": record.get("worker_id"),
                "epoch": record.get("epoch"),
                "run_owner_epoch": record.get("run_owner_epoch"),
            },
        })
        private = {"_agent_task_resume_checkpoint": dict(checkpoint)}
        try:
            result = await agent.execute(input_data, context, private, stream_callback)
        finally:
            self._restore_identity(context, previous_identity)
        if result.status not in {AgentStatus.SUCCESS, AgentStatus.CONTINUE, AgentStatus.COMPLETE}:
            raise RuntimeError("completed single-agent tool checkpoint did not restore successfully")
        return result

    async def _finish(self, lease, agent_name, result, fingerprint, save_checkpoint):
        if result.status in {AgentStatus.SUCCESS, AgentStatus.CONTINUE, AgentStatus.COMPLETE}:
            current = await asyncio.to_thread(self.store.get, lease.run_id, lease.task_id)
            checkpoint = current.get("checkpoint") if isinstance(current, Mapping) else None
            if not isinstance(checkpoint, Mapping) or checkpoint.get("phase") not in {
                "agent_result_completed",
                "tool_execution_completed",
            }:
                await save_checkpoint({
                    "phase": "single_agent_result_completed",
                    "agent_checkpoint_schema_version": 1,
                    "effect": "read",
                    "agent_name": agent_name,
                    "input_fingerprint": fingerprint,
                    "status": result.status.value,
                    "result_data": result.data,
                    "message": result.message,
                    "metadata": result.metadata or {},
                    "next_agent": result.next_agent,
                })
            result_ref = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{lease.run_id}:{lease.task_id}:{lease.epoch}"))
            if not await asyncio.to_thread(self.store.complete, lease, result_ref):
                raise RuntimeError("single-agent task completion lost its lease")
            return
        if result.status in {AgentStatus.NEEDS_HUMAN, AgentStatus.NEEDS_CLIENT_EXECUTION}:
            result.metadata.update({
                "single_agent_task_id": lease.task_id,
                "single_agent_task_epoch": lease.epoch,
                "single_agent_run_owner_epoch": lease.run_owner_epoch,
            })
        status = "waiting" if result.status in {AgentStatus.NEEDS_HUMAN, AgentStatus.NEEDS_CLIENT_EXECUTION} else "failed"
        if not await asyncio.to_thread(self.store.release, lease, status, result.message or result.status.value):
            raise RuntimeError("single-agent task release lost its lease")

    async def _release_interrupted(self, lease, version):
        record = await asyncio.to_thread(self.store.get, lease.run_id, lease.task_id)
        checkpoint = record.get("checkpoint") if isinstance(record, Mapping) else None
        status = "uncertain" if self._is_uncertain_write(checkpoint) else "available"
        await asyncio.to_thread(self.store.release, lease, status, "single_agent_execution_interrupted")

    async def _renew(self, lease, lost):
        interval = max(1.0, self.lease_seconds / 3)
        while True:
            await asyncio.sleep(interval)
            if not await asyncio.to_thread(self.store.renew, lease):
                lost.set()
                return

    def _uncertain_result(self, agent, run_id, task_id, owner_epoch, task_epoch, input_data, checkpoint):
        task = input_data if isinstance(input_data, Mapping) else {}
        arguments = task.get("arguments") or {}
        payload = {
            "kind": "write_outcome_confirmation",
            "action": "write_outcome_confirmation",
            "tool": checkpoint.get("tool_name") or task.get("tool_name") or "",
            "task": task.get("description") or task.get("task") or "",
            "arguments": arguments,
            "effect": checkpoint.get("effect"),
            "provider": checkpoint.get("provider") or "",
            "transport": checkpoint.get("transport") or "",
            "operation": checkpoint.get("operation") or {},
            "operation_id": checkpoint.get("operation_id") or "",
            "request_correlation_id": checkpoint.get("operation_id") or "",
            "tool_schema_version": checkpoint.get("tool_schema_version") or "1",
            "tool_identity_fingerprint": checkpoint.get("tool_identity_fingerprint") or "",
            "arguments_fingerprint": checkpoint.get("arguments_fingerprint") or arguments_fingerprint(arguments),
            "run_id": run_id,
            "task_id": task_id,
            "task_execution_epoch": task_epoch,
            "run_owner_epoch": owner_epoch,
            "agent": agent.name,
            "agent_name": agent.name,
            "recovery_checkpoint": True,
            "tool_identity_schema_version": 1,
            "expires_at": __import__("time").time() + 600,
        }
        return AgentResult(
            AgentStatus.NEEDS_HUMAN,
            payload,
            "Single-agent write outcome requires reconciliation",
            next_agent="planning",
        )

    @staticmethod
    def _validate_tool_checkpoint(agent, checkpoint, input_data):
        from domain.runtime.recovery_schema import migrate_tool_checkpoint

        normalized = migrate_tool_checkpoint(checkpoint)
        if normalized.get("phase") == "reconciled_retry" and (
            normalized.get("tool_checkpoint_schema_version") != 1
            or normalized.get("tool_identity_schema_version") != 1
            or not isinstance(normalized.get("operation_id"), str)
            or not normalized.get("operation_id")
        ):
            raise RuntimeError("single-agent retry checkpoint schema is unsupported")
        tool_name = str(normalized.get("tool_name") or "")
        tool = getattr(agent, "tools", {}).get(tool_name)
        identity_builder = getattr(agent, "_tool_identity_fingerprint", None)
        if not isinstance(tool, dict) or not callable(identity_builder):
            raise RuntimeError("single-agent recovery tool is no longer registered")
        task = input_data if isinstance(input_data, Mapping) else {}
        arguments = task.get("arguments") if isinstance(task.get("arguments"), Mapping) else {
            "description": str(task.get("description") or "")
        }
        expected = {
            "effect": str(tool.get("effect") or "unknown"),
            "provider": str(tool.get("provider") or ""),
            "transport": str(tool.get("transport") or "callable"),
            "tool_schema_version": str(tool.get("schema_version") or "1"),
            "tool_identity_fingerprint": identity_builder(tool),
            "arguments_fingerprint": arguments_fingerprint(arguments),
        }
        if any(normalized.get(key) != value for key, value in expected.items()):
            raise RuntimeError("single-agent recovery tool identity changed")

    @staticmethod
    def _restore_identity(context, previous):
        for key, value in previous.items():
            if value is None:
                context.pop(key, None)
            else:
                context[key] = value

    @staticmethod
    def _is_uncertain_write(checkpoint):
        return (
            isinstance(checkpoint, Mapping)
            and checkpoint.get("phase") == "tool_execution_started"
            and checkpoint.get("effect") in {"non_idempotent_write", "unknown"}
        )

    @staticmethod
    def _fingerprint(agent, run_id, task_id, input_data):
        return agent._agent_checkpoint_fingerprint({
            "run_id": run_id,
            "task_id": task_id,
            "agent_name": agent.name,
            "input": input_data,
        })
