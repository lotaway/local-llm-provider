# Legacy Single-Agent Run recovery (retired)

This document describes the historical `SingleAgentRunRecovery` implementation. It is not part of the current RuntimeFactory or AgentRuntime execution path.

## Current behavior

Every new Run enters the mandatory main-Agent orchestration lifecycle. Child work is represented as DAG Tasks and uses the shared Run/DAG checkpoint, Task execution leases, Pending registry, TaskResult snapshots, Run budgets and absolute deadline.

Host takeover accepts compatible orchestration snapshots only. A legacy snapshot containing `single_agent_resume` or a legacy Single-Agent Pending continuation is not converted into an orchestration Run and must fail closed. It must never resume through the former sequential Agent loop.

## Historical implementation

The previous implementation stored a deterministic Agent-step ID, continuation input, budget usage and absolute deadline. It used a separate `SingleAgentRunRecovery` service and per-step checkpoint protocol. That protocol has been removed from RuntimeFactory assembly and AgentRuntime execution.

The source file and historical tests may remain temporarily as migration references. They must not be reintroduced into the active Run lifecycle. Current recovery requirements are defined in [Main Agent + Child Agent Architecture](multi-agent-orchestration.md), especially its recovery and cancellation section.
