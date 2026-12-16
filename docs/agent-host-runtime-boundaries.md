# Agent Host and Runtime Responsibilities

## Agent Host

AgentRunManager is the current Agent Host composition point. It owns authenticated Session resolution, Run acceptance and idempotency, owner/client authorization, active Run coordination, RuntimeState persistence and rehydration, Pending decisions, Client Execution callbacks, terminal cleanup, and the HTTP-facing response contract. Its storage and lifecycle methods are host concerns and must not move into AgentRuntime.

The HTTP route functions parse and validate request models, obtain the authenticated client identity, and delegate to the AgentHost contract. They must not instantiate Agents, invoke Agent.execute directly, construct task DAGs, or implement orchestration state transitions.

## RuntimeFactory

RuntimeFactory is a composition root for one new Run. It creates the AgentRuntime and registers the current Agent implementations, active LLM clients/model allowlist, RAG, Skill metadata, MCP/REST tool adapters, permission policy, task observability, and runtime environment. It does not resolve Session ownership, accept Runs, persist Conversation messages, persist Run snapshots, or process HTTP requests.

Registries already present in the project remain the extension points. Adding a second plugin registry or a parallel tool execution framework is prohibited.

## AgentRuntime

AgentRuntime owns one Run's execution loop, state transitions, current Agent, per-Run context, pending legacy sequential execution, and cleanup of resources created for that Run. It receives SessionContextService and other application dependencies through construction/injection. It does not own Conversation Repository or Summary Repository implementations and must not be reused across Runs.

Only explicitly versioned, validated runtime environment configuration may be restored. Agent instances, Skill instances, MCP transports, clients, process handles, approvals, and task-private state are reconstructed or discarded rather than restored from a JSON snapshot.

## Planner and Orchestrator

Planner validates a structured AgentTaskDAG against server capabilities and policy. TaskDAGScheduler executes dependency-ready tasks, applies bounded concurrency, pending-task suspension, cancellation, retries, and result collection. The Orchestrator decides whether to plan, execute, resume, replan, aggregate, verify, and finalize. These decisions belong in application/runtime services, not HTTP routes.

## Dependency direction

The intended flow is HTTP Route -> Agent Host -> RuntimeFactory -> AgentRuntime -> Agent/LLM/Skill/MCP/RAG. RuntimeFactory and AgentRuntime must not import HTTP route modules. AgentRuntime may depend on application ports/services, but not concrete Conversation repositories. The Agent Host is the only layer coordinating Session/Run persistence and API lifecycle.
