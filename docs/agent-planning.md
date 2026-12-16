# Structured Agent Planning Contract

## Trust boundary

Planning output is untrusted model data. The Planner converts it into an AgentTaskDAG only after validating the full plan against server-owned limits, registered capabilities, task schemas, and dependency invariants. Model output cannot register an Agent, add a tool, choose a permission, or grant approval.

## Plan structure

A plan contains a bounded task array. Each task declares a unique task_id, description, agent_type, explicit dependency IDs, and output_schema. MCP and REST tasks additionally declare a registered tool_name and arguments. Optional scheduling fields are priority, timeout_seconds, retry_policy, and resource_tags.

Agent types map to existing runtime registrations: llm -> task_llm, rag -> task_rag, mcp -> task_mcp, rest -> task_figma. Tool capability metadata, permission, safety level, approval requirement, and input schema are resolved from the runtime's server-created capability registry, never accepted from the model. Client execution is allowed only for local machine actions and requires the corresponding registered client capability. Server capabilities cannot be redirected to client execution to bypass server-side permissions.

## Server policy

The runtime supplies allowed agent types and limits for task count, dependency count and depth, per-task and total timeout, total retry attempts, and repair attempts. Defaults are 12 tasks, 36 dependency edges, depth 8, 600 seconds per task, 1800 seconds total, 24 total attempts, and one bounded repair.

Local machine operations must declare client execution and pass the existing client capability check. MCP and REST tasks must resolve to an available registered capability with a permission binding. Actual tool permission and HITL approval remain enforced at execution time.

## Validation and recovery

The Planner validates required fields, supported task types, tool registration, input arguments against the registered input schema, output schema shape, dependency references, DAG acyclicity, and all server budgets. Invalid output receives at most one repair attempt; a second invalid plan fails closed. The accepted plan stores its run ID, plan ID, version, original goal reference, change reason, task records, and output schema metadata.

The first ready task is returned through the existing sequential Runtime path until the dependency-aware scheduler is introduced. The complete DAG is retained separately in current_plan and does not overwrite the Run final result.


## LLM request budget and model routing

Every Agent and the RAG generation path share one per-Run LLMCallBudget. It reserves prompt plus maximum output tokens before dispatch, enforces request/token/concurrency/timeout limits, and records model ID, token counts, duration, status, error type, and estimated cost without storing prompt or response text. The active model tokenizer is used when available; remote providers without a tokenizer use a conservative character-based estimate. Output limits are passed to the provider.

RuntimeFactory accepts a server-owned model registry and enforces a process-wide concurrency ceiling in addition to the per-Run concurrency limit. Planner model_id values are accepted only when present in the Run's server-generated allowed_model_ids. Without a model registry, only the default runtime model is allowed. Model clients are reused; tasks cannot create clients or name unregistered providers.

Cost caps are enforced only when the server supplies pricing for every selected model. If pricing is unavailable, token/request limits remain enforced and cost is reported as unknown. Provider timeouts and failures fail the current Agent call without an automatic unbounded retry; the existing Agent error/replanning path may recover within the remaining Run budget.
