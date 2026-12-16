# Agent Task Context Isolation

## Shared Run context

TaskContextFactory creates one immutable shared context per Run. It contains the accepted Run identity, original goal, conversation history, Session Summary, relevant memories, ContextSnapshot metadata, and server-created capability/runtime metadata. Nested mappings are read-only and lists are frozen to tuples. Every task in the Run references the same shared context object, so the conversation and memory snapshot cannot drift between concurrent tasks.

## Task-local state

Each AgentTask receives a new TaskExecutionContext with:
- task_context: a fresh mutable dictionary containing task input and task-local scratch state
- private_context: a fresh copy of the registered Agent's initial private context
- shared_context: the immutable Run context

agent_context() creates a separate top-level dictionary for the Agent and attaches shared values without copying or exposing shared mutable dictionaries. Mutations to task-local state cannot affect sibling tasks.

Permission grants, operation approvals, pending human/client decisions, and authorization state are excluded from task contexts. The task execution path must consult the current Run's permission and HITL services; no task inherits another task's approval record.

## Result boundary

TaskResult is an immutable, task-scoped record containing run/task/agent identity, status, result_ref or error_code, retry count, timestamps, and metadata. It does not overwrite RuntimeState.final_result, Conversation messages, or another task's output. The orchestrator is the only component allowed to aggregate results or decide what becomes the Run final answer.
