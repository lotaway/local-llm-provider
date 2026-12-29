# Agent Session Domain Contract

## 1. Purpose

This document defines the persistent domain boundaries and lifecycle invariants for Sessions, Conversations, Runs, Agent Tasks, and Long-term Memory.

## 2. Domain Boundaries

A Session is the durable user interaction scope. A Conversation stores the ordered message history within a Session. A Run is one execution attempt initiated within a Session. Agent Tasks are units of work scheduled by the main Agent during a Run. Long-term Memory stores selected durable knowledge independently of transient execution state.

## 3. Core Entities

### 3.1 Session

A Session is the durable container for a user's ongoing interaction. It owns conversation history and provides the concurrency boundary for Runs. Session identity and ownership must be validated on every operation.

### 3.2 Conversation

A Conversation is an ordered sequence of user, assistant, and tool messages associated with a Session. Message history is durable source data and must not be confused with the bounded prompt context assembled for a model request.

### 3.3 Run

A Run is a single execution lifecycle within a Session. It has a unique Run ID, an immutable owner and Session association, a deadline, status, and recoverable execution snapshot. A Run may schedule multiple Agent Tasks under one main Agent orchestration path.

### 3.4 Agent Task

An Agent Task is a bounded unit of work within a Run. Tasks have unique IDs, an assigned capability/agent, dependencies, execution policy, status, timestamps, retry policy, and recoverable checkpoints. The main Agent owns planning, scheduling, result aggregation, and final response decisions.

### 3.5 Long-term Memory

Long-term Memory is durable knowledge selected for reuse across Runs. Memory records have provenance, ownership, lifecycle metadata, and retrieval controls. Conversation messages are not automatically promoted to Long-term Memory.

## 4. Identity and Ownership

Session, Conversation, Run, and Agent Task identifiers are distinct. Every Run belongs to exactly one Session. Every Agent Task belongs to exactly one Run. Cross-owner or cross-Session references must fail closed.

## 5. Persistence

Conversation messages, Run state, task state, and Long-term Memory use their respective persistence contracts. Runtime-only objects, credentials, authorization tokens, and provider clients must not be serialized into public snapshots. Recovery snapshots must be versioned and validated before restoration.

## 6. Run and Task Execution

A main Agent orchestrates a Run and may delegate independent or long-running work to child Agent Tasks. Task concurrency is bounded by server-side policy and resource capacity. A child task cannot independently finalize the Run. The main Agent aggregates task results and determines completion.

## 7. State Machine Contract

### 7.1 Session states

A Session may be active, archived, or deleted according to the Session lifecycle. Archived and deleted Sessions cannot accept new Runs. Deletion must clean up or detach dependent data according to the configured retention policy.

### 7.2 Run states

A Run transitions through queued, running, waiting, and terminal states. Terminal states are immutable. Cancellation and failure must preserve the final side-effect disposition and durable recovery evidence.

### 7.3 Session concurrency invariant

A Session must not have more than one active Run unless an explicit server-side concurrency policy provides isolated execution semantics. Concurrent Run creation must be serialized or rejected.

## 8. Recovery and Idempotency

Recovery validates schema versions, Run and Session identity, task ownership, lease epochs, tool identity, argument fingerprints, and pending-operation identity. Unknown or unverifiable write outcomes must fail closed and must not be replayed automatically. Read-only operations may be replayed only after validating their recovery identity.

## 9. Authorization and Side Effects

Authorization is evaluated at execution time and must be revalidated after suspension or recovery. Approval is bound to the exact tool identity, arguments, provider, operation, and Run/Task identity. Write operations require atomic provider fencing where supported. Uncertain side effects require authoritative reconciliation or explicit operator handling.

## 10. Context and Memory

Runtime context is assembled from authorized Session history, summaries, retrieved memories, and the current request. Context snapshots are immutable inputs to a task execution attempt and carry their provenance and policy version.

## 11. Context Assembly Contract

Context assembly produces a bounded, versioned snapshot without mutating source Conversation history. The snapshot records context_snapshot_id, policy_version, token accounting, source message references, and relevant memory references. Retrieval and summary failures follow explicit degradation policy; they must not silently corrupt or delete source history.

## 12. Conversation History and Prompt Context

Conversation History is the durable record of messages. Prompt Context is a bounded, derived view assembled for a particular model request. Truncating Prompt Context never deletes or modifies Conversation History. Conversation messages are not automatically promoted to Long-term Memory.
