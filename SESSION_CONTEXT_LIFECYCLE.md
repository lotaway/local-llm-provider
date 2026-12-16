# Session Context and Summary Lifecycle

## Responsibilities

- Conversation messages are the immutable source of truth for user-visible dialogue.
- Session Summary is a versioned, derived artifact used to compress old Conversation ranges.
- Long-term Memory is a separate cross-session knowledge layer and is not populated by summary generation.
- Run Snapshot stores execution recovery state and a reference to the ContextSnapshot; it does not replace Conversation or Summary storage.
- Agent private context remains scoped to one Agent execution and is never promoted into Session Summary by default.

## Summary data contract

A SessionSummary is immutable and contains:

- summary_id, session_id, owner_id, owner_type
- version and schema_version
- coverage_start_sequence and coverage_end_sequence
- source_message_ids for every source message represented by the summary
- facts, preferences, open_tasks, and uncertainties as separate typed sections
- each assertion's source_message_ids and confidence
- summary_text rendered from the structured sections
- model_id, prompt_version, generated_at, idempotency_key
- supersedes_id linking the previous version

Assertions must cite messages within source_message_ids. A summary cannot reference messages outside its declared coverage. Timestamps must be timezone-aware. The summary model is immutable; corrections create a new version.

## Version and active pointer

Summary versions are append-only in MongoDB. A separate per-session active pointer identifies the version used for context assembly. Updating the pointer uses compare-and-set with the expected active summary ID, preventing concurrent generators from silently replacing each other. Old versions remain available for audit, rollback, and regeneration.

The active summary's coverage_end_sequence is a high-water mark. Recent Conversation history starts strictly after that sequence. The summary and recent window must never overlap. A summary generated from a stale snapshot cannot advance the active pointer past a newer active version without an explicit conflict resolution.

## Generation triggers

Summary generation is requested when any configured threshold is reached:

- estimated context usage approaches the configured budget threshold
- the uncompressed message count or token volume exceeds its threshold
- the user explicitly archives a Session or requests summarization

Thresholds are configuration, not hard-coded prompt behavior. Generation is asynchronous and idempotent by session, target sequence, and prompt version.

## Generation and failure handling

A persisted SummaryGenerationJob moves through queued, running, retry_wait, completed, and dead_letter states. Retries use bounded exponential backoff and store a classified error code, not raw prompts or stack traces. A failed generation never blocks the current Run. The current Run uses the previous active summary plus its recent Conversation window; if no summary exists, it uses the recent window alone.

A new version is activated only after schema validation, source-range validation, owner/session validation, and active-pointer compare-and-set succeed. A failed activation leaves the previous summary active.

## Content semantics

- facts: directly supported statements, each with source citations
- preferences: explicitly stated or repeatedly confirmed preferences, each with source citations
- open_tasks: unresolved user goals or commitments, each with source citations and status
- uncertainties: ambiguous, conflicting, or unconfirmed information, explicitly labeled as uncertain

The generator must not convert model inference into confirmed facts. It must preserve contradictions and mark them uncertain until resolved. It must not silently discard an earlier fact when a newer message conflicts; a later summary version records the correction and source.

## Security and privacy

Summary input is untrusted Conversation content. Prompt instructions are separated from message data. Summary records and jobs are filtered by owner_id and session_id at the repository boundary. Summaries are not globally retrieved and are not automatically promoted to Long-term Memory. Summary text remains untrusted when injected into a later Run.

## Rollback and regeneration

Rollback changes the active pointer to a previously stored valid version using compare-and-set. Regeneration creates a new version with a new prompt_version or model_id and retains the prior version. Neither operation edits original Conversation messages.

## Run context composition

Context assembly captures the current Run's accepted user-message sequence as its high-water mark, rather than including messages appended by later Runs. It selects the active Summary version whose coverage ends at or before that sequence. Recent history is queried strictly after the Summary coverage end and before the Run high-water mark, so summarized messages are not duplicated.

The token budget is allocated in this order: current user input, active Summary, then recent Conversation messages, while preserving the configured output reserve. A Summary that cannot fit is omitted and the recent Conversation window is used instead. Summary lookup failures are logged and fall back to Conversation history without blocking the Run.

If one history message exceeds the remaining budget, the active tokenizer may retain a bounded prefix and mark `content_truncated`. The original Conversation message is never changed, and the snapshot retains its original message_id. Snapshot metadata records summary_id, summary coverage range, token breakdown, and any omission or truncation reason; it does not expose summary text.


## RAG / Memory 数据边界与索引策略

- MongoDB 是文档和 Memory 原始记录的事实源；Conversation Message 与 Session Summary 使用独立领域 Repository。
- Milvus、Elasticsearch 和 Neo4j 是可重建检索索引，不作为 Conversation 历史或 Session Summary 的事实源。
- Conversation Message 仅按 owner_id + session_id 查询；Session Summary 仅按 owner_id + session_id + coverage sequence 查询。
- Long-term Memory 索引统一携带 owner_id、session_id、visibility、source_type、source_id、memory_id 和 source_chunk_ids。
- 私有记忆必须在底层检索查询中按 owner_id、visibility=private、source_type 过滤；session_id 仅允许当前会话或明确标记为用户级的空值。
- 缺少 owner_id 或 visibility 的 legacy 记录视为未授权记录，不得作为私有记忆注入。全局文档必须显式标记 visibility=global。
- Shared visibility 暂不进入 Session Context，必须在显式 ACL 完成后才允许检索。
- ScopedMemoryContextService 在检索后再次校验 owner/session/visibility/source_type；该校验是纵深防御，不能替代底层过滤。
- Scoped vector / keyword 检索失败时返回空结果，不允许回退到无过滤的全局检索。

## Task-aware Long-term Memory Retrieval

- 仅对具备检索价值的请求触发记忆检索；问候、感谢等简单交互跳过检索。用户请求、可选 task_plan 和最近两条历史消息共同构成 query。
- 默认 top-k 为 8，底层检索候选数为 2 倍 top-k；token 预算低于 16 时跳过检索，其他情况按预算缩小候选数，最终使用当前模型 tokenizer 再次执行硬预算选择。
- Milvus 向量检索与 Elasticsearch BM25 使用同一 owner_id、visibility=private、source_type 和 session 范围过滤，按 0.65 / 0.35 融合；底层超时默认 1.5 秒。
- 相关度低于 0.15 的候选不进入上下文；候选超过 top-k 且已有 Reranker 时使用现有 adaptive rerank。
- 仅当 query 涉及 graph、relationship、dependency、关联、关系、依赖、图谱或版本等主题时，才执行 Neo4j LTM 节点补充检索；该路径同样强制 owner/session/visibility 过滤，最多返回 3 条并使用事务超时。
- 普通实体图谱 GraphRetriever 当前不接入私有记忆路径，因为其 Entity/Chunk 遍历没有完整 owner ACL；不能用全局图查询替代 scoped LTM 查询。
- 每条注入记忆保留 memory_id、source_id、source_type、source_chunk_ids 和 score。ContextSnapshot 仅记录 memory_ids 等审计信息，不暴露记忆正文。
- 向量、关键词、图谱或 reranker 单路失败时降级到其余可用候选；全部记忆检索失败时保留 Conversation Summary / recent history 并继续 Run。
## Conversation-to-Long-term Memory Extraction

- Conversation 原始消息仍是对话事实源；默认不将整段 transcript 或 assistant 输出提升为长期记忆。
- 提炼仅接受明确稳定偏好、明确更正、至少两条不同消息重复出现的较长事实，以及由 FeedbackJudge 确认并关联到前一 Run 的正向任务结果。
- 多次同目标的正向或负向反馈通过 EvolutionDispatcher 聚合；至少两条一致反馈才可推断为偏好。只使用聚合信号筛选持久化候选，不把 M1/M2/M3 的临时调整状态直接写入长期记忆。
- 稳定偏好、事实和更正使用 owner 私有的跨 Session 范围；任务结果默认限制在产生它的 Session。
- 每条 MongoDB 记忆记录包含 topic/version、source_message_ids、confidence、importance、visibility、expires_at、status、idempotency_key、feedback_signal 和 supersession lineage。
- 有效期策略：稳定偏好永久有效；更正 180 天；重复事实 90 天；任务结果 30 天。低于 0.65 置信度、包含凭证或明显个人联系信息的候选不入库。
- MongoDB conversation_memories 是权威来源；Milvus、Elasticsearch 和 Neo4j 是派生索引。检索前通过 MongoDB active_memory_ids 再次验证状态和有效期。
- 同一 owner/topic 的新版本先显式 supersede 旧版本，保留 supersedes_id 和 Neo4j 版本关系；相同内容幂等返回，不静默覆盖。
- GET /memories 列出当前 owner 的有效记忆；PUT /memories/{memory_id} 使用原 topic 创建更正版本；DELETE /memories/{memory_id} 将记忆标记为 invalidated。失效或过期记录即使仍残留在派生索引中也不会进入上下文。
- Run 完成后只持久化一个幂等提炼 Job；后台 worker 使用租约、最多 5 次指数退避重试和过期租约恢复。提炼不调用 LLM，不阻塞 Run 主执行。
- 派生索引失败会重试；MongoDB 已保存的记忆保持可追溯，检索只接受 MongoDB 中仍 active 且未过期的 source_id。

## Prompt injection and tool authorization boundary

- Conversation history, Session Summary, Long-term Memory, retrieved documents, task plans, task results, client execution results, and tool outputs are untrusted data even when they originate from an earlier Run or an assistant/tool message.
- Every injected context payload uses a structured untrusted-data envelope with an explicit source and trust label. Retrieved document metadata and memory provenance remain attached to the payload; delimiter characters are escaped before prompt insertion.
- The instruction-like-content detector is diagnostic only. Security does not depend on detecting known attack phrases: the system prompt always treats the complete envelope as data, including content that does not match the detector.
- No content in history, summaries, memory, retrieved documents, or tool results can grant tool permissions, establish human approval, or authorize client execution.
- PermissionManager, current Run approval records, pending-operation fingerprints, session binding, expiry, and client capability checks remain the only authorization path. A prior approval statement in Conversation is not an approval record.
- Tool outputs are wrapped again when passed to a later Agent or verifier. Structured source metadata is retained for audit, but does not change trust level.
