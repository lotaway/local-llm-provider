# TODO — 未完成任务列表

## 主 Agent + 子 Agent 唯一执行架构（P0，当前最高优先级）

> 架构约束：每个 Run 都由主 Agent 统一负责理解目标、规划、调度、监督、结果验证和最终答复。系统不存在可切换的 Single-Agent / Multi-Agent 两套执行路径，也不允许通过配置或请求参数关闭主 Agent 编排。简单请求由主 Agent 直接完成；当任务包含编译、构建、测试、代码/文档解析、批量处理、长时间检索或其他耗时且需要等待结果的工作时，主 Agent 必须自动拆分并委派给一个或多个子 Agent。委派后子 Agent 在后台执行；主 Agent 在同一 Run 中异步等待、处理 Pending，并在结果就绪后恢复和消费结果。子 Agent 不创建独立 Session/顶层 Run，最终结果由主 Agent 统一验证和提交。

### 开发任务（按顺序执行，全部完成后再执行测试验收）

- [x] **AGMAIN-001** 将 AgentRuntime 收敛为唯一主 Agent 编排入口（`clients/agents/agent_runtime.py`、`application/orchestration/orchestrator.py`、`clients/agents/runtime_factory.py`）
  - 每个 Run 从统一入口进入主 Agent 决策流程，不再通过 orchestration enabled 开关选择执行架构。
  - 移除 request policy 的 single_agent 模式和由其关闭 Orchestrator 的逻辑。
  - 不允许因配置缺失、Planner 暂时不可用或计划未达到并行阈值而静默回到旧 Agent loop；缺少 Orchestrator、规划失败、无效计划均明确失败。
  - 保留主 Agent 对简单问题直接回答、澄清和无需委派任务的能力；这属于同一主 Agent 生命周期，不是 Single-Agent 执行分支。
- [x] **AGMAIN-002** 建立耗时任务自动识别与委派策略（`clients/agents/planning_agent.py`、`clients/agents/plan_validator.py`、`schemas/capability.py`、`utils/mcp_loader.py`、`clients/agents/runtime_factory.py`、`application/orchestration/planning.py`）
  - Planner 必须识别编译、构建、测试、静态分析、代码/文档解析、批量转换、长时间检索及其他可判定为耗时的操作。
  - 结合工具/Skill/MCP 的 metadata（执行类型、预估耗时、是否阻塞、是否有副作用、输入输出 schema）识别需要委派的工作，不能只依赖用户显式要求“使用子 Agent”。
  - 对可独立执行的任务自动创建并行子任务；存在前后依赖时建立 DAG。
  - 简单、短时、不可拆分的工作由主 Agent 直接完成；不得为了形式上的多 Agent 而创建空任务。
  - Planner 输出无法确定是否耗时时，采用明确的保守策略，并记录 decision_reason。已增加单个长任务委派决策、执行意图检查和 MCP/REST/Skill/Client 执行元数据（execution_mode/requires_wait/estimated_duration_seconds）；编译/构建/测试等必须绑定真实执行工具或授权 Client shell，不能由 LLM-only Task 冒充执行；真实模型判断准确性归后续测试验收。
- [x] **AGMAIN-003** 建立子 Agent 异步并行执行与 Run 等待/恢复机制（`interfaces/http/routes/agent_run_acceptance.py`、`interfaces/http/routes/agent_routes.py`、`application/runtime/task_dag_scheduler.py`、`application/runtime/task_observability.py`）
  - 子 Agent 任务提交后立即返回可跟踪的 Task 状态，不让主 Agent 的执行协程同步等待单个长任务。
  - Host 默认以后台 Run 承载长时间执行，API 接受请求后立即返回 Run 引用；主 Agent 编排协程异步等待 TaskGroup 结果，独立子任务并行执行，Pending 期间保留 Run 并在回调后恢复。
  - 主 Agent 通过事件/状态变化等待、轮询或恢复子任务结果；优先使用现有 Scheduler、Pending、Task event 和 Run lifecycle，不重复建设任务系统。
  - 处理所有子任务完成、部分完成、失败、超时、取消和等待人工/客户端执行的状态转换。
- [x] **AGMAIN-004** 固化主 Agent 与子 Agent 的职责及上下文协议（`application/runtime/task_context.py`、`application/orchestration/task_dispatcher.py`、`application/runtime/task_result_aggregator.py`、`clients/agents/agent_runtime.py`）
  - 主 Agent 持有用户目标、全局计划、任务依赖、整体预算和最终答复责任。
  - 子 Agent 只接收完成当前 Task 所需的输入、只读 ContextSnapshot 和直接依赖结果；各自拥有隔离的 task_context/private_context。
  - 子 Agent 不得修改 Conversation、Run 最终状态或绕过主 Agent 提交最终回复。
  - 主 Agent 必须基于 TaskResult 验证完整性、冲突、来源和质量，再决定继续委派、重规划或完成。
- [x] **AGMAIN-005** 移除 Single-Agent 降级与双路径配置（`application/orchestration/orchestrator.py`、`clients/agents/agent_runtime.py`、`clients/agents/runtime_factory.py`、`interfaces/http/routes/agent_routes.py`、`interfaces/http/routes/agent_run_acceptance.py`）
  - 删除 allow_single_agent_fallback、single_agent request mode、enable_multi_agent_orchestration 等双路径开关及其运行时分支。
  - Planner/Orchestrator/Dispatcher/Scheduler 不可用或失败时，按失败策略使 Run 明确进入等待、失败或可恢复状态，不得静默改由旧 Agent loop 执行。
  - 权限拒绝、预算耗尽、子 Agent 不可用和不安全副作用必须 fail closed。
  - 已移除 RuntimeFactory 对 SingleAgentRunRecovery 的装配、AgentRuntime 的旧 Agent-step 执行/恢复分支和 Host 对旧 checkpoint 的接管；所有新 Run 仅恢复 orchestration DAG/Task checkpoint。旧 single-agent snapshot、Pending 和 client continuation 明确 fail closed。
- [x] **AGMAIN-006** 统一自动委派配置、工具元数据和运行时策略（`clients/agents/runtime_factory.py`、`clients/agents/plan_validator.py`、`schemas/capability.py`、`skills/skill_registry.py`、`utils/mcp_loader.py`）
  - RuntimeFactory 为主 Agent、Planner、Orchestrator、Dispatcher、Scheduler 装配唯一依赖链。
  - 为编译/构建/测试/解析等工具能力补齐机器可读的执行元数据和 Task schema。
  - 统一任务耗时阈值、最大并发、预算、超时、优先级和委派策略；请求只能收紧服务端限制，不能关闭编排或扩大权限。
  - 对不具备安全委派条件的工具明确拒绝或要求主 Agent 在授权范围内处理，不得绕过现有 HITL 和 fencing。MCP/REST/Skill 能力均可声明执行模式、是否需要等待及预估耗时；Client Task 自动标记 long_running/requires_wait，Task validator 将元数据带入子任务并按预估耗时调整 deadline；本地编译/构建/测试要求 shell capability。
- [x] **AGMAIN-007** 统一主 Agent 与子 Agent 的恢复、取消和最终提交（`clients/agents/agent_runtime.py`、`interfaces/http/routes/agent_routes.py`、`application/runtime/task_dag_scheduler.py`、`application/runtime/task_execution_lease.py`）
  - Run checkpoint 必须覆盖主 Agent 决策状态、计划版本、活动 Task、子任务结果、Pending、预算和绝对 deadline。
  - Host 接管后恢复同一主 Agent 编排状态，不重新执行已提交的 Task，不自动重放 uncertain write。
  - Run 取消、超时或失败时统一清理主 Agent 与全部子 Agent 任务。
  - 只有主 Agent 完成聚合和最终验证后，Run 才能 completed，Host 只写入一条 assistant message。Checkpoint 复用 Run snapshot + DAG + TaskResult + Pending + budget + absolute deadline，Host 接管时重建同一 Orchestrator 并对齐 Task Lease。
- [x] **AGMAIN-008** 清理 API、Schema、配置和旧数据兼容语义（`interfaces/http/routes/agent_routes.py`、`clients/agents/agent_runtime.py`、`interfaces/http/routes/agent_run_acceptance.py`）
  - 移除或废弃所有允许客户端选择 Single-Agent 执行路径的字段和配置。
  - RunRequest 不再公开 start_agent，OrchestrationRequestPolicy 不再公开 mode，旧字段由严格 Schema 拒绝；初始 Context 不能覆盖服务端 orchestration_policy 或注入内部 checkpoint，旧 single-agent snapshot 不进入 Host takeover。
  - 更新 API schema、配置说明、环境变量示例和客户端协议。
- [x] **AGMAIN-009** 更新架构文档与运行手册（`docs/multi-agent-orchestration.md`、`docs/single-agent-run-recovery.md`、`docs/agent-host-operations.md`、`docs/agent-host-api.md`、`docs/recovery-schema-compatibility.md`、`.env.example`）
  - 已重写主 Agent + 子 Agent 架构文档，明确直接完成与子任务委派属于同一主 Agent 生命周期；更新运行时序图、自动委派、元数据、Task/Run 生命周期、恢复、失败、API、环境变量和排障说明。
  - 已将 SingleAgentRunRecovery 文档标记为退役历史协议，并更新 Host 运维文档和 `.env.example`，移除多 Agent opt-in 开关。

### 最后执行的测试与验收任务

- [ ] **AGMAIN-TEST-001** 验证每个 Run 必经主 Agent 编排入口，旧 `start_agent` / `mode` / opt-in 配置不能关闭编排；验证 Task DAG snapshot v0/v1 迁移到 v2，未知版本和旧 Single-Agent Pending 接管 fail closed。
- [ ] **AGMAIN-TEST-002** 使用真实模型验证中英文编译、构建、测试、解析请求能自动委派；验证如何操作类问题直接回答、无执行能力时明确报告 capability_unavailable、不得生成 LLM-only 假执行任务。
- [ ] **AGMAIN-TEST-003** 验证长任务以后台 Run 异步执行，Host/API 不被阻塞；主 Agent 保持 Run 等待状态，子任务完成后恢复并消费结果，完成前不提交最终答复。
- [ ] **AGMAIN-TEST-004** 验证 DAG 并行/依赖、部分失败、Pending、重规划、取消、超时和结果聚合。
- [ ] **AGMAIN-TEST-005** 验证预算、权限、MCP/REST/Skill/Client execution metadata、Client shell capability、Prompt Injection、uncertain side effect 和 Provider fencing。
- [ ] **AGMAIN-TEST-006** 验证 Host 重启/跨 Worker 接管后主 Agent 与子 Agent 状态一致，不重复执行已提交任务。
- [ ] **AGMAIN-TEST-007** 执行完整回归和发布验收，记录 endpoint/model、commit SHA、环境、失败项和结论。

## Agent Host API / HITL（后续硬化）

- [x] Run/Session/Decision/Client Result 基础接口（`/v1/agents/*`）
- [x] 状态响应脱敏（不暴露 runtime context/private/history）
- [x] 后台执行 + task 引用管理 + cancel/shutdown 基础
- [x] Decision 白名单/空 ID 校验/授权前置校验/冲突语义
- [x] Client result 空 ID 校验/幂等冲突/会话绑定
- [x] client_id 归属绑定（middleware identity + run ownership 检查）
- [x] Session active-run 并发限制（409）
- [x] Session ID 语义收敛（create: 省略/null=新建，空串=400）
- [x] Run 快照持久化（JSON store）+ waiting run 按需 rehydrate（best-effort，可继续 decision/client-result；幂等记录随 runtime_state 保留）
- [x] 生命周期基础完善（run lock、cancel 接口、shutdown 等待超时、run 级 MCP registry 清理）
- [x] Client capability 基础绑定（identity 凭证能力校验；admin/* 兼容；未声明能力默认拒绝显式请求能力）
- [x] 核心回归测试补齐（状态脱敏/非法决策/空ID/授权不丢pending/跨client隔离/并发session/冲突决策/取消/重启后 waiting_human+waiting_client 恢复）
- [x] Active Runtime / Task 跨 Worker 故障接管及 orchestration Task uncertain-write reconciliation 已实现；AGHOST-001/002 保留为当前 Host 基础设施，AGHOST-003 的 SingleAgentRunRecovery 协议已由 AGMAIN-005 退役，所有新 Run 只使用统一 DAG/Task checkpoint。
- [x] 能力声明改为凭证/握手注册唯一来源（identity=身份，authorized_capabilities=授权，registered capabilities=声明；注册/心跳/断开；离线不可委派；多客户端独立）

## Agent Session Context / Conversation Continuity（P0）

> 目标：让同一 Session 的多个 Run 能够安全、可控地延续对话上下文，同时保持每个 Run 的执行状态独立。Session 表示持续会话，Run 表示一次执行；不得通过复用旧 RuntimeState 来实现对话续接。
>
> 当前实现基线：`AgentRunManager.start_run()` 每次创建新的 `run_id` 和 Runtime；RuntimeFactory 将 `context_storage` 与 `session_id` 注入 AgentRuntime；AgentRuntime 构造时会尝试加载 Session 对应的 RuntimeState，但 `execute()` 会重建 RuntimeState，仅保留 `PRESERVED_CONTEXT_KEYS` 中的运行环境数据。因此，普通对话上下文、history、private_contexts、任务计划和执行结果不会自然成为下一次 Run 的对话历史。ContextStorage 当前以 session_id 保存单份 RuntimeState，不应继续承担完整会话历史的唯一职责。

### S1. 明确 Session / Run / Conversation 数据边界

- [x] **AGCTX-001** 定义并固化 Session、Conversation、Run、Agent Task、Long-term Memory 的领域边界 (`tests/test_agent_session_domain_contract.py`)
  - Session：跨 Run 持续存在的会话容器，负责身份归属、会话配置、生命周期和上下文引用。
  - Conversation：Session 内按顺序追加的用户消息、助手回复及必要的工具/Agent 交互记录。
  - Run：一次用户请求触发的执行实例，拥有独立 RuntimeState、执行计划、迭代计数、错误、取消信号和 Pending 状态。
  - Agent Task：Run 内由 Planner 拆解出的任务单元，可由一个 Agent 执行；不得与独立 Session 或顶层 Run 混淆。
  - Long-term Memory：经记忆策略筛选、提炼并持久化的跨会话知识，不等同于原始 Conversation。
  - 明确实体关系、主键、唯一约束、状态枚举、创建/更新时间和归属字段。
  - 输出领域模型文档和数据迁移说明，统一 API、存储层、Runtime、测试中的术语。
- [x] **AGCTX-002** 定义 Session 与 Run 的状态机及合法转换 (`tests/test_agent_session_domain_contract.py`)
  - Session 状态至少覆盖 active、archived、deleted；如项目现有状态体系有更合适的命名，沿用现有约定。
  - Run 状态沿用现有 RuntimeStatus / Host API 语义，明确 queued、running、waiting_human、waiting_client、completed、failed、cancelled 等状态之间的合法转换。
  - 明确同一 Session 是否允许多个活跃 Run；第一阶段继续保持现有单活跃 Run 的 409 约束，不因上下文持久化改造意外开放并发。
  - 明确终态 Run 不得被新请求复用或重置；恢复旧 Run 必须通过原 run_id 和恢复流程完成。
- [x] **AGCTX-003** 定义跨 Run 上下文组装契约 (`tests/test_agent_session_domain_contract.py`)
  - 新 Run 的上下文由系统指令/Agent 配置、当前用户输入、Conversation History、Session Summary、Relevant Long-term Memory、当前 Run 临时上下文组成。
  - 明确各类上下文的优先级、冲突处理、token 预算和截断策略。
  - 对历史消息和记忆内容标记来源、时间、可信级别及可见范围，避免把检索内容误当作系统指令。
  - 将用户可见对话历史与 Agent 内部执行数据分开，禁止默认向模型暴露凭证、内部配置、其他 Agent 私有上下文或未经授权的工具结果。
- [x] **AGCTX-004** 明确历史记录与模型上下文的区别 (`tests/test_agent_session_domain_contract.py`)
  - Conversation History 是持久化事实记录；Prompt Context 是每次 Run 根据 token 预算动态构造的输入视图。
  - 不允许为了控制上下文长度而直接删除或覆盖原始会话记录。
  - 历史摘要、窗口裁剪和相关记忆检索必须可追溯到原始消息或记忆记录。
  - 对模型不可见、仅供审计或执行恢复使用的数据单独存储，不混入普通聊天消息。

### S2. Session Conversation 持久化与 API

- [x] **AGCTX-010** 新增独立的 Conversation / Message 持久化模型 (`tests/test_conversation_message.py`)
  - 使用项目现有数据访问与配置模式实现，不将全部历史继续塞入单条 RuntimeState JSON。
  - Message 至少包含 message_id、session_id、sequence、role、content、content_type、created_at、metadata、关联 run_id（可空）。
  - 为消息顺序建立稳定约束；并发写入时不得依赖客户端时间戳排序。
  - 支持必要的结构化内容，例如文本、多模态引用、Agent 最终回复和工具结果摘要；二进制文件通过现有文件/对象存储机制引用，不直接写入消息文档。
  - 对超长内容、敏感字段和大对象设置明确的存储策略。
- [x] **AGCTX-011** 实现 Conversation Repository 与 Service (`tests/test_conversation_service.py`, `tests/test_conversation_repository.py`)
  - 提供按 session_id 分页读取、按 sequence 游标读取、追加消息、读取最近 N 条、读取指定范围等能力。
  - 追加消息必须具备幂等键，重复提交不得生成重复消息。
  - 保证同一 Session 的消息顺序一致；为并发写入提供原子 sequence 分配或等价机制。
  - 区分用户消息、助手最终消息、工具/Agent 事件和内部审计事件，明确哪些类型会进入模型上下文。
  - Repository 不直接依赖 AgentRuntime；Runtime 通过 Service 接口访问会话能力。
- [x] **AGCTX-012** 实现 Session 生命周期 API (`tests/test_conversation_session.py`, `tests/test_mongo_session_repository.py`, `tests/test_session_lifecycle_api.py`, `tests/test_agent_host_api.py`)
  - 提供创建 Session、查询 Session、列出当前身份可访问的 Session、归档 Session 等必要接口。
  - 创建 Run 时省略 session_id 仍按现有语义创建新 Session；显式传入有效 session_id 时沿用该 Session。
  - 对不存在、已归档、已删除、无权访问的 Session 返回稳定且可区分的错误语义，避免通过错误响应泄露其他用户的 Session 是否存在。
  - Session 的 owner/client identity 必须由认证上下文确定，不能仅信任请求体中的 client_id。
  - 保持现有 API 兼容；如需新增或调整字段，更新 README、Schema 和接口测试。
- [x] **AGCTX-013** 实现 Conversation History 查询接口 (`tests/test_conversation_history_api.py`, `tests/test_conversation_repository.py`, `tests/test_conversation_service.py`)
  - 支持分页、游标、方向和条数上限，避免一次请求返回完整历史。
  - 返回用户可见的对话记录，不默认暴露 RuntimeState、private_contexts、模型思维过程、MCP registry、内部工具参数或凭证。
  - 明确工具调用和 Agent 执行事件的客户端展示协议；内部事件仅在授权调试接口中可见。
  - 对跨 Session 查询、伪造 session_id、越权 run_id 访问进行授权校验。
- [x] **AGCTX-014** 将新 Run 的输入与 Conversation 写入流程打通（测试：`tests/test_session_lifecycle_api.py`）
  - 在创建 Run 时校验 Session 归属和状态。
  - 用户消息仅在 Run 被正式接受后写入；请求校验失败或 Session active-run 冲突时，不得产生孤立消息。
  - 为请求引入稳定的 idempotency_key 或等价机制，避免客户端重试造成重复用户消息和重复 Run。
  - 记录消息与 run_id 的关联，确保可追踪一次输入由哪个 Run 处理。
  - 明确同步执行、后台执行、取消、超时和服务重启场景下的消息写入时机。
- [x] **AGCTX-015** 将助手最终结果写回 Conversation
  - 测试：`tests/test_agent_run_conversation.py`、`tests/test_agent_host_api.py`、`tests/test_agent_run_idempotency.py`、`tests/test_client_execution.py`
  - 仅在 Run 产生可对用户展示的最终结果时写入 assistant message。
  - waiting_human、waiting_client 等中间状态应作为 Run 状态/Pending 事件记录，不得伪装成最终助手回答。
  - 失败、取消、超时应按统一策略记录状态和可展示错误；不得把内部异常堆栈或敏感信息写入用户消息。
  - 通过幂等键保证 Run 恢复、回调重试和进程重启后不会重复写入最终消息。
  - 支持将最终消息与 Run 终态更新关联，处理两者之间的部分失败和重试。

### S3. 新 Run 上下文恢复与 Runtime 隔离

- [x] **AGCTX-020** 重构 AgentRuntime 初始化流程
  - 测试：`tests/test_runtime_initialization.py`、`tests/test_run_acceptance.py`、`tests/test_agent_host_api.py`
  - 保留每次 Run 创建独立 AgentRuntime / RuntimeState 的原则。
  - 移除“加载完整旧 RuntimeState 后再由 execute() 重置”的隐式恢复模式，改为显式的 Run 初始化与 Context Assembly 阶段。
  - RuntimeFactory 负责创建运行环境、注册 Agent、装配 Skill/MCP 能力；SessionContextService 负责提供会话上下文，两者通过明确接口组合。
  - 明确构造阶段、初始化阶段和 execute 阶段的调用顺序，禁止 Agent 在上下文未装配完成时启动。
  - 为初始化失败提供资源清理和状态回滚，避免遗留 MCP 连接、后台任务或半初始化 Runtime。
- [x] **AGCTX-021** 实现 Session Context Assembly Service (`tests/test_session_context_assembly.py`, `tests/test_runtime_initialization.py`)
  - 输入：经过授权的 session_id、run_id、当前用户输入、模型上下文窗口和运行策略。
  - 输出：不可变或受控修改的 ContextSnapshot，包含最近对话窗口、有效摘要、相关记忆引用和上下文元数据。
  - 明确消息窗口的 token 预算；使用实际 tokenizer 或项目统一 token 估算器，不使用固定字符数替代 token 预算。
  - 优先保留当前用户请求、系统/开发约束、最近必要对话和任务相关信息；低相关历史应由摘要或检索补足。
  - ContextSnapshot 记录来源 message_id、summary_id、memory_id、生成时间、策略版本和截断原因，便于审计与复现。
  - ContextSnapshot 仅作为本次 Run 的输入快照，不直接修改历史事实记录。
- [x] **AGCTX-022** 在 AgentRuntime.execute() 中注入已组装上下文 (`tests/test_runtime_initialization.py`, `tests/test_session_context_assembly.py`)
  - 将 Conversation History、Session Summary 和 Relevant Memory 通过明确的上下文键或类型化对象注入。
  - 区分 original_query、当前输入、历史对话和 Agent 中间产物，避免不同 Agent 对同一字段产生不同解释。
  - 继续保留必要的运行时能力上下文，例如 MCP registry、available_mcp_tools、available_skills、capabilities、planning_hints。
  - 明确哪些能力数据由 RuntimeFactory 每次重新生成，哪些只允许从可信配置恢复；不得从用户历史中恢复可执行对象或权限。
  - 增加上下文 schema 校验，拒绝不符合契约的持久化数据和外部输入。
- [x] **AGCTX-023** 明确运行环境上下文的职责 (`tests/test_runtime_context_boundaries.py`, `tests/test_runtime_initialization.py`)
  - 将运行环境/能力配置与 Conversation Context 分离，避免继续依赖单一白名单承担所有上下文恢复职责。
  - MCP registry、连接、transport、client/process 等运行时对象不得跨 Run 序列化复用。
  - Skill 列表、MCP 工具描述、客户端能力声明等应从当前配置和已认证客户端注册状态重新构建，并重新校验权限。
  - planning_hints 等可复用信息必须定义来源、版本和失效规则，不能将上一次 Run 的临时规划结果无条件带入下一次 Run。
- [x] **AGCTX-024** 为 Session Context 引入版本与快照一致性 (`tests/test_session_context_assembly.py`, `tests/test_conversation_repository.py`, `tests/test_session_context_snapshot_api.py`)
  - 每个 ContextSnapshot 绑定生成时的 Conversation sequence/version。
  - 若组装期间 Session 内容发生变化，按明确策略重试或继续使用已固定快照，禁止混合不同时间点的消息窗口。
  - 记录上下文装配耗时、输入 token 数、各来源 token 占比和裁剪情况。
  - 支持通过 run_id 查询该 Run 实际使用的上下文来源元数据；普通客户端响应不暴露内部上下文正文。
- [x] **AGCTX-025** 为新 Run 增加显式上下文策略 (`tests/test_context_policy.py`, `tests/test_session_context_assembly.py`, `tests/test_agent_run_idempotency.py`)
  - 支持默认延续会话、仅使用当前输入、限制历史窗口等明确策略。
  - 策略必须由服务端白名单定义并校验，不能允许请求体任意覆盖系统提示词、权限或安全策略。
  - 对现有 API 请求保持默认行为兼容；新增字段必须有默认值和 Schema 测试。
  - 在 Run 记录中保存实际采用的策略及版本，便于排障和回放。

### S4. 摘要、上下文压缩与长期记忆/RAG

- [x] **AGCTX-030** 设计 Session Summary 生命周期 (`tests/test_session_summary_domain.py`)
  - 定义摘要生成触发条件，例如 token 预算接近阈值、消息数量/长度达到阈值或显式归档。
  - 摘要必须记录覆盖的 sequence 范围、源 message_id、模型/提示词版本、生成时间和摘要版本。
  - 摘要更新采用新版本替换引用，不覆盖原始 Conversation。
  - 摘要生成失败不得阻断当前 Run；应保留旧摘要并记录可重试任务。
  - 对摘要中的事实、用户偏好、待办状态和不确定信息采用清晰区分，避免模型推测被固化为事实。
- [x] **AGCTX-031** 实现摘要与历史窗口组合策略 (`tests/test_session_context_assembly.py`, `tests/test_session_summary_domain.py`, `tests/test_session_summary_service.py`, `tests/test_session_summary_repository.py`)
  - 新 Run 默认加载最新有效摘要和摘要之后的近期消息。
  - 防止摘要覆盖范围与近期消息窗口重叠导致重复上下文。
  - 支持按 token 预算动态调整近期消息数量。
  - 对超长单条消息采用安全截断或摘要策略，并保留原始消息引用。
  - 提供摘要版本回滚和重新生成能力。
- [x] **AGCTX-032** 将 Session Context 与现有 RAG / Memory 能力集成
  - 复用项目现有 MongoDB、Milvus、Elasticsearch、Neo4j 数据职责和 Retriever 组合，不另建重复的向量/全文/图谱体系。
  - Conversation 原始记录以 MongoDB 或项目确定的事实源为准；向量、全文和图谱索引作为可重建检索索引。
  - 定义 Conversation Message、Session Summary、Long-term Memory 的索引范围和 metadata schema，确保可按 owner/session/visibility/source_type 过滤。
  - 检索结果必须执行访问控制过滤后才能进入模型上下文，不能先全局检索再仅在展示层过滤。
  - 明确会话内历史检索与跨会话长期记忆检索的不同权限和默认范围。
- [x] **AGCTX-033** 实现与 Agent 任务相关的记忆检索
  - 使用当前用户请求、任务计划和必要上下文生成检索 query。
  - 通过现有 Hybrid Retriever / reranker / graph retrieval 能力组合相关记忆，不要求每个简单请求都触发完整多路检索。
  - 为检索设置 top-k、最低相关性阈值、token 预算、超时和降级策略。
  - 返回 memory_id/source_id、相关度、来源类型和必要的引用信息，便于 Agent 引用和审计。
  - 检索失败时允许使用 Conversation 最近窗口继续执行，不得因非关键记忆服务故障导致整个 Agent Host 不可用。
- [x] **AGCTX-034** 定义 Conversation 到 Long-term Memory 的提炼策略
  - 原始对话默认不全部提升为长期记忆。
  - 结合用户明确反馈、重复出现、稳定偏好、任务结果和项目已有 Evolution / FeedbackJudge 信号决定是否提炼。
  - 记录记忆来源、置信度、重要性、有效期、隐私级别和 superseded 关系。
  - 支持更正、失效、遗忘和冲突解决；新记忆不得静默覆盖仍有效的旧记忆。
  - 将记忆提炼与当前 Run 执行解耦为可重试后台任务，避免额外 LLM 调用拖慢主请求。
- [x] **AGCTX-035** 防止检索记忆和历史内容中的 Prompt Injection (`tests/test_untrusted_context.py`, `tests/test_mcp_approval_replay.py`)
  - 历史消息、工具输出、外部文档和检索记忆均作为不可信数据处理。
  - 在上下文模板中明确数据边界，不允许检索文本覆盖系统指令、工具授权或安全策略。
  - 工具调用仍经过现有 PermissionManager、HITL 和客户端能力授权，不因历史记录中出现过批准行为而自动授权。
  - 增加包含恶意历史消息、恶意 RAG 文档和伪造工具指令的安全测试。

### S5. Agent Planner / 子 Agent 编排基础设施（P1，基础能力已实现）

> 本节 AGPAR 项目仅代表 DAG、Dispatcher、Scheduler、隔离、预算和结果聚合等基础设施已实现，不代表最终执行架构已满足产品目标。唯一执行架构及自动委派行为以本文开头的 AGMAIN 任务为准；禁止将本节解释为可选的 Multi-Agent 模式。

- [x] **AGPAR-001** 定义 Agent Task DAG 数据模型 (`tests/test_agent_task_dag.py`)
  - Task 至少包含 task_id、run_id、agent_name、input、dependencies、status、result_ref、error、retry_count、created_at、started_at、finished_at。
  - 支持依赖边、任务优先级、超时、重试策略和必要的资源标签。
  - 校验 DAG 无环、依赖引用有效、Agent 已注册、输入符合任务 schema。
  - 定义 pending、ready、running、waiting_human、waiting_client、succeeded、failed、cancelled、skipped 等任务状态及转换。
  - 任务执行记录与最终 Run 结果分离，避免把多个 Agent 输出直接覆盖在同一 context 字段。
- [x] **AGPAR-002** 将 Planning Agent 输出收敛为结构化任务计划 (`tests/test_agent_plan_validation.py`)
  - Planner 负责任务拆解、依赖关系、执行顺序和预期输出 schema。
  - 对无法并行的依赖关系显式声明，不依赖自然语言推断执行顺序。
  - 对任务数量、嵌套深度、总预算和允许 Agent 集合设置服务端上限。
  - 对 LLM 生成的计划执行 schema 校验和权限预检查；无效计划应触发有限次数修复或安全失败。
  - 保留用户原始目标和计划版本，记录计划变更原因。
- [x] **AGPAR-003** 实现依赖感知 Task Scheduler (`tests/test_agent_task_dag_scheduler.py`)
  - 从 DAG 中选取所有依赖已成功且资源可用的 ready tasks。
  - 通过 asyncio TaskGroup 或项目统一异步调度抽象执行可并行任务。
  - 使用配置化 max_concurrency 和全局/每 Run 限流，避免无界创建 asyncio task。
  - 不允许依赖未完成或失败的任务提前执行；失败依赖应按策略阻断、跳过或触发重规划。
  - 调度器必须支持公平性、超时、取消传播和异常回收。
- [x] **AGPAR-004** 建立子 Agent 执行隔离与共享上下文协议 (`tests/test_agent_task_context.py`)
  - 子 Agent 共享当前 Run 的只读 ContextSnapshot 和必要任务输入。
  - 每个 Task 拥有独立的 task_context/private_context，不允许并发写入同一可变字典。
  - 子 Agent 输出通过结构化 TaskResult 汇总，由 Orchestrator 决定是否合并到 Run Context。
  - 共享的 Conversation History、Session Summary 和 Memory Snapshot 在同一 Run 内保持版本一致。
  - 禁止子 Agent 直接修改 Session Conversation 或绕过主 Run 写入助手最终消息。
- [x] **AGPAR-005** 统一并行任务的 LLM 调用预算 (`tests/test_agent_llm_budget.py`)
  - 定义每 Run 的最大 LLM 请求数、总 token 预算、并发请求数、单任务超时和成本上限。
  - 复用项目现有模型 Provider / LLM 接口，不让各 Agent 自行创建不受控的模型客户端。
  - 支持模型路由和任务级模型配置，但必须受服务端模型 allowlist 和预算策略约束。
  - 对限流、超时、上下文过长和 Provider 故障提供明确重试/降级策略。
  - 记录模型、耗时、token 使用量和失败原因，避免记录敏感 Prompt 正文。
- [x] **AGPAR-006** 统一子 Agent 工具调用、Skill 和 MCP 权限 (`tests/test_tool_execution_authorization.py`, `tests/test_resource_lock.py`)
  - 所有子 Agent 通过现有工具注册/调用入口访问 Skill、MCP 和客户端能力。
  - 工具授权以当前 Run 身份、Session owner、client identity、authorized_capabilities 和服务端权限策略为准。
  - 子 Agent 不得继承其他 Run 的授权结果或使用历史 pending decision 作为当前授权。
  - 对有副作用的工具调用继续使用现有 HITL / operation approval / write outcome confirmation 流程。
  - 明确并行只读调用与有副作用写操作的并发策略；同一资源的冲突写入必须串行化或使用幂等/版本控制。
- [x] **AGPAR-007** 设计并行任务中的 HITL / Client Execution 协议 (`tests/test_agent_task_pending.py`)
  - 明确一个 Run 内允许多个任务同时进入 waiting_human / waiting_client 时的状态表示。
  - Pending 必须关联 run_id、task_id、agent_name、pending_id 和执行主体。
  - 决策/客户端结果只恢复对应 Task，不得错误恢复整个 DAG 或其他等待中的 Task。
  - 维持 pending_id / execution_id 幂等、过期校验、身份授权和现有 409 冲突语义。
  - 定义 Run 在仍有其他任务运行时遇到 HITL 的继续执行策略；禁止未授权任务因其他任务获批而自动执行。
- [x] **AGPAR-008** 实现结果聚合与最终验证 (`tests/test_agent_result_aggregator.py`)
  - 根据 DAG 定义的输出 schema 收集 TaskResult，禁止依赖任务完成先后顺序决定语义。
  - 对重复、缺失、冲突和低质量输出执行明确的聚合策略。
  - 由指定的 Aggregator / Verification Agent 检查最终结果完整性和约束。
  - 聚合失败时保留各 Task 结果和失败原因，支持有限次数重试或重规划。
  - 只有 Orchestrator 能将 Run 标记为 completed 并提交最终 assistant message。
- [x] **AGPAR-009** 支持取消、超时和部分失败 (`tests/test_agent_task_cancellation.py`)
  - Run 取消时向所有子任务传播取消信号并等待清理，避免后台协程泄漏。
  - 单 Task 超时不得无条件取消无关 Task；按 DAG 依赖和失败策略决定后续任务。
  - 处理 asyncio.CancelledError、Provider 异常、MCP 断连和客户端离线等不同失败类型。
  - 对已经执行的外部副作用记录执行结果或不确定状态，不因任务取消而错误认定操作未发生。
  - 服务关闭时按现有 Host shutdown 约束保存可恢复状态并清理运行资源。
- [x] **AGPAR-010** 增加并行编排的调度可观测性 (`tests/test_agent_task_observability.py`)
  - 记录 task queued/start/end、依赖等待、Agent、模型调用、工具调用、重试、HITL 和取消事件。
  - 使用 run_id / task_id / session_id 关联日志和 trace；对外响应仅返回授权可见字段。
  - 提供 DAG 执行状态快照，支持排查任务阻塞和依赖错误。
  - 增加并行度、排队时长、任务耗时、失败率、重试率和 token 消耗指标。

### S6. Skill / MCP / Runtime 生命周期与可恢复性（P1）

- [x] **AGRUN-001** 明确 RuntimeFactory 与 Agent Host 的职责边界 (`tests/test_agent_host_boundaries.py`)
  - Agent Host 负责 Session/Run 生命周期、身份授权、状态管理、持久化和 API 协议。
  - RuntimeFactory 负责组装当前 Run 所需的 Agent、LLM、Skill、MCP、RAG 和策略依赖。
  - AgentRuntime 负责单次 Run 的执行循环和状态转换，不承担跨 Run Conversation Repository 职责。
  - Planner/Orchestrator 负责 Agent Task 计划和调度，不由 HTTP Route 直接编排 Agent。
  - 保持现有 Agent / LLM / Skill / MCP 的扩展方式，不引入与现有 Registry 重复的平行插件体系。
- [x] **AGRUN-002** 规范 Skill 加载和执行上下文 (`tests/test_skill_run_scope.py`)
  - 每个 Run 根据当前配置和权限重新解析可用 Skill，不能从旧 RuntimeState 恢复 Skill 实例。
  - Skill 元数据包含稳定标识、版本、来源、权限需求和输入/输出 schema。
  - Agent 只能调用已注册且当前身份有权使用的 Skill。
  - Skill 内容和返回值作为不可信输入处理，不能修改系统授权策略。
  - 对 Skill 加载失败、版本不兼容和依赖缺失提供明确错误及降级策略。
- [x] **AGRUN-003** 规范 MCP Registry 与连接资源生命周期 (`tests/test_mcp_loader_auth.py`, `tests/test_mcp_protocol.py`, `tests/test_mcp_approval_replay.py`, `tests/test_agent_runtime_cleanup.py`, `tests/test_mcp_failure_injection.py`)
  - MCP Registry、transport、client、process 等非序列化对象按 Run 或明确的连接池生命周期管理。
  - 不将连接对象写入 Conversation、Session Summary 或 RuntimeState 持久化快照。
  - 对可复用连接池定义连接身份、授权范围、超时、心跳、断开和清理规则。
  - 每次工具调用再次校验工具注册状态、输入 schema 和调用权限。
  - Run 完成、失败、取消和服务关闭时执行幂等资源清理。
- [x] **AGRUN-004** 规范客户端能力在 Session / Run 间的使用 (`tests/test_client_execution.py`)
  - 客户端能力声明继续来自认证凭证授权和客户端注册/心跳状态，不从历史对话或用户传入 context 恢复。
  - 每次 Run 创建时重新解析调用客户端的在线状态和授权能力。
  - Pending Client Execution 绑定具体 client identity、run_id、task_id 和 execution_id。
  - 客户端离线、能力撤销或凭证撤销后，未执行的任务必须停止或重新委派，不得继续使用旧授权。
  - 保留现有跨 client 隔离和 unauthorized capability 拒绝语义。
- [x] **AGRUN-005** 统一 Run Snapshot 与 Conversation 的持久化职责 (`tests/test_agent_run_store_versioning.py`, `tests/test_agent_run_conversation.py`, `tests/test_agent_run_idempotency.py`, `tests/test_memory_extraction_service.py`)
  - Run Store 仅保存执行恢复所需的状态、计划、Pending、幂等记录和必要的结果引用。
  - Conversation Store 保存用户可见消息和必要的结构化对话事件。
  - Memory Store 保存经策略提炼的长期记忆。
  - 明确各存储之间的引用关系、事务边界和补偿策略，避免将所有数据复制进多个 JSON 快照。
  - 为快照定义 schema_version、序列化版本、兼容读取和升级策略。
- [x] **AGRUN-006** 完善 Run 恢复和状态一致性 (`tests/test_agent_host_api.py`, `tests/test_agent_run_store_versioning.py`, `docs/agent-session-domain.md`)
  - 明确支持恢复的状态范围；优先保障现有 waiting_human / waiting_client 恢复能力。
  - 对 running 状态不得仅凭快照假定外部工具尚未执行；必须结合工具幂等键、执行记录或人工确认判断副作用状态。
  - 恢复时重新构建 Runtime、Agent、Skill、MCP 和权限上下文，不恢复失效的进程/连接对象。
  - 对过期 Pending、已撤销授权、缺失 Agent/Skill、不可用模型和 schema 不兼容提供安全失败路径。
  - 防止同一 run_id 被多个进程同时恢复执行；需要分布式部署时引入带过期时间的租约/锁和 fencing token。
- [x] **AGRUN-007** 设计 ContextStorage 后端与数据迁移 (`tests/test_context_storage.py`, `tests/test_agent_runtime_cleanup.py`, `tests/test_runtime_initialization.py`, `docs/agent-session-domain.md`)
  - 保留 Memory / Redis / PostgreSQL 等现有后端配置兼容性，明确各后端适用场景和生产部署限制。
  - 将 Session Conversation 与 Run Snapshot 分离，不再以 session_id 单键覆盖全部会话事实。
  - 为现有 RuntimeState 数据制定迁移/兼容读取策略；不得在升级时静默丢弃等待中的 HITL 状态。
  - 对 Redis TTL、PostgreSQL 索引/事务、连接池、故障重试和数据备份制定配置规范。
  - 增加存储后端契约测试，确保相同业务行为在不同后端一致。
- [x] **AGRUN-008** 增加持久化失败与部分成功补偿机制 (`tests/test_run_acceptance.py`, `tests/test_agent_run_conversation.py`, `tests/test_agent_run_idempotency.py`)
  - 定义 Run 创建、用户消息写入、快照保存、Pending 更新和最终消息写入的可靠性边界。
  - 关键状态写入失败时不得向客户端返回虚假的成功状态。
  - 对非关键摘要/索引/记忆提炼失败使用可重试任务或 Outbox 模式，不阻塞主 Run。
  - 为重复事件、进程重启和任务重放提供幂等处理。
  - 记录可恢复错误和不可恢复错误，避免无限重试。

### S7. 安全、隐私、配额与生产运行（P0/P1）

- [x] **AGSEC-001** 建立 Session / Conversation 数据访问控制 (`tests/test_session_lifecycle_api.py`, `tests/test_mongo_session_repository.py`, `tests/test_conversation_repository.py`, `tests/test_mongo_memory_repository.py`, `tests/test_scoped_memory_retrieval.py`)
  - 所有 Session、Message、Summary、Memory 和 Run 查询均执行 owner/client identity 授权。
  - 查询过滤必须在 Repository / 数据访问层落实，不能依赖 API 返回前的过滤。
  - 对跨用户、跨客户端、跨租户访问建立负向测试。
  - 对管理员调试能力单独授权并审计，不默认扩大普通 Client 权限。
- [x] **AGSEC-002** 建立数据保留与删除策略 (`tests/test_session_lifecycle_api.py`, `tests/test_session_deletion_repository.py`, `tests/test_session_deletion_service.py`, `tests/test_session_data_deletion_repositories.py`, `tests/test_ltm_index.py`, `tests/test_ltm_memory_indexer.py`, `tests/test_agent_runtime_cleanup.py`, `docs/agent-session-domain.md`)
  - 明确 Conversation、Run Snapshot、Summary、Long-term Memory、审计日志的保留期限。
  - 支持 Session 归档和删除；删除流程覆盖原始消息、摘要、向量/全文/图谱索引和关联缓存。
  - 对异步索引删除失败提供重试和可观测状态，避免数据已删除但检索仍可见。
  - 对法律/审计保留要求与用户删除请求定义清晰的状态和权限边界。
- [x] **AGSEC-003** 建立敏感信息处理规则 (`tests/test_sensitive_data.py`, `tests/test_auth_credentials_security.py`, `tests/test_runtime_snapshot_redaction.py`, `tests/test_trace_redaction.py`, `tests/test_conversation_service_redaction.py`, `tests/test_untrusted_context_redaction.py`, `tests/test_memory_extraction_redaction.py`, `docs/security-sensitive-data.md`)
  - 禁止持久化 access token、refresh token、API key、MCP 凭证、系统秘密和不必要的本机路径。
  - 对用户输入、工具输出和 Agent 结果定义敏感信息检测/脱敏策略。
  - 日志、Trace、错误响应和上下文快照遵循同一敏感信息规则。
  - 明确加密传输、静态数据加密、密钥配置和备份保护要求。
- [x] **AGSEC-004** 建立资源和配额限制 (`tests/test_conversation_quotas.py`, `tests/test_agent_run_quotas.py`, `tests/test_agent_request_quotas.py`, `tests/test_context_snapshot_quotas.py`, `tests/test_session_summary_service.py`, `tests/test_agent_task_dag_scheduler.py`, `tests/test_async_task_scheduler_quotas.py`, `tests/test_agent_llm_budget.py`, `tests/test_mcp_protocol.py`, `tests/test_mcp_loader_auth.py`, `tests/test_tool_execution_authorization.py`, `docs/agent-session-domain.md`)
  - 限制 Session 消息大小、历史分页大小、ContextSnapshot 大小、Summary 大小和单次检索结果数量。
  - 限制每个身份的活跃 Run 数、并行 Task 数、LLM token、工具调用数和后台任务积压量。
  - 为 Conversation 查询、摘要生成、记忆检索、LLM 调用和 MCP 调用配置超时。
  - 超限返回稳定错误码，并记录限流指标；不得通过静默截断造成语义错误。
- [x] **AGSEC-005** 建立多进程/多实例一致性约束 (`tests/test_agent_host_boundaries.py`, `tests/test_agent_run_quotas.py`, `docs/agent-session-domain.md`)
  - 明确当前部署模式下 Session active-run 锁和幂等记录的作用域。
  - 若使用多 Worker/多实例，锁、租约、幂等键和 Run 状态必须由共享存储提供一致性保障。
  - 防止进程内字典作为生产环境跨实例唯一状态源。
  - 定义锁过期、进程崩溃、网络分区和恢复接管策略。
- [x] **AGSEC-006** 建立故障降级策略 (`tests/test_session_context_assembly.py`, `tests/test_session_memory_context.py`, `tests/test_mcp_failure_injection.py`, `tests/test_agent_task_cancellation.py`, `tests/test_runtime_initialization.py`, `tests/test_memory_extraction_service.py`, `tests/test_client_execution.py`, `docs/agent-session-domain.md`)
  - Conversation Store 不可用时，不得接受无法可靠持久化的会话请求；是否允许显式无状态请求需单独配置。
  - RAG/Milvus/ES/Neo4j 暂时不可用时，可按策略退化为近期 Conversation Context。
  - 摘要和长期记忆服务不可用时保留原始记录并延后处理。
  - MCP 或 Skill 不可用时仅影响依赖该能力的任务，不得污染其他任务状态。
  - 为每种降级状态提供明确日志、指标和客户端可理解的错误语义。

### S8. 测试、文档与发布验收（P0）

- [x] **AGTEST-001** 补充 Session 连续对话回归测试 (`tests/test_session_context_assembly.py`, `tests/test_session_lifecycle_api.py`, `tests/test_agent_host_api.py`, `tests/test_conversation_history_api.py`, `tests/test_agent_run_conversation.py`) (`tests/test_session_context_assembly.py`, `tests/test_session_lifecycle_api.py`, `tests/test_agent_host_api.py`, `tests/test_conversation_history_api.py`, `tests/test_agent_run_conversation.py`)
  - 同一 session_id 创建多个顺序 Run，第二个 Run 能读取第一个 Run 已提交的用户/助手对话。
  - 不同 session_id 之间历史完全隔离。
  - 不同 client identity 不能读取或续接未授权 Session。
  - 未传 session_id 创建新 Session；传入已有 session_id 续接；空字符串仍按现有约束返回 400。
  - Run 创建冲突、参数校验失败和鉴权失败不得留下孤立 Conversation Message。
- [x] **AGTEST-002** 补充上下文组装测试 (`tests/test_session_context_assembly.py`, `tests/test_context_snapshot_quotas.py`, `tests/test_session_memory_context.py`, `tests/test_untrusted_context.py`, `tests/test_runtime_initialization.py`) (`tests/test_session_context_assembly.py`, `tests/test_context_snapshot_quotas.py`, `tests/test_session_memory_context.py`, `tests/test_untrusted_context.py`, `tests/test_runtime_initialization.py`)
  - 验证消息顺序、窗口裁剪、token 预算、摘要覆盖范围和相关记忆引用。
  - 验证 ContextSnapshot 的 sequence/version 一致性。
  - 验证历史消息、摘要和记忆不会覆盖 system/developer 指令或工具权限。
  - 验证超长消息、空历史、损坏摘要、检索超时和存储不可用时的降级行为。
- [x] **AGTEST-003** 补充 Runtime 隔离测试 (`tests/test_runtime_initialization.py`, `tests/test_agent_runtime_cleanup.py`, `tests/test_skill_run_scope.py`, `tests/test_mcp_loader_auth.py`, `tests/test_client_execution.py`) (`tests/test_runtime_initialization.py`, `tests/test_agent_runtime_cleanup.py`, `tests/test_skill_run_scope.py`, `tests/test_mcp_loader_auth.py`, `tests/test_client_execution.py`)
  - 同一 Session 的不同 Run 使用不同 RuntimeState。
  - 前一 Run 的 private_contexts、pending、task plan、iteration_count、错误和临时工具数据不会泄漏到下一 Run。
  - 明确允许跨 Run 延续的只有 Conversation/Memory Snapshot 和经过验证的运行配置。
  - MCP Registry、transport、client/process 等运行时对象不会跨 Run 复用或进入持久化数据。
  - Runtime 初始化失败时能够释放已创建资源。
- [x] **AGTEST-004** 补充 Conversation 写入幂等和一致性测试 (`tests/test_conversation_repository.py`, `tests/test_agent_run_conversation.py`, `tests/test_agent_run_idempotency.py`, `tests/test_run_acceptance.py`, `tests/test_session_lifecycle_api.py`) (`tests/test_conversation_repository.py`, `tests/test_agent_run_conversation.py`, `tests/test_agent_run_idempotency.py`, `tests/test_run_acceptance.py`, `tests/test_session_lifecycle_api.py`)
  - 重复请求、网络重试、Run 恢复和重复回调不会生成重复用户/助手消息。
  - 并发追加消息时 sequence 唯一且顺序稳定。
  - Run 状态更新和消息写入部分失败时能按设计重试或补偿。
  - 分页游标在新增消息后不会重复或遗漏已确认读取范围内的消息。
- [x] **AGTEST-005** 补充多 Agent DAG 测试 (`tests/test_agent_task_dag.py`, `tests/test_agent_task_dag_scheduler.py`, `tests/test_agent_task_pending.py`, `tests/test_agent_result_aggregator.py`, `tests/test_resource_lock.py`, `tests/test_agent_task_cancellation.py`) (`tests/test_agent_task_dag.py`, `tests/test_agent_task_dag_scheduler.py`, `tests/test_agent_task_pending.py`, `tests/test_agent_result_aggregator.py`, `tests/test_resource_lock.py`, `tests/test_agent_task_cancellation.py`)
  - 无依赖任务可并行执行；存在依赖的任务必须等待上游完成。
  - 并发度严格受限；任务失败、超时和取消能够正确传播。
  - 子 Agent context/private_context 隔离；聚合结果不受任务完成顺序影响。
  - 多个 Pending 并存时，决策/客户端结果只恢复对应 Task。
  - 同一资源的冲突写操作不会产生竞态副作用。
- [x] **AGTEST-006** 补充 Skill / MCP / Client Capability 安全测试 (`tests/test_skill_run_scope.py`, `tests/test_mcp_approval_replay.py`, `tests/test_client_execution.py`, `tests/test_untrusted_context.py`, `tests/test_mcp_policy_negotiation.py`) (`tests/test_skill_run_scope.py`, `tests/test_mcp_approval_replay.py`, `tests/test_client_execution.py`, `tests/test_untrusted_context.py`, `tests/test_mcp_policy_negotiation.py`)
  - 历史对话中的“已批准”不能授权新 Run 的工具调用。
  - 子 Agent 不能调用未注册或未授权 Skill/MCP 工具。
  - 客户端能力撤销、断连或凭证失效后，等待中的执行按策略停止或重新授权。
  - 恶意工具输出和 Skill 内容不能修改系统权限或触发未授权工具。
- [x] **AGTEST-007** 补充存储后端契约与故障注入测试 (`tests/test_context_storage.py`, `tests/test_mongo_memory_repository.py`, `tests/test_session_data_deletion_repositories.py`, `tests/test_session_deletion_repository.py`, `tests/test_session_deletion_service.py`, `tests/test_agent_run_store_versioning.py`, `tests/test_agent_runtime_cleanup.py`) (`tests/test_context_storage.py`, `tests/test_mongo_memory_repository.py`, `tests/test_session_data_deletion_repositories.py`, `tests/test_session_deletion_repository.py`, `tests/test_session_deletion_service.py`, `tests/test_agent_run_store_versioning.py`, `tests/test_agent_runtime_cleanup.py`)
  - 对 Memory、Redis、PostgreSQL 后端运行相同的 Repository 契约测试。
  - 覆盖连接中断、超时、重复写入、事务失败、进程重启和部分索引失败。
  - 验证旧快照 schema 的兼容读取和迁移。
  - 验证等待中的 HITL / Client Execution 在重启后仍能安全恢复。
- [x] **AGTEST-008** 补充性能与压力测试 (`tests/test_agent_session_performance.py`, `tests/test_conversation_repository.py`, `tests/test_agent_run_quotas.py`, `tests/test_async_task_scheduler_quotas.py`, `tests/test_agent_task_dag_scheduler.py`)
  - 测量不同历史长度下 Context Assembly 的延迟、内存占用和 token 使用量。
  - 测量摘要、RAG 检索和多 Agent 并行任务对首 token、总耗时和吞吐量的影响。
  - 覆盖高并发 Session 创建、消息追加、Run 查询和后台任务积压。
  - 设置可配置性能基线和回归阈值，不将单机测试结果直接视为多实例生产容量。
- [x] **AGTEST-009** 补充生产可观测性验收 (`tests/test_agent_task_observability.py`, `tests/test_session_context_assembly.py`, `tests/test_tool_execution_authorization.py`, `tests/test_health_checks.py`, `tests/test_sensitive_data.py`, `docs/agent-host-operations.md`)
  - 指标覆盖 Session/Run 创建量、状态分布、Context Assembly 耗时、输入 token、历史命中、摘要命中、RAG 命中、Agent Task 并发度、LLM/MCP 耗时和错误率。
  - 日志与 Trace 使用 session_id、run_id、task_id 关联，敏感字段必须脱敏。
  - 对存储失败、恢复失败、Pending 过期、任务卡死、配额耗尽和索引滞后配置告警。
  - 提供健康检查和依赖状态检查，不在健康检查中执行高成本 LLM 推理。
- [x] **AGDOC-001** 更新 Agent Host API 文档 (`docs/agent-host-api.md`, `docs/agent-session-domain.md`)
  - 说明 Session 与 Run 的区别、session_id 复用规则和新建规则。
  - 补充 Conversation History 查询、消息写入时机、分页和幂等语义。
  - 说明 waiting_human / waiting_client 是 Run 中间态，不是最终对话消息。
  - 补充错误码、鉴权边界、并发限制和客户端重试建议。
- [x] **AGDOC-002** 更新架构与运维文档 (`docs/agent-host-operations.md`, `docs/agent-session-domain.md`, `.env.example`)
  - 更新 RuntimeFactory、AgentRuntime、SessionContextService、Conversation Repository、Run Store、Memory/RAG 的职责图。
  - 说明数据模型、索引策略、保留/删除策略、迁移步骤和备份恢复流程。
  - 说明单实例与多实例部署的锁、存储和后台任务要求。
  - 更新 .env.example、配置 Schema 和部署文档，所有新增配置必须有默认值、类型、范围和安全说明。
- [x] **AGREL-001** 定义分阶段发布与兼容策略 (`docs/agent-session-release-plan.md`, `docs/agent-session-domain.md`)
  - 先以独立 Conversation Store 和只读上下文组装能力上线，保持现有 Run API 和 HITL 协议兼容。
  - 再启用跨 Run 历史注入和摘要/记忆检索，提供配置开关和回滚路径。
  - 最后在稳定性指标达标后启用多 Agent 并行编排。
  - 新旧数据迁移必须可重复执行、可观测、可回滚；迁移期间不得覆盖或丢弃现有 waiting Run。
  - 每个阶段通过对应测试、文档和运维验收后再进入下一阶段。

### 实施约束与完成标准

- [x] **AGRULE-001** 所有实现必须遵循现有项目分层和扩展方向：Agent Host / Runtime / Agent / LLM Provider / Skill Registry / MCP Registry / RAG / Memory，不得在 HTTP Route 中堆叠编排逻辑或引入重复的插件执行框架。 (`tests/test_agent_host_boundaries.py`, `tests/test_runtime_initialization.py`, `docs/agent-session-domain.md`)
- [x] **AGRULE-002** 不得把跨 Run 会话连续性实现为复用旧 AgentRuntime、复用旧 RuntimeState 或恢复旧 MCP/Skill 运行时对象；必须通过持久化 Conversation、上下文组装和新的 Run Runtime 实现。 (`tests/test_runtime_initialization.py`, `tests/test_agent_runtime_cleanup.py`, `tests/test_session_context_assembly.py`)
- [x] **AGRULE-003** 不得把 Conversation History、Session Summary、Long-term Memory、Run Snapshot、Agent private_context 混为同一数据结构或同一生命周期。 (`tests/test_context_snapshot_quotas.py`, `tests/test_conversation_service_redaction.py`, `tests/test_memory_extraction_redaction.py`, `docs/agent-session-domain.md`)
- [x] **AGRULE-004** 所有 LLM 生成的计划、摘要、记忆和结构化输出必须经过 schema / policy 校验；模型输出不能直接授予权限或执行副作用。 (`tests/test_agent_plan_validation.py`, `tests/test_memory_extraction_policy.py`, `tests/test_session_summary_domain.py`, `tests/test_skill_run_scope.py`)
- [x] **AGRULE-005** 所有外部工具调用必须经过统一注册、授权、参数校验、超时、审计和必要的 HITL；不得因并行执行绕过现有安全机制。 (`tests/test_mcp_approval_replay.py`, `tests/test_tool_execution_authorization.py`, `tests/test_skill_run_scope.py`, `tests/test_client_execution.py`, `tests/test_mcp_protocol.py`)
- [x] **AGRULE-006** 所有新增持久化数据必须具备 schema version、归属校验、保留策略、敏感信息处理和迁移/恢复策略。 (`tests/test_context_storage.py`, `tests/test_agent_run_store_versioning.py`, `tests/test_sensitive_data.py`, `tests/test_session_deletion_service.py`, `docs/agent-host-operations.md`)
- [x] **AGRULE-007** 所有新功能必须提供单元测试、集成测试、负向安全测试和必要的故障注入测试；测试必须验证真实行为，不能只断言内部 mock 被调用。 (`tests/test_todo_guard.py`, `.github/workflows/ci.yml`)
- [x] **AGRULE-008** 新增或修改 API、配置、数据结构和运行行为时同步更新 README / 对应设计文档 / .env.example；不得让文档与实际接口行为不一致。 (`docs/agent-host-api.md`, `docs/agent-host-operations.md`, `docs/agent-session-release-plan.md`, `.env.example`)
- [x] **AGRULE-009** 任务只有在实现、测试、文档和验收全部通过后才能标记为完成；标记为 `[x]` 的任务必须在同一行引用实际存在的测试文件，以满足 `scripts/todo_guard.py` 的检查约束。 (`tests/test_todo_guard.py`, `.github/workflows/ci.yml`)

## S9. Multi-Agent Orchestration Integration（P1）

> 目标：将 S5 已完成的 DAG、Scheduler、Task Context、Pending、Aggregator、Resource Lock 和 Observability 基础模块接入真实 AgentRuntime 执行链路，使主 Agent 能够基于用户目标规划多个子任务，委派给已注册的子 Agent 并发执行，跟踪任务状态，处理等待/失败/重规划，最终由主 Run 统一汇总并提交回答。
>
> 范围约束：本阶段重点是编排闭环和现有模块集成，不重复实现 S5 已完成的基础设施。子 Agent 默认从当前 Run 已授权、已注册的 Agent 集合中选择；不得允许 Planner 通过模型输出任意创建 Agent、扩大权限或绕过 Registry。每个子任务属于当前 Run，不创建独立 Session 或顶层 Run。

### S9.1 编排领域服务与依赖装配

- [x] **AGORCH-001** 定义 Orchestrator 的领域接口与生命周期 (`tests/test_multi_agent_orchestrator.py`)
  - 新增独立 Orchestrator / MultiAgentOrchestrator 应用服务，明确输入、输出、状态和异常契约。
  - 输入至少包括 run_id、session_id、original_query、当前 ContextSnapshot、可用 Agent 描述、执行策略、LLM budget 和取消信号。
  - 输出至少包括最终 Task DAG、各 TaskResult、聚合结果、执行状态、重规划记录和可供 Run 提交的最终结果。
  - 定义 plan、validate、dispatch、wait、resume、aggregate、verify、replan、complete、fail、cancel 等阶段及合法转换。
  - Orchestrator 负责协调，不直接实现 Agent 的业务执行，不直接访问 HTTP Request/Response，也不绕过现有 Host Service。
  - 明确主 Agent 的直接完成、澄清和子 Task DAG 三种结果；简单任务由主 Agent 直接完成，不创建无意义的子 Task。
- [x] **AGORCH-002** 实现 Agent Task Dispatcher (`tests/test_agent_task_dispatcher.py`)
  - 根据 Task.agent_name 从当前 Run 的 Agent Registry / Runtime Agent 集合解析目标 Agent。
  - 校验目标 Agent 已注册、可用、允许被委派，并满足当前 Run 的授权策略。
  - 将 Task.input、只读 ContextSnapshot、任务级上下文和预算封装为明确的执行请求。
  - 将 Task 执行委派给现有 Agent 执行接口，统一转换为 TaskResult；不得让 Scheduler 直接依赖具体 Agent 实现类。
  - 明确 Agent 实例复用策略：并发 Task 不得共享非线程安全的可变 Agent 状态；需要隔离时由 Factory 创建 task-scoped execution instance，并在任务结束后清理。
  - Agent 不存在、创建失败、输入 schema 不匹配或 Agent 执行异常时，返回可归因的 Task 失败，不得静默切换到其他 Agent。
- [x] **AGORCH-003** 将 Planner 接入 Orchestrator (`tests/test_orchestration_planning.py`)
  - 从当前 Run 的用户目标、ContextSnapshot 和可用 Agent 能力目录生成结构化计划。
  - Planner 输出必须复用现有 Agent Plan / Task DAG schema 和 validator，不得维护第二套计划格式。
  - 在执行前完成 Agent allowlist、工具权限、任务数量、依赖关系、预算和输出 schema 校验。
  - 对无效计划执行有限次数修复；超过上限后 Run 明确失败，不得切换到旧 Agent loop，也不能执行未经验证的计划。
  - 记录原始计划、规范化计划、plan_version、计划生成模型和修复/拒绝原因。
  - 明确 Planner 无法可靠拆解或任务预算不足时的失败/澄清策略；无并行收益但属于耗时工作时仍允许创建单个子 Task。
- [x] **AGORCH-004** 将现有 TaskDAGScheduler 与 Dispatcher 组合 (`tests/test_orchestration_scheduler_integration.py`)
  - Orchestrator 将已验证 DAG 交给 TaskDAGScheduler，Scheduler 只负责依赖就绪判断、并发调度和任务生命周期，不承担 Agent 选择或计划生成。
  - 为 Scheduler 注入 Dispatcher 的统一 Task 执行回调及现有 Pending、Observability、ResourceLock 等依赖。
  - 确保每个 Task 仅被 dispatch 一次；重复调度、重试和恢复必须遵循 task_id / attempt_id 幂等语义。
  - 将 ready、running、waiting、succeeded、failed、skipped、cancelled 状态变化同步回 DAG 和 Run 级状态视图。
  - 验证 DAG 中互不依赖的任务确实并发运行，依赖任务仅在上游成功后启动。
- [x] **AGORCH-005** 在 RuntimeFactory 中装配编排依赖 (`tests/test_runtime_factory_orchestration.py`)
  - RuntimeFactory 创建 Run Runtime 时装配 Orchestrator、Planner、Dispatcher、TaskDAGScheduler、TaskResultAggregator 和必要策略服务。
  - 复用现有 Registry、LLM Provider、PermissionManager、Pending Registry、ResourceLock、Observability 和预算服务，不创建重复容器或平行权限体系。
  - 明确依赖生命周期：Run-scoped 对象随 Run 创建和释放；进程级共享服务不得持有某个 Run 的可变上下文。
  - 对 Orchestrator、Planner、Dispatcher、Scheduler 缺失或初始化失败提供 fail-fast；不得降级到旧 Agent loop。
  - 增加 RuntimeFactory 装配契约测试，确保创建出的 Runtime 可实际触发多 Agent 编排，而不只是存在依赖属性。

### S9.2 AgentRuntime 主执行链路集成

- [x] **AGORCH-010** 将 Orchestrator 接入 AgentRuntime 执行循环
  - 已将 AgentRuntime 所有 Run 入口收敛到主 Agent Orchestrator；Planner 直接完成、澄清或生成子 Task DAG，不再选择旧 Agent loop。
  - Planner 输入保留 original_query、当前轮输入和 ContextSnapshot；DAG 执行不再通过 current_agent 顺序切换。
  - 已覆盖主 Agent 直接完成、子 Task DAG、Pending/HITL、Run deadline、取消和 RuntimeStatus 终态。
  - 回归测试：`tests/test_runtime_orchestration_entry.py`、`tests/test_agent_host_api.py`
  - 调整 AgentRuntime._run_loop / 对应执行入口，使所有 Run 固定进入主 Agent Planner/Orchestrator；由 Planner 决定直接完成、澄清或创建子 Task DAG。
  - 不再把多 Agent 执行表达为简单切换 current_agent 的顺序循环；由 Orchestrator 管理一个 Run 内的多个 Task。
  - 将用户原始目标、当前轮输入和 ContextSnapshot 明确传递给 Planner，避免多轮执行中任务目标被中间 Agent 输入覆盖。
  - 保留 Run timeout、取消、HITL 和 RuntimeStatus 语义。
  - 简单对话由主 Agent Planner 直接完成；需要工具执行的请求仍通过已注册子 Agent 能力执行。
- [x] **AGORCH-011** 定义主 Agent 的委派决策策略（开发完成；剩余真实模型 Endpoint 评估归入测试/验收任务）
  - 已完成服务端 Agent allowlist：新增 `AGENT_ORCHESTRATION_ALLOWED_AGENTS`，并与主 Run 授权能力及 Agent available/delegable 状态取交集。
  - 回归测试：`tests/test_runtime_factory_orchestration.py`、`tests/test_runtime_orchestration_entry.py`
  - 已增加受信任的 `orchestration_policy` 请求字段：不提供执行模式选择，只允许请求缩小 Agent allowlist、降低 max_tasks 和并发上限；请求值只能收紧服务端策略。
  - Agent allowlist 与服务端 allowlist 取交集；Agent 仍须 registered、available、delegable。请求上下文中伪造的策略字段会先被清理，再由经过 schema 校验的顶层字段写入。
  - 新增 RunRequest schema 与 AgentRuntime 策略合并测试，覆盖额度 clamp、allowlist intersection 和客户端不能关闭服务端主 Agent 编排。
  - Planner 输出现在明确区分 direct completion 与 clarification_required；缺少关键输入时返回一个具体澄清问题，不伪造任务计划。
  - Runtime 将 Planner 的直接答案/澄清问题作为本次 Run 的 final_result 返回，不再丢弃 Planner completion 后继续执行 QA。
  - 新增 PlanOutput normalization 与 Runtime 入口测试，覆盖直接回答、澄清问题和不进入 QA fallback。
  - 新增 Host HTTP 契约测试：Planner clarification 作为唯一 assistant final message 写入 Conversation，Run 返回 completed，QA 不会重复执行。
  - 新增 PlanningAgent 直接回答/澄清输出元数据测试，验证 completed 与 clarification_required 语义不丢失。
  - 新增 plan_created/plan_revised/main_agent_completed 结构化事件，记录执行模式、稳定 reason_code、plan_version 和 task_count；不记录模型 reasoning 或用户 final_answer。
  - 已强化 Planner 决策约束：耗时且需要执行结果的工作必须委派，即使只有一个 Task；简单信息请求由主 Agent 直接完成，禁止人为拆分和重复工作。
  - 新增受限 decision_reason 字段并写入 Plan/直接完成结果元数据，未知值使用安全默认值；新增对应回归测试。
  - 修复 decision_reason 在 PlanningAgent → PlanOutput normalization → Orchestrator PlanRecord/快照链路中的丢失；结构化计划记录和 PlanRecord.to_metadata 现在保留经过白名单校验的决策原因，未知枚举不会进入审计元数据。新增标准化和持久化回归测试。
  - 新增真实模型评估 CLI：复用 PlanningAgent.SYSTEM_PROMPT，对 OpenAI-compatible endpoint 执行直接回答、澄清、独立并行和依赖计划用例；使用 AgentPlanValidator 校验计划结构、依赖拓扑和并行宽度，并将原始模型响应及判定写入 JSONL。新增 8 个评估场景和运行文档。
  - 评估 CLI 单个 Endpoint 请求失败时会记录该场景的 request_error 并继续执行剩余场景，最终保留完整 JSONL 报告；新增失败场景不中断整轮评估的回归测试。
  - 测试验收：真实模型 Endpoint 的 8 场景评估尚未执行，归入 AGTEST-REAL-PLANNER；fixture 单测不计入真实模型评估。
  - 明确由主 Agent / Planner 何时拆分任务、何时直接执行、何时请求澄清。
  - 根据任务可分解性、依赖关系、预期收益、延迟、token 预算和并发配额决定是否并行。
  - 禁止仅因存在多个可用 Agent 就无条件启动多个子 Agent。
  - 允许用户请求、服务端策略或 Agent 配置限制可用 Agent、最大子任务数和最大并行度。
  - 将委派决策原因写入可审计的结构化事件，不向普通用户暴露内部 Prompt 或敏感策略。
- [x] **AGORCH-012** 建立子 Agent 输入与结果回传协议 (`tests/test_agent_task_dispatcher.py`, `tests/test_agent_task_context.py`, `tests/test_orchestration_security.py`)
  - 每个子 Agent 仅接收完成任务所需的输入、只读共享快照和最小必要的任务背景。
  - 将 task_context、private_context、上游 TaskResult 引用和输出 schema 作为明确的类型化数据传递。
  - 禁止多个子 Agent 并发修改 RuntimeState.context、Conversation 或同一个可变 private_context。
  - Dispatcher 将 Agent 原始结果规范化为 TaskResult，记录 task_id、agent_name、status、output、引用、错误和执行元数据。
  - Orchestrator 决定哪些结果进入后续任务上下文或最终聚合；不允许子 Agent 自行提交最终 assistant message。
- [x] **AGORCH-013** 实现多 Agent 结果聚合与最终提交闭环（开发完成；剩余故障矩阵执行归入测试/验收任务）
  - 已集成 TaskResultAggregator：校验 TaskResult 身份、引用、输出 schema、重复引用和可选 quality_evaluator；区分必需/可选任务失败。
  - 已实现有限输出验证修复：retryable 的 schema/quality 失败可按 max_validation_repairs 重试；失败后再按 max_replans 重规划，预算与 Run deadline 共享。
  - 已通过 RunFinalResultRegistry.finalize_once 保证最终结果幂等；Host 复用 Conversation Service 的 assistant message 持久化路径和 run-scoped idempotency key。
  - 新增 `tests/test_run_final_result_registry.py`：覆盖 finalizer 失败后的重试、并发 finalize_once 只运行一次 finalizer、非 READY 聚合不得提交。
  - 新增 Host 级回归测试：最终 Conversation 消息首次持久化失败返回 503，随后同一 Idempotency-Key 重放可补写消息且只产生一条 assistant message。
  - 回归测试：`tests/test_runtime_orchestration_entry.py`、`tests/test_runtime_factory_orchestration.py`、`tests/test_agent_host_api.py`、`tests/test_run_final_result_registry.py`
  - TaskResultAggregator 现支持同步/异步 quality_evaluator；验证分数必须是有限的 [0,1] 数值，拒绝 NaN、Infinity、bool、字符串和越界值，防止无效分数绕过阈值。
  - 新增回归测试覆盖异步验证器成功、无效分数拒绝；RuntimeFactory 已通过开关将注册的 VerificationAgent 接入聚合器。
  - 已接入可选 VerificationAgent：`AGENT_ORCHESTRATION_VERIFICATION_ENABLED=true` 时对每个成功 Task 输出执行语义验证，分数由 `AGENT_ORCHESTRATION_MIN_QUALITY` 控制；验证调用复用 Run LLM budget，验证失败返回 0 分进入现有验证修复/重规划策略。
  - 默认关闭，避免改变现有延迟和 LLM 预算；启用时若 VerificationAgent 缺失则 Runtime 装配失败。
  - 已新增 RuntimeFactory 装配测试覆盖启用/默认关闭、原始目标上下文与质量阈值。
  - 验证预算耗尽现在归类为 infrastructure/block，禁止通过重规划反复消耗已耗尽预算；新增聚合器与 TaskFailurePolicy 回归测试。
  - Host 最终消息写入失败后的幂等重放恢复已由 `tests/test_agent_host_api.py` 覆盖。
  - 新增 final-message outbox：先将 `final_message_pending` 持久化到 Run Store，再使用稳定的 Conversation idempotency key 写入；Host 重启或 append acknowledgement 丢失时按 key reconcile，避免已完成 Run 丢失最终消息或重复写入。
  - 新增 `tests/test_run_final_result_registry.py`：覆盖 finalizer 协程被取消后，Run registry 不写入半成品结果，后续幂等重试仍可成功。
  - VerificationAgent 执行异常不再伪装为 SUCCESS；Factory 将缺失验证报告视为 verification_execution_failed，预算异常单独归类为 verification_budget_exhausted，两者均 block 而非触发无意义重规划。
  - 新增 VerificationAgent 错误状态、聚合器异常分类和 TaskFailurePolicy 阻断测试。
  - 新增 final-message reconciliation：Run Store 恢复快照缺少 final_message_id 时，先按 Session/owner/run-scoped idempotency key 查询 Conversation，恢复已提交消息引用，避免把已提交消息再次当作未提交。
  - 新增恢复快照丢失 final_message_id 的回归测试，验证消息引用可恢复且不会重复创建消息。
  - 新增 Host 级故障交错测试：Conversation final message 已写入、Run Store 随后保存失败，客户端使用原 Idempotency-Key 重放后恢复成功，且只保留一条 assistant message。
  - 新增 Host shutdown + Run Store 恢复交错测试：最终 assistant message 已写入，但最终快照和 shutdown 快照均保存失败；新 Host 从旧 running 快照恢复为 interrupted/failed，再使用原 Idempotency-Key 重放时找回已存在的 final_message_id，不创建第二条消息，也不把 Run 错误改判为 completed。
  - 修复 Conversation append 失败后的恢复数据丢失：当 Run 已 completed 但 final_message_id 尚未提交时，Run Store 在 CONVERSATION_MESSAGE_MAX_BYTES 限制内保留经过脱敏的 final_result；消息提交成功后仍只保留 final_message_id，不重复存储最终正文。
  - 新增 Host 级测试覆盖 Conversation append 失败、shutdown、Host 重启和幂等重放；另覆盖 append 已提交但确认响应丢失的未知结果，恢复时通过 idempotency key 找回原消息，不重复 append。新增 Run Store 单元测试覆盖未提交结果保留、超限结果丢弃及已提交消息正文不重复存储。
  - 新增 Host shutdown 与正在执行的 Conversation append 并发交错测试：shutdown 先持久化尚未提交的 final_result，append 随后提交但 Run Store 最终写入失败；恢复后通过幂等键关联已提交消息，不重复写入。
  - 所有必需 Task 进入终态后，由现有 TaskResultAggregator 按计划和输出 schema 聚合。
  - 明确部分成功、可选任务失败、必需任务失败、结果冲突和缺失输出的处理策略。
  - 对需要验证的结果调用配置的 Verification Agent 或验证器，并限制验证轮数和预算。
  - 验证失败时按策略有限重试、重规划或终止，不允许无限循环。
  - 仅由 Orchestrator 将 Run 置为 completed，并通过现有 Conversation Service / 最终结果提交路径写入唯一 assistant message。
  - 聚合或最终消息持久化失败时复用现有幂等和补偿机制，避免重复回复或 Run 状态与 Conversation 不一致。

### S9.3 Pending、恢复、失败与动态重规划

- [x] **AGORCH-020** 将并行 Pending 状态接入 Run 生命周期（开发完成；剩余生命周期回归归入测试/验收任务）
  - 已支持通过 pending_id / execution_id 定位同一 Run 内任意 Pending，不再只能处理当前 UI 投影的第一个 Pending；保留各 Task 的原始 pending kind 和权限验证。
  - 已向 Run 状态投影全部 pending_tasks，并覆盖多个 Human Pending 乱序恢复、多个 Client Pending 独立回传及 Human/Client 混合等待。
  - 回归测试：`tests/test_runtime_orchestration_entry.py`
  - Run 投影现按 task_id/pending_id 对照 Pending Registry 快照和 expires_at：过期 Pending 显示为 failed/pending_expired，Host 中断时遗留的 claimed Pending 显示为 failed/pending_interrupted；cancelled Pending 显示为 cancelled。
  - 多 Pending 中只将过期/中断的对应 Task 标记为失败投影，仍有效的 Pending 保持 waiting；全部 Pending 失效时 Run 投影收敛为 failed。已覆盖运行中 Runtime 和 Host 重启后 runtime_state-only 的投影测试。
  - AgentRuntime 在 live resume 和 Host recovery 时都会将 expired/cancelled/中断 claimed Pending 对应的等待 Task 同步为 FAILED/CANCELLED DAG 状态，并刷新 Pending 快照。
  - 新增 Host HTTP 级多 Client Pending 回归测试：同一 Run 的两个独立 Task 分别等待客户端执行，先回传任意一个 execution_id 后另一个 Pending 仍保持等待；第二个回传后 Run 聚合完成且仅提交一条 assistant message。
  - 恢复某个仍有效 Pending 前先对同 Run 的所有 Pending 做状态对账；过期 Task 不会被重新执行，其他有效 Pending 保持等待。所有 Pending 均失效时，过期回调会触发 DAG 收敛；存在有效 Pending 时，恢复后继续调度其他 READY 分支。
  - 已保留 completed Pending 的原 decision_id，在 Host 恢复后允许 secondary Pending 通过原 decision/result fingerprint 幂等重放，并恢复已保存的 Task outcome。
  - 新增 Orchestrator 单元测试、Runtime snapshot 恢复测试和 live Runtime 过期对账测试，覆盖过期、中断写入 uncertain、有效 Pending 隔离和 completed Pending replay。
  - Host Runtime 重建后会重新绑定 Orchestrator/Dispatcher/ResultAggregator，避免恢复的 Runtime 只有状态快照而缺少编排执行服务。
  - 新增 Host HTTP 端到端测试：两个 Task 同时等待人工决策，先恢复一个并持久化，再重启 Host，恢复另一个；验证已完成 Task 不重跑且最终结果只提交一次。
  - 新增 Run Store recovery regression：全部 Pending 过期后，重启恢复投影将所有对应 Task 置为 failed/pending_expired，Run 与 orchestration 状态均收敛为 failed。
  - 新增 Host 重启后读取 Run 的回归测试：全部 Pending 过期时，将 Run/Task 终态、Pending Registry 快照和 stored response 一并持久化，并验证再次重启仍保持 failed 且不残留待处理 Pending。
  - 当子 Agent 进入 waiting_human 或 waiting_client 时，保留对应 task_id、pending_id、agent_name 和执行位置。
  - 一个 Task 等待授权或客户端执行时，其他无依赖且已授权的 Task 可按策略继续执行。
  - Run 状态必须表达仍在运行、存在等待任务、全部等待或已终止等情况，避免单个 Pending 错误地冻结或完成整个 DAG。
  - Host decision / client-result 回调只恢复对应 Task，再由 Scheduler 继续推进可执行任务。
  - 多个 Pending 同时存在时，逐一验证授权、幂等、过期、取消和跨 Task 隔离。
- [x] **AGORCH-021** 实现 Orchestrator 的暂停与恢复（实现完成；剩余 CI / 恢复故障矩阵验证归入测试/验收任务）
  - 已增加版本化 DAG、Pending 记录、成功 TaskResult 输出和 LLM/Tool 预算快照；恢复时重新构造 Orchestrator/Dispatcher，恢复已用预算、plan/replan/validation 次数和原 Run 剩余 deadline。
  - 中断中的 claimed 写操作按 uncertain 处理；旧版缺少预算快照时 fail closed，避免通过重启重置额度。
  - 回归测试：`tests/test_agent_task_pending.py`、`tests/test_agent_task_dispatcher.py`、`tests/test_orchestration_planning.py`
  - 已新增 Host HTTP 端到端恢复测试：两个独立 Task 同时等待人工决策，先恢复一个并持久化，重启 Host 后恢复另一个，验证完成的 Task 不重跑。
  - 已覆盖 Host 重建后重新绑定 Orchestrator/Dispatcher/ResultAggregator，以及不兼容 Runtime snapshot schema 的 fail-closed 回归测试。
  - 新增 Host HTTP 故障注入：Host 重启后 Agent factory 不可用时，恢复请求返回 409 并持久化 failed 状态，不留下可重试的半恢复 Runtime。
  - 新增 Host HTTP 权限撤销测试：Pending 创建时具备 filesystem，Host 重启后权限被撤销，Client result 回调返回 403 且 Pending 保持 waiting_client。
  - 最新 CI 回归修复：Shared Redis 幂等查询兼容 Run Store 的 canonical `response` 快照字段；补齐输出修复测试所需 input schema；Worker directory 保留 registered_at；Worker 转发测试补充 ASGI app scope。
  - 新增同一 Run 两个并发 decision 请求的恢复锁竞争测试：只创建一个恢复 Runtime、只执行一次恢复 Agent，并通过原 decision_id 幂等返回同一 completed 状态。
  - CI run #2222 曾出现 54 项失败、1143 项通过；PR #104 后 run #2223 下降到 25 项失败。当前修复分支继续处理工具 fencing key、Run capability denial、输出验证重试、Pending 恢复/过期、决策与客户端结果幂等重放、Conversation ack-loss reconciliation 和 Host shutdown/cancellation 测试；新增安全错误位置日志以定位剩余 Runtime resume/finalize AttributeError。
  - PR #105、#106、#108、#109、#111、#112、#113、#114、#115、#116、#117 已合并。PR #115 的 CI run #2248 中，Runtime client-Pending resume 已通过；Host 多 Pending 测试 Agent 需要消费 last_client_execution，取消清理需统一清空 orchestration_pending_tasks。Conversation 重放计数与 foreground snapshot 失败注入已在 PR #116 调整。output-validation repair 仍需根据新增诊断确认真实状态。
  - 实现已完成；剩余 targeted suite / CI 回归执行及问题修复归入测试/验收任务，不作为功能开发未完成项。
  - Run 进入 waiting_human / waiting_client、服务关闭或达到可恢复检查点时，持久化 DAG、plan_version、Task 状态、TaskResult 引用、Pending 关联和必要的恢复元数据。
  - 恢复时重建 Orchestrator、Dispatcher 和 Agent 执行环境，不序列化或复用旧 Python Agent、MCP transport、client/process 等运行时对象。
  - 只恢复允许恢复的 Task；对 running 状态的外部副作用先检查幂等执行记录或不确定状态，不得直接盲目重放。
  - 对 schema 版本不兼容、Agent 不可用、授权撤销、Pending 过期和结果引用丢失提供安全失败路径。
  - 保证同一 run_id / task_id 不会被重复恢复并发执行，遵循当前单实例部署约束和现有 Run lock 机制。
- [x] **AGORCH-022** 定义任务失败后的依赖处置与重规划（开发完成；剩余失败分类与重规划场景执行归入测试/验收任务）
  - 已通过 TaskFailurePolicy 区分 retry/skip/block/partial-success/replan；Orchestrator.replan 保留成功结果，只生成未完成必需任务，并检查剩余任务数、超时和尝试预算。
  - 已新增 Runtime 入口级重规划测试，覆盖 Provider 故障重试耗尽后重新规划，验证已成功任务不重复执行。
  - 回归测试：`tests/test_task_failure_policy.py`、`tests/test_multi_agent_orchestrator.py`、`tests/test_runtime_orchestration_entry.py`
  - 新增 Runtime 集成测试：Provider 故障触发重规划，新计划中的 Task 再次进入 Human Pending；批准后恢复该 Task，不重跑已成功分支，也不重置 LLM request / ToolCall 预算。
  - 新增 Host restart 集成测试：在 replan 后的 Pending 阶段重启 Host，验证 plan/replan 状态、已完成结果和 LLM/ToolCall 已用额度均恢复，批准后仅执行待恢复 Task。
  - Host 重启恢复覆盖已完成；新增重规划期间再次 Pending 的取消与超时交错测试：取消只终止未完成替代任务并清空 Pending；Pending 到期后 Run 失败关闭，不重跑已完成分支，也不重置 LLM/ToolCall 预算。
  - 区分可重试错误、不可重试错误、权限拒绝、用户拒绝、客户端离线、Provider 故障和外部副作用结果未知。
  - 根据 Task 必需性和 DAG 依赖关系决定 retry、skip、block、cancel、partial-success 或 replan。
  - 重规划必须基于当前未完成任务、已完成 TaskResult 和剩余预算，不得重复执行已确认成功的副作用任务。 已修复重规划 attempts 预算漏计已启动后被取消的 Task；取消不等于零消耗，新增回归测试覆盖预算耗尽时必须拒绝重规划。
  - 新计划必须重新执行 schema、Agent allowlist、权限、预算、DAG 环检测和任务数量校验。
  - 限制重试次数、重规划次数、总执行时间和总预算，并记录每次变更的原因及前后计划版本。
- [x] **AGORCH-023** 统一 Run 取消、超时和资源清理（开发完成；剩余取消/超时/副作用不确定场景执行归入测试/验收任务）
  - 新增 AgentRuntime.cancel()，取消整个 Orchestrator Run，而非只取消触发取消操作的单个 Pending Task；同时清空全部 Pending 投影。
  - Host/Runtime cleanup 继续通过 cancel_execution、cancel_run 和 aclose 传播取消；Run deadline 在调度、恢复和重规划聚合阶段持续生效。
  - 新增 Pending Run 整体取消和活跃 Task deadline 测试：`tests/test_runtime_orchestration_entry.py`
  - 新增 AgentRuntime cleanup timeout 配置点（默认 10 秒），同步 MCP close/stop_all、异步 MCP aclose 和 Skill aclose 均受限时保护；MCP 超时写入 runtime_cleanup_errors 后继续清理其他资源。
  - 新增同步 MCP cleanup 阻塞注入测试，验证超时后 Runtime 仍进入 closed 状态并保留清理错误。
  - 新增 Host shutdown 回归测试：同时取消并 drain 多个 background Run，再逐个 await Runtime.aclose，确保所有 Runtime 均关闭且后台任务表清空。
  - 新增 SkillRegistry 异步 aclose 阻塞注入测试，验证超过 cleanup timeout 后记录错误并继续结束 Runtime 清理。
  - 新增 Host 级恢复后取消测试：多个 Pending 一并取消，claimed 写操作保留 `side_effect_uncertain`，不会被错误显示为普通取消或允许重试。
  - 修复 Host 对 live Runtime 的取消路径：先调用 `AgentRuntime.cancel()`，确保非编排 Pending 也被清理，再关闭 Runtime；新增 Host API 回归测试验证 Pending 投影清空且保持既有 failed 终态 API 契约。
  - 新增 Host 级并发取消与外部副作用提交边界测试：background Run 正在执行 non-idempotent write 时发起取消，Host 等待 Agent cleanup，Task 标记为 cancelled/side_effect_uncertain，Run 保持 failed API 终态且清空 Pending 投影。
  - 修复 Run Task 被取消先行标记为 failed 时的清理竞态：后续 Host cancel 仍清空 human/client/orchestration Pending 投影，并保留原有 failed 终态。
  - Run cancel、deadline、Host shutdown 和 Runtime cleanup 均传播到 Orchestrator、Scheduler 和所有子任务。
  - 取消流程等待子任务退出并释放 task-scoped Agent、锁、MCP/Skill 资源和回调。
  - 已发生或状态未知的外部副作用必须保留结果记录，不得因协程取消将其标记为未执行。
  - 单 Task 超时只按失败策略影响其依赖分支，不无条件取消无关任务。
  - 对清理超时和无法确认的副作用记录可观测错误，并保持 Run 终态语义一致。

### S9.4 API、事件与客户端可见状态

- [x] **AGORCH-030** 定义 Run / Task 的状态投影 (`tests/test_agent_run_store_versioning.py`, `tests/test_agent_host_api.py`)
  - 将 DAG 执行状态映射为现有 Agent Host Run 状态，不向 API 直接暴露内部可变对象。
  - 提供经过脱敏和授权过滤的任务摘要：task_id、agent_name、状态、进度、开始/结束时间和安全错误摘要。
  - 明确哪些字段仅管理员/调试权限可见，普通客户端不得读取 private_context、内部 Prompt、工具凭证或其他 Agent 的私有数据。
  - 对部分成功、等待授权、等待客户端和重规划中的 Run 定义稳定状态语义。
- [x] **AGORCH-031** 将 Task 生命周期事件接入现有流式输出与观察接口 (`tests/test_agent_task_observability.py`, `tests/test_runtime_orchestration_entry.py`, `tests/test_agent_host_api.py`)
  - 复用现有 stream callback / Host event 协议输出 plan_created、task_started、task_waiting、task_completed、task_failed、plan_revised 和 run_completed 等事件。
  - 事件包含 run_id、task_id、agent_name、event_id、时间和必要的安全摘要。
  - 事件顺序、重复投递和断线重连必须有明确语义；不得将内部思维链或隐藏 Prompt 作为事件内容。
  - 保持现有客户端不识别新事件时的兼容性，并更新事件 schema。
  - 将任务事件与 TaskObservability / Trace 关联，避免重复建设独立日志体系。

### S9.5 安全边界、配额与运行策略

- [x] **AGORCH-040** 固化子 Agent 委派权限边界
  - Planner 只能选择服务端 allowlist 中可用且可委派的 Agent；模型输出不能注册 Agent、创建 capability 或扩大 Run 权限。
  - Orchestrator 与 Dispatcher 双重校验 tool-backed Task 的 capability_id、tool_name、kind、permission 和 capability aliases；拒绝缺失、错配或提权的绑定。
  - Run 授权按 capability ID/name/alias/permission 匹配；派发时重新检查 PermissionManager，支持权限撤销和 Human approval。
  - ContextSnapshot、依赖输出和工具结果按不可信数据处理；只传递成功的直接依赖结果，校验 Run/Task/result_ref 身份和输出大小。
  - private_context 按 Agent 隔离；跨 Run/Task result_ref 和恶意依赖输出均有负向测试。
  - 回归测试：`tests/test_agent_task_dispatcher.py`、`tests/test_agent_task_context.py`、`tests/test_orchestration_security.py`、`tests/test_multi_agent_orchestrator.py`、`tests/test_runtime_factory_orchestration.py`、`tests/test_runtime_orchestration_entry.py`
- [x] **AGORCH-041** 将多 Agent 资源预算落实到真实调度入口（开发完成；剩余多实例运行验证归入测试/验收任务）
  - 已将 LLM request/token/cost 与 tool-call 使用量写入版本化 orchestration recovery snapshot；恢复时校验原 Run 的预算上限并恢复已用额度，禁止通过 Host 重启重置预算。
  - 已持久化 plan_version、replan_count、validation_repair_count；恢复后继续受原重规划/验证次数限制。
  - 已完成 per-agent concurrency 限制：普通调度和 Pending 恢复使用同一 Run policy；Planner 与 Agent 复用同一 Run 的 LLM budget 和 model router。
  - ToolCallBudget 在 initialize_run 时重置一次，覆盖所有委派 Agent、重试和后续重规划；新增 LLM request/token/cost 与工具预算跨重规划测试。
  - 新增真实 Orchestrator → Dispatcher 并行执行回归：两个独立子 Agent 通过 Dispatcher 注入同一 Run LLMCallBudget，并发调用后共享 request/token 计数；当 Run request 上限为 1 时，两个并行 Agent 竞争同一预算，仅允许一个调用成功，另一个因预算耗尽失败（`tests/test_multi_agent_orchestrator.py`）。
  - 现有 admission scope：每个 API client 默认最多 4 个活动 Run、每个 Session 最多 1 个活动 Run、全局默认 64 个活动 Run；Task/LLM 全局并发默认进程级，可通过 `GLOBAL_CONCURRENCY_BACKEND=redis` 共享；Run 内 request/token/cost/tool-call 预算独立。
  - 回归测试：`tests/test_agent_task_dag_scheduler.py`、`tests/test_multi_agent_orchestrator.py`、`tests/test_runtime_factory_orchestration.py`、`tests/test_run_budget_recovery.py`、`tests/test_llm_call_budget.py`、`tests/test_tool_call_budget.py`、`tests/test_scoped_quota_ledger.py`、`tests/test_agent_host_api.py`
  - 新增并行 Pending 恢复并发测试：同一 Agent 的多个 Pending Task 同时获批时仍受 per-Agent semaphore 限制，且不依赖全局并发限制来掩盖问题。
  - 修复 DAG ready-batch 选择偏差：当批次上限较小时，不再让同一 Agent 的排队任务占满整个批次并阻塞其他 Agent；新增吞吐公平性回归测试。
  - 新增 per-user/per-Session request、token、cost、tool-call 配额，按固定窗口累计；LLM request 先预留 prompt+max output token 和估算 cost，成功后按实际 usage 结算，失败时保留 request 与 prompt token 用量。
  - 新增 InMemoryQuotaLedger 与 RedisQuotaLedger；Redis Lua 在单次原子操作中同时校验 user 和 Session scope，避免多进程并发超额；Redis 后端不可用时 fail closed。
  - Runtime 初始化和 Host 恢复均按 owner_id/session_id 绑定同一 quota scopes；Planner、委派 Agent 和 ToolCallBudget 共享对应 ledger。
  - 新增 quota 原子性、settlement、失败请求、LLM/ToolCall 接入、Redis Lua 调用及 Runtime scope 回归测试。
  - 新增可选 Redis LeaseLockManager：Session acceptance lock 与 MCP/REST/Skill resource lock 共用带独立资源键的租约，包含 owner token、TTL 自动续租、token-safe release 和递增 fencing token；配置 `RESOURCE_LOCK_BACKEND=redis` 启用，默认仍为 memory。
  - CallableToolAgent 在写操作调用 provider 前校验 fencing token，并要求 provider 显式声明 `provider_fencing="atomic"` 且实现 `execute_fenced`；缺少声明或执行器时 fail closed，不回退普通写调用。MCP 可通过 `x-agent-fencing: atomic` 声明，HTTP/stdio transport 将 resource key、token 和可选 operation ID 通过 `_meta.agent_fencing` 传递。Provider 仍必须在副作用提交边界原子比较 token 并与写操作同事务提交；第三方 Provider 的事务级 conformance 属于 AGTEST-PROVIDER-FENCING，不属于 Host 功能开发。 Figma REST 内置写操作没有下游原子 fencing 能力声明，因此 Redis resource lock 模式下明确 fail closed；新增测试验证不会调用 Figma REST client。 新增回归测试覆盖 fencing capability 变化导致 tool identity fingerprint 变化，以及拒绝未知 provider_fencing 声明。 已新增 `docs/provider-fencing-contract.md` 和 `tests/test_callable_tool_agent_fencing.py`，覆盖 Host 侧 token 校验、声明/执行器缺失时 fail closed、token/context 传递及上下文恢复；第三方 provider 的真实事务 conformance 仍需逐个完成。
  - 已实现并接入 Redis active Run lease：通过 Redis ZSET/Lua 原子执行 per-client/global 并发上限校验、租约过期清理、续租和释放；Host 创建时保留租约，活动期间持续续租，终态释放，Host 启动时恢复 waiting Run 的租约。配置 `RUN_ADMISSION_BACKEND=redis` 启用，要求持久化 Run Store。
  - 已新增 RedisRunStore per-Run Redis snapshot backend，使用 Lua CAS version 防止 stale snapshot writer 覆盖新版本；每条 Run 独立 key，session_latest 通过独立 metadata record 保存；配置 `AGENT_RUN_STORE_BACKEND=redis`、`AGENT_RUN_STORE_REDIS_PREFIX`，共用 `REDIS_URL`。Host 的 JSON file backend 保持默认兼容。
  - 已接入 Redis idempotency reservation：以 owner_id/session_id/idempotency_key 为 scope，Lua 原子预留 fingerprint；重复请求区分 in-progress、已接受 Run 和 fingerprint mismatch，成功接受后绑定 run_id，失败时 token-safe release；共享 Run Store lookup 可从 Redis 恢复匹配的 Run。配置 `RUN_IDEMPOTENCY_REDIS_PREFIX`、`RUN_IDEMPOTENCY_RESERVATION_LEASE_SECONDS`。
  - 已新增 Redis Client Registry backend：registration、capabilities、heartbeat、disconnect、online/expiry 状态使用 Redis 共享；heartbeat 与过期转 offline 由 Lua 原子执行，过期客户端必须重新注册。配置 `RUN_CLIENT_REGISTRY_REDIS_PREFIX`。
  - 已新增 Redis lease-based global semaphore，接入 `MAX_AGENT_TASK_CONCURRENCY_GLOBAL` 与 `MAX_LLM_CONCURRENCY_GLOBAL`；通过 Lua 原子 acquire、renew、release，活动期间续租，配置 `GLOBAL_CONCURRENCY_BACKEND=redis`、`GLOBAL_CONCURRENCY_REDIS_PREFIX`、`GLOBAL_CONCURRENCY_LEASE_SECONDS`，默认仍为 memory。
  - 已增加 version-aware shared Run/Session refresh：Run read、context metadata、Session latest、Run ownership lookup 和 Session deletion 会读取较新的 Redis snapshot；HTTP Run/Session 请求先解析 owner 并转发，若内部/local 路径仍遇到非本地 running Run，则 fail closed，不在本地重建并修改远端活动 Runtime。
  - 当 `AGENT_RUN_STORE_BACKEND=redis` 且 `RESOURCE_LOCK_BACKEND=redis` 时，Session acceptance 和 Run mutation 使用 Redis resource lease；进入临界区后重新读取共享 Run snapshot，fencing token 在进入时校验，避免等待锁期间使用旧状态。
  - 当前 Redis Run Store、idempotency reservation、Client Registry、Task/LLM global concurrency、Run/Session read refresh 和 mutation locks 已接入；Redis Runtime worker directory 使用 token-safe registration/heartbeat/release 租约，并将 accepting worker ID 写入 Run snapshot。已修复 File Run Store 下 worker lifecycle 字段未初始化的问题，并实现 active Run owner forwarding 和跨实例 idempotency replay；多实例注册要求五个共享 backend 全部为 Redis。真实多进程故障注入归入测试/验收任务；Live Runtime ownership transfer 和 owner 丢失后的 active Task takeover 独立列为开发任务 AGHOST-001。

- [x] **AGORCH-042** 历史版本曾实现策略开关和降级路径；其产品语义已由 AGMAIN-005 移除。服务端仅保留 Agent allowlist、并发、预算等安全限制，不再允许关闭委派或回退旧 Agent loop。

### S9.6 集成测试、端到端验收与文档

- [x] **AGORCH-050** 增加 Planner → Orchestrator → Dispatcher → Scheduler 集成测试
  - 已新增真实 Planner/Orchestrator/Dispatcher/Scheduler pipeline 测试：两个无依赖 Agent 并行，第三个 Task 等待依赖成功并消费结构化输出。
  - 已覆盖 Agent registry 缺失/不可用、输入 schema 错误、执行异常、工具 capability 校验、主 Agent 直接完成和单个耗时 Task 委派。
  - 已覆盖失败 Task 的重试/重规划路径；测试验证真实并发、Task 状态和最终聚合结果。
  - 使用真实 DAG / Scheduler / Dispatcher 协作验证两个及以上无依赖子 Agent 并行执行。
  - 验证存在依赖的任务严格等待上游成功，并能消费上游结构化结果。
  - 验证 Agent Registry 解析、Agent 不存在、Agent 初始化失败、输入 schema 错误和执行异常。
  - 验证简单请求由主 Agent 直接完成；单个耗时操作产生一个子 Task；无法拆解的短任务不会无意义地产生子任务。
  - 测试应验证真实执行结果、并发行为和状态变化，不仅断言 mock 被调用。
- [x] **AGORCH-051** 增加 AgentRuntime / RuntimeFactory 端到端测试
  - 已通过 RuntimeFactory 创建 Runtime，并由 AgentRuntime.execute 自动触发 Planner→Orchestrator→Dispatcher→Scheduler。
  - 验证多 Task 聚合为一个 final_result，Host 只持久化一条最终 assistant message；同一 Session 的连续 Runs 使用独立 Dispatcher、PendingRegistry 和私有上下文。
  - 从现有 Run 创建入口提交用户目标，验证 RuntimeFactory 装配并由 AgentRuntime 实际触发多 Agent 执行。
  - 验证多个 TaskResult 被聚合为一个最终结果，Conversation 只写入一条最终 assistant message。
  - 验证 task_context/private_context 隔离和 ContextSnapshot 一致性。
  - 验证 Run 状态、Task 状态、Pending 和 Conversation 结果之间的一致性。
  - 验证多轮 Session 连续对话不会将前一 Run 的临时 Task 状态或 Agent 私有上下文带入新 Run。
- [x] **AGORCH-052** 增加 Pending、故障恢复和失败注入端到端测试
  - 已覆盖多个 waiting_human / waiting_client Task 独立恢复、一个 Task 等待期间其他独立分支继续执行、依赖下游保持阻塞。
  - 已覆盖 Run 取消、Task deadline、Pending 重复回调、Host 重启恢复、Run 幂等、客户端离线、Provider timeout/retry/replan、外部副作用 uncertain 和最终消息去重。
  - partial-progress 集成测试验证：T1 等待人工批准时，T2/T4 完成，依赖 T1 的 T3 保持阻塞；批准后只恢复 T1/T3，不重跑已完成任务。
  - ResourceLockManager 在 Provider 异常和 Task cancellation 后释放锁；Host 恢复失败会持久化失败状态并清理 Runtime 资源。
  - 回归测试：`tests/test_runtime_orchestration_entry.py`、`tests/test_agent_host_api.py`、`tests/test_task_failure_policy.py`、`tests/test_resource_lock_manager.py`、`tests/test_agent_task_dag_scheduler.py`
  - 覆盖两个或更多 Task 同时 waiting_human / waiting_client，并分别恢复正确 Task。
  - 覆盖一个 Task 等待期间其他独立 Task 完成，以及依赖该 Task 的下游任务保持阻塞。
  - 覆盖 Run 取消、Task 超时、Provider 断连、MCP 失败、客户端离线、进程重启和恢复。
  - 覆盖重试、部分成功、必需任务失败、重规划、重复回调和外部副作用不确定状态。
  - 验证资源锁释放、后台协程退出、幂等性和无重复最终消息。
- [x] **AGORCH-053** 增加多 Agent 安全与配额测试（测试用例已实现；剩余执行和覆盖率验收归入测试/验收任务）
  - 已覆盖 Planner Agent allowlist、工具 capability/permission 边界、跨 Run/Task result_ref、private_context 隔离、Prompt Injection 与权限撤销。
  - 已覆盖 max_tasks、Run/Agent/global concurrency、Run LLM request/token/cost、ToolCallBudget、deadline、重试和重规划次数限制。
  - 新增 LLM budget enforcement 测试：provider 失败仍消耗 request quota，token/cost reservation 在调用前执行，模型 allowlist 不能绕过。
  - 已实现 per-user/per-Session request/token/cost/tool-call 固定窗口配额，支持 Redis Lua 原子多 scope 预留；新增跨 Run 独立预算共享同一用户/Session 配额，以及 12 个并发 Run 竞争单一 request quota 的回归测试。
  - 已将成功 Task 的输出 schema/quality 修复从普通 Task retry_count 中分离，继续由独立 validation_repair_count 限制；新增 max_attempts=1 时仍允许一次受控输出修复的回归测试，并锁定 retry_count 表示已发生失败尝试的总次数。恢复态 Orchestration 异常现在也会记录 multi_agent_failed 决策。
  - 验证 Planner 不能调用 allowlist 之外的 Agent 或扩大工具权限。
  - 验证子 Agent 无法读取其他 Task 的 private_context 或未授权结果。
  - 验证任务数量、并发度、LLM token、工具调用和总 deadline 在重试/重规划后仍受限。
  - 验证权限撤销、恶意 TaskResult、Prompt Injection 和不可信工具输出不能改变授权策略。
  - 验证超限、权限拒绝和安全校验失败直接 fail closed，不存在可绕过的旧执行路径。
- [x] **AGORCH-054** 完成多 Agent 编排文档与运行验收（文档和验收用例已实现；剩余外部服务及发布验收归入测试/验收任务）
  - 已新增 `docs/multi-agent-orchestration.md` 并链接到 README，记录职责/时序、Plan schema、Task/Run 状态、Pending 恢复、重试/重规划、权限、API/event schema、配置和故障排查。
  - 已列出验收清单；per-user/per-Session Redis quota 和共享 Run Store、idempotency、Client Registry、active Run admission、global concurrency、resource lock 的组件级多实例测试已实现。新增 Redis Runtime worker directory、owner worker ID 持久化，以及 Run 读取/context/events、Session status、decision、Client result、cancel 的 owner forwarding；跨实例 idempotency replay 直接返回共享 accepted-Run snapshot，不重建远端 Runtime。转发保留原客户端认证头并由 owner 重新鉴权，使用至少 32 字符的共享 AGENT_HOST_INTERNAL_TOKEN 认证内部转发并防止循环，同时剥离不可信 X-Forwarded 头；owner lease 缺失/过期时 fail closed。Session deletion 在 owner worker 在线时转发至 owner；owner worker registry lease 过期/不存在时，删除路由允许 replacement Host 接手，SessionDeletionService 根据 Redis worker directory 的在线 worker 集合调用 Mongo deletion job claim，只有确认原 owner 不在线才允许重绑定 job owner；普通 Run/Session 状态请求仍对 owner 离线 fail closed。 runs_cleared、complete 和 retry 状态写入同时校验当前 worker owner，旧 worker 丢失 job ownership 后停止后续清理；新增 stale worker regression。SessionDeletionService 通过 async process_next_async 在 Host 原事件循环执行 Run deletion，Mongo/索引仓储调用使用线程池；新增真实 Redis+Mongo takeover 集成测试、Repository/Service/API 回归测试，验证 owner lease 过期后 replacement worker 可接管 job；扩展双 Uvicorn Host 进程测试，owner 进程崩溃且 Redis worker lease 过期后，DELETE Session 请求落到 replacement Host 并清理共享 Run snapshot。两进程 Redis+Mongo 集成测试继续验证 owner Host 实际 claim 并完成删除 job；删除阶段使用真实 Redis Run Store 与 Mongo Session/Message/Summary/Memory/MemoryExtractionJob repositories，并断言各集合及 Run snapshot 确实清理。多实例注册要求 Run Store、active Run admission、resource lock、global concurrency、quota 五个 backend 全部为 Redis；新增 worker 生命周期字段初始化、配置约束、owner 解析、租约失效、权限、转发头/查询参数/循环检测及路由测试；增加两个独立 FastAPI Host app 的 ASGI 转发集成测试，验证请求只在 owner 实例执行。该集成测试使用共享状态/HTTP transport 替身；另新增 `tests/test_runtime_worker_redis_integration.py`，覆盖两个独立 Redis client 的 owner lookup、主动释放和 TTL lease expiry；两个独立 Uvicorn Host 进程之间的真实 HTTP forwarding（Run read/context/events、decisions、Client results、cancel、Session status/deletion）、直接 owner 请求、伪造内部 token 拒绝和 owner crash fail-closed，并加入带 Redis service 的独立 CI job。
  - 新增分层 pytest 验收命令：Planner/Runtime、Pending/Host、Aggregator/Verification、Scheduler/Concurrency、Budget recovery 和全量测试。
  - Active orchestration Run/Task 的 owner worker takeover、DAG/Task checkpoint 恢复已由 AGHOST-001 实现；旧 Single-Agent snapshot 不具备接管资格并 fail closed。第三方 provider side-effect fencing conformance 属于 Provider 兼容性测试，单独列入 AGTEST-PROVIDER-FENCING；Session deletion job 已实现基于 worker registry lease 的离线 owner takeover，并由 `tests/test_runtime_worker_redis_integration.py`、`tests/test_session_deletion_repository.py`、`tests/test_session_deletion_service.py`、`tests/test_session_lifecycle_api.py` 覆盖；两进程测试已覆盖 Run read/context/events、decisions、Client results、cancel、Session status/deletion route、owner Host 实际 Mongo job claim/processing 和 owner crash；新增 `tests/test_session_deletion_mongo_integration.py`，使用真实 MongoDB 和独立子进程验证过期 deletion lease 只能由原 worker ID 在重启后重新 claim，其他 worker 不得接管，并加入带 Mongo service 的 CI job；两进程测试已在真实 Mongo deletion job 中记录并验证全部 cleanup stage 只由 owner 执行，message/summary/memory extraction job 已切换为真实 Mongo repositories，并通过 recording wrapper 验证清理阶段；新增 `tests/test_ltm_index_live_integration.py` 与运行文档，可在配置 Milvus/Elasticsearch 测试服务时验证真实 owner/Session scope 删除及相邻 scope 保留；该 live test 尚未在项目服务环境执行，Neo4j graph deletion conformance 和完整发布验收仍待完成。PR #110 已关闭为 superseded；其有效的输出修复与恢复失败决策变更已移植到 main，错误的 retry_count + 1 判断未采用。
  - 新增 Redis 多实例共享状态回归：两个独立 Redis client manager 竞争同一 idempotency key、Client Registry 状态同步、active Run admission owner/global limits、quota ledger 和 global semaphore 共享容量。
  - 已将 `tests/test_shared_run_store.py`、`tests/test_idempotency_reservation.py`、`tests/test_redis_client_registry.py` 和 `tests/test_distributed_semaphore.py` 纳入 GitHub Actions targeted-tests。
  - 将 multi-Agent orchestration 核心回归套件纳入 GitHub Actions targeted-tests：Planner、Orchestrator、Dispatcher、RuntimeFactory、Runtime entry、failure policy 和 Run budget recovery。
  - 更新 Agent Runtime / Host / RuntimeFactory / Planner / Orchestrator / Dispatcher / Scheduler 的职责和调用时序图。
  - 记录计划 schema、Task 状态机、Run 状态映射、Pending 恢复、重试/重规划和结果聚合协议。
  - 更新 API / streaming event schema、配置项、默认值、权限边界和错误语义。
  - 提供主 Agent 自动委派配置示例、故障排查步骤、指标说明和故障恢复流程。
  - 明确多 Agent 功能的验收标准：至少两个子 Agent 可并行执行、依赖任务可串联、Pending 可独立恢复、结果只汇总提交一次、取消和失败可正确收敛。

## Agent 子任务并发与资源保护收敛（P1）

> 目标：沿用现有 asyncio Scheduler、LLMCallBudget、全局并发限制器和 ResourceLock，不建设第二套资源调度系统。并发值只允许由当前项目服务端配置修改；用户侧只接收真实的排队/等待提醒，不提供并发配置入口。ResourceLock 负责资源互斥，不等同于 GPU/内存容量监控。

### 开发任务（先完成开发，再执行测试）

- [x] **AGORCH-055** 统一单 Run 并发配置来源（`clients/agents/runtime_factory.py`、`application/runtime/task_dag_scheduler.py`、`.env.example`）
  - 正常 RuntimeFactory 路径以服务端 `AGENT_ORCHESTRATION_MAX_PARALLEL_TASKS` 为唯一单 Run Task 并发配置，并继续由 OrchestrationPolicy 传入 Scheduler。
  - 删除或统一 `MAX_AGENT_TASK_CONCURRENCY_PER_RUN` 备用环境变量，避免它在常规运行中不生效、却让部署者误以为能覆盖实际限制。
  - 保留独立 Scheduler 的安全默认值，但其默认值必须与服务端策略一致，不得形成第二个可配置来源。
  - `AGENT_ORCHESTRATION_MAX_PARALLEL_PER_AGENT` 继续作为服务端每 Agent 并发配置；确认所有 Scheduler 创建/恢复路径均使用同一策略值。

- [x] **AGORCH-056** 收敛全局任务与 LLM 调用并发默认值（`application/runtime/task_dag_scheduler.py`、`application/runtime/llm_budget.py`、`application/runtime/distributed_semaphore.py`、`.env.example`）
  - 保留全局 Task limiter 和全局 LLM limiter 两层职责：前者限制同时执行的子任务，后者限制实际模型请求；不增加用户级并发开关或额外的 GPU 调度层。
  - 将全局 Task 并发默认值从 32 调整为保守的 8，避免多 Run 同时执行大量 CPU/工具任务；仍允许部署者通过项目环境配置修改。
  - 将全局 LLM 并发默认值调整为 2，避免多个 Run 同时向同一模型服务发起过多请求；确认模型服务已有的请求/批处理容量控制后，不再重复添加模型专属限流器。
  - 保留每 Run LLM 并发预算，核对全局与 Run 级限制的获取顺序、取消释放和异常释放，确保排队不会泄漏 semaphore。
  - 保留 memory/Redis 两种全局限制后端；单进程默认使用 memory，多 Host 部署继续要求 Redis 共享限制。Redis 不可用时保持 fail closed。

- [x] **AGORCH-057** 将并发配置收敛为服务端专属策略（`interfaces/http/routes/agent_routes.py`、OrchestrationPolicy 解析逻辑及相关 API 文档）
  - 从用户 Run 请求 Schema 中移除 `max_parallel_tasks` 和 `max_parallel_tasks_per_agent`，不允许客户端通过请求体修改并发上限，即使只是收紧限制也不开放该入口。
  - 服务端只从项目环境配置构建并发策略；请求上下文不能覆盖服务端并发配置。
  - 不新增前端并发设置、权限开关或用户级配置接口；更新 API Schema、文档和 `.env.example`，明确并发配置由项目部署者维护。

- [x] **AGORCH-058** 完善真实排队状态和用户侧限制提醒（`application/runtime/task_dag_scheduler.py`、`application/runtime/llm_budget.py`、`application/runtime/task_observability.py`、`interfaces/http/routes/agent_routes.py`）
  - 区分单 Run 并发已满、全局 Task 并发已满、每 Agent 并发已满、ResourceLock 冲突和全局 LLM 并发已满等实际等待原因。
  - Scheduler 当前的 `task_queued`、`resource_wait` 和 `queue_wait_ms` 事件继续复用；为全局/Run/Agent 容量排队补充必要的状态事件或安全元数据，不能把普通排队错误报告成设备过载。
  - LLM 请求等待全局 limiter 时提供可观测的等待状态/耗时；任务取消、超时或请求失败时正确释放限制资源。
  - 通过现有 Run events/状态接口向用户表达“任务正在等待可用执行容量，已排队”等事实；不暴露内部 semaphore、Redis key、设备指标或配置值，不提供修改入口。
  - 只有存在真实资源锁冲突时才报告资源冲突；不将 ResourceLock 可用性描述为 GPU 显存、CPU 或内存容量检测。

- [x] **AGORCH-059** 明确资源保护边界并清理配置文档（`docs/multi-agent-orchestration.md`、`docs/agent-host-operations.md`、`.env.example`）
  - 说明 asyncio Task 并发限制用于约束同时执行的子任务，不为每个子 Agent 创建线程。
  - 说明全局 Task 限制与全局 LLM 请求限制的不同作用，以及 memory/Redis 后端的进程/多实例边界。
  - 说明 ResourceLock 只负责同一资源的互斥与 fencing，不代表设备负载检测。
  - 不引入 GPU 显存动态估算、CPU/内存轮询、动态调度策略或额外资源管理服务；当前并发限制已足以作为第一阶段保护。
  - 清理重复、无效或仅在独立 Scheduler fallback 中使用的环境变量说明。

### 自动化测试实现（已编写，尚未执行）

- [x] **AGORCH-RESOURCE-TEST-001** 已覆盖 RuntimeFactory 服务端并发环境配置、Scheduler 默认值和 per-Agent 限制；移除重复的 `MAX_AGENT_TASK_CONCURRENCY_PER_RUN` 配置来源。
- [x] **AGORCH-RESOURCE-TEST-002** 已覆盖多 Scheduler 竞争 memory 全局限制、LLM 全局限制、Redis limiter 共享容量及等待取消；新增两个独立 Redis client 的真实集成测试 `tests/test_global_concurrency_redis_integration.py`。
- [x] **AGORCH-RESOURCE-TEST-003** 已覆盖 API 请求拒绝 `max_parallel_tasks` / `max_parallel_tasks_per_agent`，并验证请求策略不再携带并发配置。
- [x] **AGORCH-RESOURCE-TEST-004** 已覆盖 Run/Agent/全局 Task/全局 LLM/ResourceLock 等等待原因，以及全局 Task/LLM 等待完成事件和等待耗时字段。
- [x] **AGORCH-RESOURCE-TEST-006-AUTO** 将资源限制回归并入统一 Python 一键入口 `python scripts/test_agent.py`，默认运行并发、预算、Scheduler、Observability、RuntimeFactory 和 API 相关回归；支持 `LLP_RUN_REDIS_INTEGRATION=1`、`LLP_RUN_FULL_TEST_SUITE=1` 和 `LLP_RUN_REAL_PLANNER_EVAL=1`。Redis 等第三方服务统一复用 `docker-compose.env.yml` 中的定义，测试入口不得自行启动容器或创建重复环境。使用方式见 `docs/agent-host-operations.md`。

### 仍需执行的测试与外部验收

- [ ] **AGORCH-RESOURCE-TEST-005** 使用真实模型服务验证 Planner/子 Agent 的并发请求、排队和恢复；确认真实推理后端已有的请求/批处理容量控制，不发生重复限流或 GPU 资源争用。脚本已支持真实 Planner 决策评估，但真实模型并发压力验收仍需部署端点。
- [ ] **AGORCH-RESOURCE-TEST-006** 执行 `python scripts/test_agent.py` 和完整回归，记录 commit SHA、配置、并发峰值、事件内容及失败项。Redis 集成复用 `docker-compose.env.yml` 中已定义的 Redis 服务并设置正确的 `REDIS_URL`，不得额外启动 Redis 容器；完整发布回归可通过 `LLP_RUN_FULL_TEST_SUITE=1` 启动。CI 状态不阻塞开发任务推进。

## 尚未完成的开发任务

- [x] **AGHOST-001** Orchestration Active Run / Task 跨 Worker 故障接管与 uncertain write reconciliation（开发实现完成，测试验收见 AGTEST）
  - RedisTaskExecutionLeaseStore 支持原子 claim/renew、checkpoint CAS、Task ownership epoch、Run owner epoch、状态转换、schema version 和未知版本 fail-closed。
  - AgentTaskDispatcher 接入任务租约、执行期间续租、Agent/Tool/Pending/结果 checkpoint；结果 checkpoint 先于 lease 完成写入，恢复时补回 TaskResult。
  - TaskDAGScheduler 与 AgentRuntime 持久化并恢复 DAG、结果快照、Pending、预算和绝对 deadline；Run owner takeover 通过 Shared Run Store CAS 递增 runtime_owner_epoch，旧 Worker 的 Run Snapshot 和 Task lease 写入被拒绝。
  - 内置 Agent continuation 已接入：CallableToolAgent 持久化工具开始/完成阶段、tool identity、schema、参数指纹、稳定 operation_id、结果 observation 和 side_effect_state；LLMTaskAgent/RAGTaskAgent 保存输入指纹绑定的最终结果；MCP/Figma/Skill 继承 CallableToolAgent 的工具边界 checkpoint。
  - MCP 客户端执行结果额外持久化 AgentResult 的 effect/side_effect_state；已提交写操作在 Worker 接管后恢复为 READY，并从 AgentResult checkpoint 恢复，不再次请求客户端执行。
  - Provider fencing Host 端已接入：fenced callable 接收 resource token、稳定 operation_id，以及可用时的 run_id/task_id/run_owner_epoch/task_epoch；MCP adapter 校验并传递 _meta.agent_fencing。
  - uncertain non-idempotent write 已接入自动/人工 reconciliation：owner takeover 后将中断操作转为 uncertain；优先调用 Provider 的权威只读状态查询；查询不可用或结果未知时创建 write_outcome_confirmation Pending；mark_completed 必须提供结果数据，confirm_retry 必须有人工确认且遵守 retry budget；Redis Lua 按 Task epoch + Run owner epoch CAS 保存 reconciliation evidence/checkpoint，再幂等恢复 TaskResult、DAG 和 Run。未知结果保持 Pending/uncertain，不自动重放。
  - MCP Provider 状态查询约定：写工具可通过 x-agent-reconciliation-tool 指定同连接只读状态工具，返回 completed、not_applied 或 unknown；缺失证据、超时和无效响应均按 unknown 处理。
  - 当前限制：LLM/RAG 保存最终结果，不保存任意中间推理状态；尚未完成第一份 Run checkpoint 的执行继续 fail closed。
- [x] **AGHOST-002** Runtime / Agent / Tool 跨版本恢复兼容
  - [x] 定义 Run Snapshot v2、Task DAG v1、Task Execution Lease v1 / checkpoint envelope v2、Agent checkpoint v1、Tool checkpoint v1、Tool identity v1 和 Pending snapshot v2 的独立 schema version。
  - [x] 实现已发布版本间的显式迁移：Run Snapshot v1 在无 Run budget 时迁移到 v2；DAG v0、Pending v0/v1、Agent/Tool checkpoint v0 和 Lease checkpoint envelope v0/v1 按各自规则迁移。
  - [x] 旧写 checkpoint 缺少 committed state、Tool identity/arguments/operation id 不匹配、interrupted write 和未知 schema 均 fail closed；只读 checkpoint 仅在语义保持时允许 replay。
  - [x] 明确旧版本 Runtime 与新版本 Worker 混部的 reader-first rollout、兼容矩阵和 rollback 策略：docs/recovery-schema-compatibility.md。
  - [x] 权限撤销由 Agent permission gate 终止；client capability 撤销取消对应 Pending 并将 Run 置为 FAILED；预算快照不兼容以 recovery failure 终止；Provider outcome=unknown 保持 uncertain/Pending，不自动重放。
- [x] **AGHOST-003** 历史 SingleAgentRunRecovery 协议（已由 AGMAIN-005 退役；运行时不再装配或接管该协议，历史文件仅暂时保留供迁移审计）。
- 第三方 Provider 是否在副作用事务内原子比较 resource fencing token 与 (run_owner_epoch, task_epoch)，属于 AGTEST-PROVIDER-FENCING 兼容性测试，不是 Host 侧开发任务。
- LLM/RAG 任意中间推理状态恢复不是当前完成标准；它们的纯读取/推理步骤允许在没有最终结果 checkpoint 时重新执行，已完成结果则从 checkpoint 恢复。

## 待执行测试与外部验收（不代表开发未完成）

- [ ] **AGTEST-RECOVERY-SCHEMA**：执行 Run/DAG/Lease/Agent/Tool/Pending schema migration、legacy write fail-closed、tool identity drift、capability revocation、budget mismatch 和 old/new Worker compatibility suites。
- [ ] **AGTEST-UNIFIED-RUN-RECOVERY**：验证唯一主 Agent + 子 Agent 架构的 Run/DAG/Task lease takeover、Task/Tool/Pending/Client continuation、预算/deadline 恢复、非幂等写 uncertain reconciliation、Provider identity drift 和旧 Worker 延迟写入故障注入；旧 single-agent snapshot 必须 fail closed。
- [ ] **AGTEST-REAL-PLANNER**：执行 scripts/planner_decision_eval.py 的 8 个真实模型场景；记录 endpoint/model、原始响应、decision_reason、计划拓扑及人工评估结果。需要真实 OpenAI-compatible Endpoint 和凭证。
- [ ] **AGTEST-ORCH-LIFECYCLE**：执行 AGORCH-013/020/021/022/023 的 targeted suites 和完整 Host/Runtime 故障矩阵，确认聚合提交、Pending 恢复、重规划、取消、deadline、shutdown、uncertain side effect 行为。
- [ ] **AGTEST-BUDGET-SECURITY**：执行 AGORCH-041/053 的 targeted suites 和多实例 Redis 竞争场景，确认 Run/user/Session 配额、并发、权限撤销和 provider fencing token 约束。
- [ ] **AGTEST-PROVIDER-FENCING**：对每个实际接入的第三方写 Provider 执行事务级 conformance test，验证 provider 在副作用提交边界原子比较 fencing token；Host 侧声明/传递测试不等于 Provider 已通过。
- [ ] **AGTEST-LTM-LIVE**：执行 tests/test_ltm_index_live_integration.py，验证真实 Milvus/Elasticsearch 的 owner/Session scope 删除和相邻数据保留；另对 Neo4j graph deletion 执行真实服务验证。
- [ ] **AGTEST-MULTIHOST-FAILURE**：执行 tests/test_task_execution_lease.py、tests/test_runtime_worker_takeover.py、tests/test_agent_task_dag_scheduler.py、tests/test_agent_task_dispatcher.py 和 tests/test_callable_tool_agent_fencing.py；另执行双 Uvicorn Host + Redis + Mongo 的 owner crash、lease expiry、同 Worker ID 重启、Session deletion takeover、forwarding 和 stale owner 写入拒绝故障注入。
- [ ] **AGTEST-RELEASE**：执行完整 targeted suite 与 python -m pytest -q，记录失败项、环境、commit SHA 和最终发布验收结论。CI 状态只作为测试结果，不阻塞开发任务推进。
### S9 实施顺序与完成判定

1. 先完成 AGORCH-001 至 AGORCH-005，建立编排服务、Dispatcher、Planner 接入和 RuntimeFactory 装配。
2. 再完成 AGORCH-010 至 AGORCH-013，接入 AgentRuntime 主链路并打通结果回传与最终提交。
3. 随后完成 AGORCH-020 至 AGORCH-023，打通 Pending、恢复、失败策略、重规划和取消清理。
4. 再完成 AGORCH-030 至 AGORCH-042，补齐客户端状态、事件、安全和配额策略。
5. AGORCH 项目完成编排基础设施，AGMAIN-001 至 AGMAIN-009 已完成唯一主 Agent + 子 Agent 架构收敛。
6. 当前仅剩真实模型、跨 Worker/外部服务及完整回归验收任务；按本文测试列表执行。

> 编排基础设施开发完成不等于真实模型自动委派准确性、端到端故障矩阵和发布验收已通过。
