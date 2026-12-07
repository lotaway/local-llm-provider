# TODO — 未完成任务列表

## Agent / HITL（服务端）

- [ ] [Freeze Agent/HITL M1 contract] — 固定 Run/Status/Decision/Event JSON 契约（字段、错误码、状态机），补文档/测试。
- [ ] [Add pending lifecycle fields] — 为 HITL pending 补齐 `expires_at`、`status`、`resume_strategy`，并明确过期/取消/失败语义。
- [ ] [Clarify tool task vs structured arguments] — `task` 仅作人类可读描述，`arguments` 必须为实际传给 MCP tool 的结构化参数；补测试覆盖。
- [ ] [Support async/streamed agent runs] — 当前 `POST /v1/agents/runs` 为同步执行返回；补充长任务执行模型（事件流/SSE 或异步 run + 轮询约定）。
- [ ] [Harden remote client auth for Agent APIs] — 远程部署不依赖长期 ADMIN_TOKEN；引入可撤销、限权的 client credential 方案，并文档化 `/v1` 与 `/auth/*` 边界。
- [ ] [Finalize OAuth callback deployment model] — 明确本地 localhost / 远程 HTTPS callback / 客户端接收 code 三种模式的支持边界；客户端接收 code 模式需重设计 PKCE state/verifier 持有。
- [ ] [Remove or isolate deprecated agent_controller] — 清理未注册的旧 `/agents/*` controller 或明确隔离，避免与正式 `/v1/agents/*` Host Adapter 混淆。

## Client Execution（本地执行）

- [ ] [Expose client-execution requests in Host API] — 将 `NEEDS_CLIENT_EXECUTION/WAITING_CLIENT` 纳入正式 `/v1/agents/*` 契约：run/status 返回结构化 `pending_client_execution`（含 `execution_id/pending_id`、`session_id/run_id`、tool、arguments、context）。
- [ ] [Add client execution result endpoint] — 新增受保护的客户端执行结果提交接口（按 `run_id/session_id/execution_id` 定位），支持 success/error/data，并做幂等与状态校验。
- [ ] [Unify HITL and client-execution pending model] — 明确 `waiting_human` 与 `waiting_client` 的状态机、互斥关系、超时/取消/重试规则；避免仅用 `pending_human_tool` 表达所有阻塞。
- [ ] [Define local tool execution security boundary] — 限制客户端可执行的工具范围与参数来源；结果回传需绑定原始执行请求，防止伪造/重放/跨会话注入。
- [ ] [Add tests for client execution loop] — 覆盖执行请求生成、结果回传恢复、重复提交幂等、错误结果处理、跨 session/run 拒绝。

## 执行位置分离

- [ ] [Define execution location policy] — 明确每类 action 的执行位置（server/client）；本地文件系统、目录检查、本地进程/应用、桌面自动化等必须标记为 `client_only`，服务端不得直接执行。
- [ ] [Route local actions to client execution] — 规划/路由/工具选择对 `client_only` 动作返回 `NEEDS_CLIENT_EXECUTION`（或等价契约），而不是在服务端 fallback 到本地文件/命令实现。
- [ ] [Add client capability advertisement] — 客户端在 run/context 中声明可执行能力（filesystem/shell/app-specific），服务端按能力与权限决策是否下发执行请求。
- [ ] [Audit existing tools for locality leaks] — 审计现有 tool/MCP/RAG/skill 路径，确保无“用户本机文件操作在服务端执行”的隐式行为；补测试。

