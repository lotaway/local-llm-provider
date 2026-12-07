# TODO — 未完成任务列表

## Agent / HITL（服务端）

- [ ] [Freeze Agent/HITL M1 contract] — 固定 Run/Status/Decision/ClientResult/Event JSON 契约（字段、错误码、状态机），补文档/测试。
- [ ] [Add pending lifecycle fields] — 为 HITL/client-execution pending 补齐 `expires_at`、`status`、`resume_strategy`，并明确过期/取消/失败语义。
- [ ] [Clarify tool task vs structured arguments] — `task` 仅作人类可读描述，`arguments` 必须为实际传给 MCP tool 的结构化参数；补测试覆盖。
- [ ] [Support async/streamed agent runs] — 当前 `POST /v1/agents/runs` 为同步执行返回；补充长任务执行模型（事件流/SSE 或异步 run + 轮询约定）。
- [ ] [Harden remote client auth for Agent APIs] — 远程部署不依赖长期 ADMIN_TOKEN；引入可撤销、限权的 client credential 方案，并文档化 `/v1` 与 `/auth/*` 边界。
- [ ] [Finalize OAuth callback deployment model] — 明确本地 localhost / 远程 HTTPS callback / 客户端接收 code 三种模式的支持边界；客户端接收 code 模式需重设计 PKCE state/verifier 持有。
- [ ] [Remove or isolate deprecated agent_controller] — 清理未注册的旧 `/agents/*` controller 或明确隔离，避免与正式 `/v1/agents/*` Host Adapter 混淆。

## Client Execution（本地执行）

- [ ] [Complete client-execution pending lifecycle] — 为 `waiting_client` pending 补齐超时/取消/重试/恢复语义，并与 `waiting_human` 的互斥状态机文档化。
- [ ] [Enforce client execution capability allowlist] — 按客户端声明的 `client_capabilities` 与权限策略限制可下发的本地执行请求；拒绝未声明能力的 client-only 动作。
- [ ] [Bind client result schema to execution request] — 为执行结果定义结构化 schema（stdout/filesystem/process 等）并校验结果与原始请求类型匹配，防止伪造/重放/跨会话注入。

## 执行位置分离

- [ ] [Expand execution location policy coverage] — 将规划/路由/工具元数据中的 `execution_location` 覆盖到更多动作类型（桌面自动化、应用控制、本地 shell 子命令），并补充审计测试。
- [ ] [Audit server-owned local IO boundaries] — 明确 RAG/skill/voice 等服务端自有资源 IO 与用户本机 IO 的边界；为服务端自有 IO 添加显式标注与测试，防止误用到用户本机路径。
