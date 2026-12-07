# TODO — 未完成任务列表

## Agent / HITL（服务端）

- [ ] [Freeze Agent/HITL M1 contract](TODO_CLIENT.md) — 固定 Run/Status/Decision/Event JSON 契约（字段、错误码、状态机），补文档/测试。
- [ ] [Add pending lifecycle fields](TODO_CLIENT.md) — 为 HITL pending 补齐 `expires_at`、`status`、`resume_strategy`，并明确过期/取消/失败语义。
- [ ] [Clarify tool task vs structured arguments](TODO_CLIENT.md) — `task` 仅作人类可读描述，`arguments` 必须为实际传给 MCP tool 的结构化参数；补测试覆盖。
- [ ] [Support async/streamed agent runs](TODO_CLIENT.md) — 当前 `POST /v1/agents/runs` 为同步执行返回；补充长任务执行模型（事件流/SSE 或异步 run + 轮询约定）。
- [ ] [Harden remote client auth for Agent APIs](TODO_CLIENT.md) — 远程部署不依赖长期 ADMIN_TOKEN；引入可撤销、限权的 client credential 方案，并文档化 `/v1` 与 `/auth/*` 边界。
- [ ] [Finalize OAuth callback deployment model](TODO_CLIENT.md) — 明确本地 localhost / 远程 HTTPS callback / 客户端接收 code 三种模式的支持边界；客户端接收 code 模式需重设计 PKCE state/verifier 持有。
- [ ] [Remove or isolate deprecated agent_controller](TODO_CLIENT.md) — 清理未注册的旧 `/agents/*` controller 或明确隔离，避免与正式 `/v1/agents/*` Host Adapter 混淆。
