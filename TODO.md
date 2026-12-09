# TODO — 未完成任务列表

## Agent Host API / HITL（后续硬化）

- [x] Run/Session/Decision/Client Result 基础接口（`/v1/agents/*`）
- [x] 状态响应脱敏（不暴露 runtime context/private/history）
- [x] 后台执行 + task 引用管理 + cancel/shutdown 基础
- [x] Decision 白名单/空 ID 校验/授权前置校验/冲突语义
- [x] Client result 空 ID 校验/幂等冲突/会话绑定
- [x] client_id 归属绑定（middleware identity + run ownership 检查）
- [x] Session active-run 并发限制（409）
- [x] Session ID 语义收敛（create: 省略/null=新建，空串=400）
- [x] Run 快照持久化（可选 JSON store）+ waiting run 按需 rehydrate（best-effort，可继续 decision/client-result）
- [x] 生命周期基础完善（run lock、cancel 接口、shutdown 等待超时、run 级 MCP registry 清理）
- [x] Client capability 基础绑定（identity 凭证能力校验；admin/* 兼容）
- [ ] 完整持久化与可恢复执行（独立 Run/Decision/ClientResult 存储模型；重启后幂等记录完整恢复；running 任务恢复策略）
- [ ] 能力模型收敛（凭证/握手注册为唯一来源，请求体声明仅兼容层；文档/schema）
- [ ] 更多测试（重启恢复扩展、真实长耗时 run 轮询/取消、关闭清理、更多跨 client HTTP 隔离场景）
