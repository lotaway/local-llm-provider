# TODO — 未完成任务列表

## Agent Host API / HITL（后续硬化）

- [x] Run/Session/Decision/Client Result 基础接口（`/v1/agents/*`）
- [x] 状态响应脱敏（不暴露 runtime context/private/history）
- [x] 后台执行 + task 引用管理 + cancel/shutdown 基础
- [x] Decision 白名单/空 ID 校验/授权前置校验/冲突语义
- [x] Client result 空 ID 校验/幂等冲突/会话绑定
- [x] client_id 归属绑定（middleware identity + run ownership 检查）
- [x] Session active-run 并发限制（409）
- [x] Run 快照持久化（可选 JSON store；重启后可查询，active run 标记 interrupted，不可恢复执行）
- [ ] 完整持久化与可恢复执行（Run/Decision/ClientResult 独立模型；ContextStorage 注入后恢复 waiting run；重启后幂等记录恢复）
- [ ] 生命周期完善（cancel/decision/client-result 竞态全覆盖、关闭超时、run 级 MCP 资源清理）
- [ ] Client capability 完整绑定（凭证/握手注册模型；请求体声明仅兼容层）
- [ ] 更多测试（跨 client HTTP 隔离细化、重启恢复、真实长耗时 run 轮询/取消、关闭清理）
