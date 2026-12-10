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
- [x] Run 快照持久化（JSON store）+ waiting run 按需 rehydrate（best-effort，可继续 decision/client-result；幂等记录随 runtime_state 保留）
- [x] 生命周期基础完善（run lock、cancel 接口、shutdown 等待超时、run 级 MCP registry 清理）
- [x] Client capability 基础绑定（identity 凭证能力校验；admin/* 兼容；未声明能力默认拒绝显式请求能力）
- [x] 核心回归测试补齐（状态脱敏/非法决策/空ID/授权不丢pending/跨client隔离/并发session/冲突决策/取消/重启后 waiting_human+waiting_client 恢复）
- [ ] （可选增强）独立 DB 存储模型与 running 任务恢复策略（当前为 JSON 快照 + waiting rehydrate）
- [x] 能力声明改为凭证/握手注册唯一来源（identity=身份，authorized_capabilities=授权，registered capabilities=声明；注册/心跳/断开；离线不可委派；多客户端独立）
