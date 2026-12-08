# TODO — 未完成任务列表

## Agent / HITL（服务端）

- [ ] [Harden remote client auth for Agent APIs] — 在已支持可撤销 client credential file 的基础上，补齐 scope/endpoint 级授权、轮换/审计与远程部署身份模型（不依赖长期 ADMIN_TOKEN）。
- [ ] [Finalize OAuth callback deployment model] — 明确本地 localhost / 远程 HTTPS callback / 客户端接收 code 三种模式的支持边界；客户端接收 code 模式需重设计 PKCE state/verifier 持有。

## Client Execution（本地执行）


## 执行位置分离

