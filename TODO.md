# TODO

> 仅保留尚未完成的测试与外部验收任务。已完成的开发任务不在此重复记录。

## 测试与外部验收

- [ ] **AGTEST-ORCHESTRATION-LIFECYCLE** 验证唯一主 Agent 入口、旧执行模式拒绝、长任务异步委派、DAG 并行与依赖、Pending/resume、部分失败、重规划、取消、超时、聚合和最终提交。
- [ ] **AGTEST-REAL-PLANNER** 使用真实 OpenAI-compatible 模型执行 Planner 8 个评估场景，并验证中英文耗时任务自动委派、简单请求直接回答、缺少能力时明确失败；记录模型、Endpoint、原始响应和计划拓扑。
- [ ] **AGTEST-RECOVERY-MULTIHOST** 验证 Run/DAG/Lease/Agent/Tool/Pending schema 迁移、旧协议 fail-closed、Host 重启及跨 Worker takeover、预算/deadline 恢复、Pending/Client continuation、uncertain write reconciliation 和 stale Worker 写入拒绝。
- [ ] **AGTEST-SECURITY-BUDGET** 验证工具授权、能力撤销、Prompt Injection、Run/user/Session 配额、并发限制、Provider identity drift 和权限边界。
- [ ] **AGTEST-PROVIDER-FENCING** 对实际接入的第三方写 Provider 执行事务级 conformance test，确认 Provider 在副作用提交边界原子比较 fencing token。
- [ ] **AGTEST-LIVE-INDEX** 使用 Compose 中已有的 Milvus、Elasticsearch 和 Neo4j，验证 owner/Session scope 删除及相邻数据保留。
- [ ] **AGTEST-RESOURCE-LIVE** 使用真实模型服务验证 Planner/子 Agent 并发、排队和恢复；使用 Compose 中已有 Redis 验证跨客户端全局并发容量，不创建额外容器。
- [ ] **AGTEST-RELEASE** 执行 `python scripts/test_agent.py`、所需的真实服务集成测试及 `LLP_RUN_FULL_TEST_SUITE=1`，记录环境、模型、commit SHA 和失败项。

## 执行约束

- 测试入口统一使用 `python scripts/test_agent.py`。
- 第三方环境统一使用 `docker-compose.env.yml`，测试脚本不得启动或创建重复服务。
- 真实模型、Redis、数据库和 GPU 验收使用现有服务与项目配置。
- 这些项目是测试验收，不代表仍有对应功能未开发。
