# TODO

> 仅保留尚未完成的测试与外部验收任务。已完成的开发任务不在此重复记录。

## 测试与外部验收

- [ ] **AGTEST-ORCHESTRATION-LIFECYCLE** 验证唯一主 Agent 入口、旧执行模式拒绝、长任务异步委派、DAG 并行与依赖、Pending/resume、部分失败、重规划、取消、超时、聚合和最终提交。
- [ ] **AGTEST-REAL-AGENT** 扩展现有真实模型端到端测试：复用应用模型发现、`LocalLLModel` 和 `RuntimeFactory.create_with_all_agents()`；补充简单请求直接回答且不创建子任务、已注册 MCP/Skill 能力的真实调用、依赖执行和结果聚合。当前脚本已覆盖本地模型加载、多子任务委派、子任务完成和最终结果校验。没有可用模型或能力时明确报告环境缺失，不另建模型加载流程，不使用 Mock 代替真实执行。
- [ ] **AGTEST-MACOS-COMPATIBILITY**（可选、尽力而为）在 macOS（Intel 与 Apple Silicon）验证可兼容的基础安装、服务启动、pytest 单元测试及已有 Compose 外部服务连接；当前默认 Transformers 加载路径未配置 MPS 内存预算，不将其视为已支持 MPS 推理；仅在独立适配完成且当前 PyTorch/Transformers/Accelerate 确实支持时验证 MPS。Metal 作为独立可选后端验证。无法支持的能力明确标记 skip/unsupported，不为 macOS 改造或降级 Linux/WSL ROCm、CUDA 路径及其性能优化。检查可选 TTS 依赖和系统 Bash 3.2 脚本兼容性。
- [ ] **AGTEST-GPU-COMPATIBILITY** 验证程序的通用 GPU 能力：设备发现、模型实际加速设备、推理执行、显存分配与释放、并发推理和资源清理。按推理引擎实际支持情况验证设备后端；CUDA、ROCm、MPS 等仅作为运行环境，不将测试逻辑绑定到某一种后端。无可用 GPU 时明确标记环境不满足，不将 CPU 测试冒充 GPU 验收。
- [ ] **AGTEST-RECOVERY-MULTIHOST** 验证 Run/DAG/Lease/Agent/Tool/Pending schema 迁移、旧协议 fail-closed、Host 重启及跨 Worker takeover、预算/deadline 恢复、Pending/Client continuation、uncertain write reconciliation 和 stale Worker 写入拒绝。
- [ ] **AGTEST-SECURITY-BUDGET** 验证工具授权、能力撤销、Prompt Injection、Run/user/Session 配额、并发限制、Provider identity drift 和权限边界。
- [ ] **AGTEST-PROVIDER-FENCING** 对实际接入的第三方写 Provider 执行事务级 conformance test，确认 Provider 在副作用提交边界原子比较 fencing token。
- [ ] **AGTEST-LIVE-INDEX** 使用 Compose 中已有的 Milvus、Elasticsearch 和 Neo4j，验证 owner/Session scope 删除及相邻数据保留。
- [ ] **AGTEST-RESOURCE-LIVE** 使用同一套真实模型运行时验证 Planner/子 Agent 并发、排队和恢复；使用 Compose 中已有 Redis 验证跨客户端全局并发容量，不创建额外容器。
- [ ] **AGTEST-RELEASE** 执行 `pytest`，自动运行完整测试集、可用本地模型测试、受支持 GPU 测试及已配置的外部服务集成测试，记录环境、模型、commit SHA 和失败项。

## 执行约束

- 测试入口统一使用 `pytest`，通过 pytest 自动发现和执行测试；使用 Marker 分类，不要求通过环境变量选择测试类别。测试根据模型、GPU 和已配置服务自动执行或明确跳过。
- 第三方环境统一使用 `docker-compose.env.yml`，测试脚本不得启动或创建重复服务。
- 真实模型、Redis、数据库和 GPU 验收使用现有服务与项目配置。
- GPU 测试验证程序和推理引擎的通用加速能力，不以 ROCm、CUDA 或其他单一后端作为测试体系边界。
- 测试不启动或创建第三方容器；Redis、MongoDB、Milvus、Elasticsearch 和 Neo4j 复用 `docker-compose.env.yml` 中的服务。
- 测试使用 pytest 原生 HTML 和 JUnit 报告；`scripts/test_agent.py` 仅保留为兼容入口，不实现独立调度。
