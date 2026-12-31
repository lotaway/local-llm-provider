# TODO

> 仅保留尚未完成的测试与外部验收任务。已完成的开发任务不在此重复记录。

## 待处理开发问题

> 最近一次完整 CI 回归：#3149（commit `0a44a3155d3346cd6be3b5333fc721fb6546f74c`）为 1,304 passed、93 failed、1 skipped；Runtime Worker / Session deletion integration 通过。Pending payload 身份传播已合入。已修正 CI pytest 命令的多行续接，确保最后三个回归模块进入同一 pytest 进程；并关闭同分支前序验证的自动取消。新增修复允许未启动即被终止的 FAILED DAG task 正常记录 finished_at，并同步更新澄清事件与 Planner lifecycle 断言。其余失败仍集中在旧 pending/start_agent 测试夹具、Host/Worker recovery fixtures、Client Execution 请求协议和 lease/checkpoint 恢复。不得恢复旧执行协议、降低安全校验或无条件 skip。

- [ ] **AGDEV-CLIENT-EXECUTION-BOUNDARY** 修复客户端本地任务识别边界。CI #3141 中 tests/test_client_execution.py 仍使用已废弃的 `start_agent` 请求字段，导致请求 schema 返回 422；同时继续验证合法 MCP 本地动作和 desktop/app 动作应进入 Client Execution，同时必须保留未知 MCP 工具拒绝、非 MCP LLM/RAG 不得自动转成客户端执行、客户端能力缺失或撤销时 fail-closed。统一检查 Router、MCP Agent、Planner、Plan Validator 和 Host 的执行位置判定，避免不同入口采用互相矛盾的规则。
- [ ] **AGDEV-ORCHESTRATION-ENTRY** 修复主 Agent orchestration 入口失败。CI #3141 中 tests/test_mcp_failure_injection.py 仍使用旧 `start_agent` 直达 Agent 的方式，且 runtime 未构造正式 orchestrator；tests/test_runtime_orchestration_entry.py 与 tests/test_multi_agent_orchestrator.py 仍有策略和生命周期失败；重点处理无子任务直接完成/澄清、输出修复、重规划、取消、初始化状态和 MCP 单任务失败隔离。保持唯一主 Agent 路径，不恢复旧单 Agent loop。
- [ ] **AGDEV-PENDING-RESUME** 修复正式 Run/DAG Pending、审批、Client continuation 与恢复链路。CI #3141 中 Host API、MCP approval/replay、Skill、Figma REST 和 Client Execution 大量失败；审批测试夹具仍使用旧 `pending_human_tool`，触发 `legacy_single_agent_pending_requires_migration`，必须迁移到真实 Run/DAG Pending 注册、恢复快照和身份绑定后重新验证 replay、授权与写入恢复。沿正式 orchestration state / Pending schema 排查持久化、恢复、decision idempotence、授权复核和最终消息提交；不得恢复旧 pending_human_tool、pending_client_execution 或 start_agent 请求协议。
- [ ] **AGDEV-RECOVERY-IDENTITY** 修复 Agent/Task checkpoint 和 uncertain-write reconciliation 的恢复身份问题。CI #3141 中 legacy read checkpoint migration、unknown Agent checkpoint、explicit uncertain retry、lease takeover、reconciliation pending 和 stale owner 测试失败；需分别核实恢复身份缺失、旧只读迁移和写入 fencing，不得统一放宽校验。保持写操作 fail-closed、lease fencing 和 provider 原子 fencing 要求；不能通过删除身份校验或放宽恢复约束让测试通过。
- [ ] **AGDEV-ORCHESTRATION-POLICY** 修复规划策略与 Agent allowlist 错误。CI #3141 中 replan budget、validation repair limit、insufficient allowed agents、planner direct completion 等用例失败；需要区分预算/策略实现错误与断言、fixture 过期。检查 Planner 输入、可用 Agent 过滤、策略错误码及 Plan repair 状态转换。
- [ ] **AGDEV-HOST-WORKER-BOUNDARY** 修复 Host/Worker 路由和启动边界。CI #3141 中 Host boundary 测试错误消息不匹配，Worker routing fake 不符合 allow_offline 接口；真实 Runtime worker 与 Session deletion integration 已通过，后续仍需处理 API 层路由与恢复失败。同时核实 worker_id、Redis store、internal token、owner routing 和 runtime rehydration 的生产校验，测试夹具必须匹配真实接口。
- [ ] **AGDEV-TEST-FIXTURES** 清理与当前协议不一致的测试夹具。仅迁移仍在验证有效不变量但使用旧 start_agent、旧 pending 字段、旧单 Agent fake runtime、旧 provider/reconciliation 签名或缺失 run/lease identity 的测试；对旧协议明确验证拒绝，不删除安全边界测试、不把生产失败简单改成 skip。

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
