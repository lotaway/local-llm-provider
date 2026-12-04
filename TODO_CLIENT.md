# TODO_CLIENT — 客户端（meta-note）Agent 接入与 HITL 授权规划（修订版）

> **状态：规划修订中，不能直接按旧任务清单执行。**  
> 本文档已根据对 `local-llm-provider` 当前 main 分支代码的核对进行修订。`meta-note` 侧现状仍需在其仓库中再次验证。

## 1. 背景与结论

### 1.1 核对结论（local-llm-provider 当前基线）

| 项目 | 当前事实 | 影响 |
|---|---|---|
| Agent HTTP API | `controllers/agent_controller.py` 定义了 `/agents/run|decision|execute|chat`，但 **未在 `main.py` 注册**；且代码明确标记 `DEPRECATED: Agent execution layer has moved to clients/cli.py` | 不能把 `/v1/agents/run`、`/v1/agents/status` 等当作现有可用接口 |
| Agent Status | **无** `GET /agents/status`；decision 也不按 `session_id` 定位会话 | 客户端无法可靠轮询状态/恢复 UI |
| 会话隔离 | 旧 controller 使用全局 `agent_runtime`，通过 `session_id` 切换并 `_load_saved_state()`；decision 直接操作全局 runtime | 多会话并发会互相覆盖/误操作，必须先修复 |
| 服务端开浏览器 | `clients/agents/task_agents/mcp_agent.py::_open_auth_flow()` 直接调用 `webbrowser.open(url)`；`EXTERNAL_AUTH.md` 也描述了该行为 | 客户端主导授权不能只做 UI，必须改服务端执行逻辑 |
| HITL payload | `AgentRuntime._pending_payload()` 已包含 `kind/action/tool/task/arguments/provider/resource_metadata/safety/scopes/authorize_url/state/redirect_uri`；但 `task/arguments` 目前偏描述性（如 `{"description": desc}`） | UI 无法保证展示真实结构化工具参数 |
| OAuth 回调 | `/auth/github/callback` 示例为 `http://localhost:8434/auth/github/callback`；`OAuthFlows` 在服务端保存 `state/code_verifier/redirect_uri` | 远程部署时 localhost 回调不成立，需明确部署模型 |
| 管理凭证 | `auth.py` 生成 admin token 时会将**完整 token 写入 INFO 日志**；`/v1/*` 受 ADMIN_TOKEN 保护，`/auth/*` 仅部分公开路径 | Electron 长期持有 ADMIN_TOKEN 风险高，需分阶段处理 |

### 1.2 架构结论（保留）

- **方向正确**：Agent 执行仍由服务端负责；人类审批与 OAuth 授权交互交给客户端；服务端提供统一 `WAITING_HUMAN` + pending payload；授权完成后恢复原工具调用，不要求用户重新描述任务。
- **不建议**将 agent 层完全迁移到客户端。
- **必须**将浏览器打开、用户授权决策入口、审批 UI 交给客户端；服务端在远程/通用模式下不应自动 `webbrowser.open()`。
- **建议**将 Agent HTTP API 定义为 `AgentRuntime` 的一个 Host Adapter，而不是把 HTTP API、Electron UX、Agent Runtime 混在一起。这样 CLI、Electron、Web 等 Host 可复用同一执行核心。

---

## 2. 目标架构（职责划分）

### 2.1 服务端（local-llm-provider）职责

- 保留 LLM 推理、Agent 编排、MCP 工具执行、策略、审计、重放。
- 提供**正式的** Agent Host Adapter（HTTP API），负责请求校验、会话定位、调用 Runtime、返回状态/事件。
- 统一输出 HITL payload：`WAITING_HUMAN` + `pending_human_action`（或兼容字段）包含 `kind/action`、`pending_id`、`session_id`、`run_id`、`tool/task/arguments/safety`、`provider/scopes/authorize_url/resource_metadata/redirect_uri/expires_at` 等。
- 生成授权指令，但**不在远程模式自动打开浏览器**；本地开发模式可配置兜底。
- 接收客户端决策（批准/拒绝/授权完成/取消），校验 pending 身份与幂等性，必要时校验授权状态后重放。

### 2.2 客户端（meta-note / 其他 Host）职责

- 作为 MCP/OAuth Host：展示 HITL 请求、由用户确认是否打开浏览器、打开 `authorize_url`、展示授权状态、提交决策。
- 调用服务端正式 Agent API 与 `/auth/*`（按鉴权策略）。
- 维护 `session_id/run_id` 与 UI 状态；不持有/不泄露服务端 secret。
- 不直接假设服务端会弹浏览器；以服务端返回的 `authorize_url` 为准。

---

## 3. 正式实施前置条件（必须先完成）

### P0-1. 重新设计并实现正式 Agent HTTP API

**不能继续依赖当前已弃用且未注册的 Controller。**

建议：

- 以现有 `AgentRuntime` 为执行核心，新建正式 HTTP API 层（例如 `interfaces/http/routes/agent_routes.py` 或等价位置），在 `main.py` 注册。
- 统一使用 `/v1/agents/*`，纳入现有 `/v1` 鉴权保护范围。**不要暴露旧 `/agents/*`**。
- API 层只负责：请求验证、会话定位、调用 Runtime、返回事件和状态。

建议最小接口（契约待 M1 冻结）：

| 方法 | 路径 | 说明 |
|---|---|---|
| POST | `/v1/agents/runs` | 创建/启动一次 agent run |
| GET | `/v1/agents/runs/{run_id}` | 查询 run 状态 |
| GET | `/v1/agents/sessions/{session_id}/status` | 查询会话/最近 run 状态（可选） |
| POST | `/v1/agents/runs/{run_id}/decisions` | 提交 HITL 决策 |
| GET | `/v1/agents/runs/{run_id}/events` | SSE/事件流（可选，替代轮询） |

> 具体路径命名可调整，但必须满足：受 `/v1` 保护、支持 session/run 定位、可查询状态、可提交决策。

### P0-2. 实现基于 session/run 的 Runtime 隔离

当前全局 `agent_runtime` 复用模式不可接受。

要求：

- 每个 `session_id`/`run_id` 有独立 Runtime 状态或可安全恢复的隔离上下文。
- `decision` 必须通过 `session_id + run_id + pending_id` 定位正确的待处理任务，不能操作“全局当前状态”。
- 增加决策幂等性：同一 `pending_id` 重复提交相同决策不应重复执行工具；冲突决策应返回明确错误。
- 定义并发策略：同一 session 是否允许并行 run；默认建议单 session 串行、不同 session 隔离。

建议字段：

| 字段 | 用途 |
|---|---|
| `session_id` | 会话标识 |
| `run_id` | 一次 Agent 执行标识 |
| `pending_id` | 当前待处理 HITL 操作标识 |

### P0-3. 重新定义 HITL 决策协议与 OAuth 回调部署模型

#### 决策协议

不能继续用 `approved=true` 同时表示“工具审批通过”和“OAuth 授权已完成恢复”。

建议：

```json
{
  "session_id": "session-id",
  "run_id": "run-id",
  "pending_id": "pending-id",
  "decision": "approve | reject | authorization_completed | cancel",
  "feedback": "optional",
  "data": {}
}
```

语义：

| decision | 语义 | 服务端要求 |
|---|---|---|
| `approve` | 批准工具执行 | 仅适用于 `tool_approval`（或明确允许的 kind） |
| `reject` | 拒绝当前操作 | 记录原因，按 runtime 规则流转 |
| `authorization_completed` | 用户已完成外部授权，请求恢复 | **必须先校验对应 provider 凭证/状态有效**，再重放原工具调用 |
| `cancel` | 放弃当前等待 | 清理 pending，进入明确状态 |

#### OAuth 回调部署模型

`http://localhost:8434/auth/github/callback` 仅适用于服务端与客户端同机。

| 部署模式 | 建议回调方式 | 说明 |
|---|---|---|
| 本地服务端 + Electron 同机 | `localhost` 回调到本地服务端 | 第一阶段优先支持 |
| 远程服务端 + Electron | 远程服务端提供可访问 HTTPS callback | 需公网/可达地址与安全配置 |
| 客户端自行接收 OAuth callback | 客户端接收 code，再提交受保护接口给服务端交换 | **需重新设计** PKCE verifier/state 的保存与传递，不能直接复用现有流程 |

第一阶段建议：服务端持有 OAuth state/verifier，优先支持本地部署及远程 HTTPS callback。

---

## 4. 安全与契约修正

### 4.1 ADMIN_TOKEN 与客户端鉴权

- **立即修复**：`auth.py` 不得将完整 admin token 写入 INFO 日志（当前有泄露风险）。
- **本地单用户模式**：主进程读取 token，保存到系统 Keychain/安全存储；Renderer 不直接读取。
- **远程部署模式**：引入独立客户端身份认证机制（可撤销、可限权、可轮换），Agent API 不应默认拥有完整管理员权限。
- 明确 `/auth/*` 公开路径边界（如 callback/device/poll 公开，其余受保护）并文档化。

### 4.2 `authorize_url` 安全校验

仅检查 `https://` 不够。要求：

- 协议仅允许 `https:`；禁止 `javascript:`、`file:`、`data:` 等。
- 禁止 URL 中包含用户名/密码。
- 根据 provider 授权服务器元数据/已配置 allowlist 校验域名；对域名变化明确提示。
- Electron 主进程执行校验与 `shell.openExternal()`；Renderer 不直接打开任意 URL。
- 不建议硬编码所有 provider 为 GitHub 白名单，需支持未来 provider 扩展。

### 4.3 Pending payload 契约差异（需修正）

当前 `_pending_payload()` 有基础字段，但工具参数仍可能是描述性占位。

需明确区分：

| 字段 | 含义 |
|---|---|
| `pending_id` | 待处理操作唯一标识（新增） |
| `kind/action` | HITL 类型：`tool_approval` / `mcp_auth_required` / 未来扩展 |
| `tool` | 工具名称 |
| `task` | 自然语言任务描述 |
| `arguments` | **实际准备传给 MCP Tool 的结构化参数** |
| `safety` | 权限评估结果 |
| `provider` | 授权 provider（auth 场景） |
| `scopes` | 请求权限 |
| `authorize_url` | 浏览器授权地址 |
| `resource_metadata` | MCP 资源元数据（如有） |
| `redirect_uri` | OAuth 回调地址（按需脱敏/展示） |
| `expires_at` | 授权流程/pending 过期时间（新增） |
| `resume_strategy` | 恢复方式说明（新增，可选） |
| `status` | `pending/authorized/expired/failed/cancelled`（新增，可选） |

注意：**OAuth `state` 不应作为客户端管理 pending 的唯一标识**；`state` 是 OAuth 协议字段，`pending_id` 是 Agent HITL 字段。

---

## 5. 执行顺序（调整后）

> 原 M1“契约冻结”过早。必须先完成服务端基线修正。

### M0：服务端基线修正（前置阻塞）

- [x] 新建正式 `/v1/agents/*` HTTP API（Host Adapter），注册到 `main.py`，受 `/v1` 鉴权保护。
- [x] 实现 `session_id/run_id/pending_id` 隔离与定位；移除全局 runtime 复用导致的跨会话污染。
- [x] 实现状态查询（至少 run status + pending）。
- [x] 实现决策幂等性与冲突处理。
- [x] 修复 `auth.py` admin token 日志泄露。
- [x] 将 `webbrowser.open()` 改为可配置：远程/通用模式默认关闭，仅本地开发模式可选开启。
- [x] 补齐/修正服务端测试与文档（`EXTERNAL_AUTH.md`、Agent API 文档）。

已实现基线：

- `interfaces/http/routes/agent_routes.py`：`POST /v1/agents/runs`、`GET /v1/agents/runs/{run_id}`、`POST /v1/agents/runs/{run_id}/decisions`、`GET /v1/agents/sessions/{session_id}/status`。
- `AgentRunManager` 按 run 创建独立 runtime，按 `run_id/session_id` 定位；决策要求 `session_id/pending_id` 匹配，重复 `pending_id` 决策幂等。
- `AgentRuntime` pending payload 增加 `pending_id`；决策支持 `approve/reject/authorization_completed/cancel`；`authorization_completed` 在重放前校验 provider 凭证状态为 `connected`。
- `LLP_AUTH_OPEN_BROWSER` 默认 `false`；仅受信本地桌面会话可显式开启。
- 测试：`tests/test_agent_host_api.py`，并登记到 CI/todo map。

### M1：统一 Agent / HITL 契约

- [ ] 固定 Run、Status、Decision、Event 数据结构（JSON Schema/文档）。
- [ ] 引入 `pending_id`，区分 OAuth `state`。
- [ ] 决策类型：`approve` / `reject` / `authorization_completed` / `cancel`。
- [ ] `authorization_completed` 必须校验 provider 凭证状态后才可重放。
- [ ] 明确 `task` vs `arguments`（结构化工具参数）。
- [ ] 明确状态机、错误码、过期与取消语义。

### M2：meta-note 最小接入（需在 meta-note 仓库验证现状）

- [ ] 配置服务端地址与客户端鉴权（主进程安全存储）。
- [ ] 封装 Agent API Client（TypeScript 类型对齐）。
- [ ] 实现 Agent run/status 展示。
- [ ] 完成 `tool_approval` 批准/拒绝闭环。
- [ ] 处理 401/403/网络错误/FAILED 状态。

### M3：OAuth 授权迁移到客户端

- [ ] 服务端仅生成授权指令（`authorize_url`、`scopes`、`expires_at` 等），不自动开浏览器。
- [ ] Electron 主进程校验 URL 并打开浏览器（`shell.openExternal` 白名单/安全策略）。
- [ ] UI 展示授权状态、提供“我已完成授权，继续”操作，调用 `authorization_completed` 决策。
- [ ] 处理回调部署模式（本地 localhost / 远程 HTTPS callback）；客户端接收 code 模式作为后续设计项。
- [ ] 原工具调用重放成功，不要求用户重新描述任务。

### M4：可靠性与安全加固

- [ ] 多会话并发、重复决策、重放幂等测试。
- [ ] OAuth 过期/取消/失败/非法 URL 测试。
- [ ] 远程服务端 + 本地客户端回调测试。
- [ ] 鉴权、日志脱敏、安全审查。
- [ ] `meta-note` 与本仓库文档同步。

---

## 6. 验收用例（必须补充）

| 测试场景 | 预期结果 |
|---|---|
| 两个 session 同时运行 | 不共享或覆盖 Runtime 状态 |
| A 会话等待审批，B 会话继续执行 | A 的审批只影响 A |
| 重复提交同一个批准请求 | 工具不会重复执行（幂等） |
| 未完成 OAuth 就点击继续 | 服务端拒绝恢复，返回明确状态 |
| OAuth state 过期 | 返回明确的授权过期状态，可重新发起 |
| 用户取消浏览器授权 | Agent 进入取消/等待重试/失败的明确状态 |
| 服务端重启后恢复任务 | 根据持久化状态恢复，或明确报告不可恢复 |
| 客户端网络中断后重连 | 可重新获取当前状态及 pending 信息 |
| 客户端尝试访问未授权 Provider | 服务端拒绝执行 |
| 非法 `authorize_url` | Electron 不打开链接，记录安全告警 |
| `authorization_completed` 但凭证无效 | 服务端拒绝重放，不执行工具 |
| Renderer 被注入恶意 URL | 主进程校验拦截，Renderer 无法直接 openExternal 任意 URL |

---

## 7. meta-note 侧任务清单（M2/M3，待仓库实测后细化）

> 以下为规划项，实施前需在 `meta-note` 仓库核对现有 API Client、IPC、安全配置、`openExternal` 白名单实现。

### 7.1 配置与鉴权

- [ ] 配置 `LOCAL_LLM_PROVIDER` / Agent base URL。
- [ ] 主进程安全存储 token；请求注入 `Authorization: Bearer ...`。
- [ ] 文档化端点鉴权边界。

### 7.2 Agent API 客户端

- [ ] 封装 run/status/decision/events API。
- [ ] 定义 TS 类型：Run、Status、Pending、Decision、Error。
- [ ] 处理 401/403/409（冲突/幂等）/网络错误。

### 7.3 HITL UI

- [ ] `tool_approval`：展示 tool/task/**结构化 arguments**/safety，批准/拒绝。
- [ ] `mcp_auth_required`：展示 provider/scopes/过期时间；“打开授权链接”（主进程校验后 openExternal）；“我已完成授权，继续”（发送 `authorization_completed`）；可选状态轮询。
- [ ] 会话状态视图：running/waiting_human/completed/failed/cancelled。

### 7.4 安全

- [ ] `openExternal` 仅允许校验通过的 `https` 授权 URL。
- [ ] 不记录 token/secret/code_verifier。
- [ ] 授权前二次确认（可配置）。

---

## 8. 非目标 / 后续事项

- 不在 M0-M3 中强制实现“客户端自行接收 OAuth callback 并提交 code 给服务端交换”（需重新设计 PKCE/state 持有模型）。
- 不在本计划中将 agent 全量迁移到 Electron；服务端保留 Runtime。
- 多用户/多租户隔离不在当前单用户模型范围内，但 API 设计应避免阻塞未来扩展（session/run/pending_id 已预留）。