# TODO_CLIENT — 客户端 Agent/HITL 对接任务清单

> 状态：M0 服务端基线已完成（commit `94bb988`）。本文档面向 `meta-note` 或其他 Host 客户端，说明当前可对接的契约、客户端必须完成的任务、以及服务端尚未冻结的部分。

## 1. 当前结论

- Agent 执行仍在 `local-llm-provider` 服务端；客户端负责 HITL 展示、用户确认、浏览器打开、决策提交。
- 服务端已提供正式 `/v1/agents/*` Host Adapter，不再使用旧的未注册 `/agents/*` controller。
- 服务端默认**不会**自动打开浏览器（`LLP_AUTH_OPEN_BROWSER=false`）。客户端必须根据 `pending.authorize_url` 自行处理授权跳转。
- 统一 HITL 模型：`status=waiting_human` + `pending` payload，通过 `kind/action` 区分 `tool_approval` 和 `mcp_auth_required`。

## 2. 服务端当前可用契约（M0）

### 2.1 Agent API

所有 `/v1/*` 需要 `Authorization: Bearer <ADMIN_TOKEN>`。

| 方法 | 路径 | 用途 |
|---|---|---|
| POST | `/v1/agents/runs` | 创建并执行一次 run |
| GET | `/v1/agents/runs/{run_id}` | 查询 run 状态 |
| POST | `/v1/agents/runs/{run_id}/decisions` | 提交 HITL 决策 |
| GET | `/v1/agents/sessions/{session_id}/status` | 查询 session 最新 run 状态 |

#### 创建 run

请求：

```json
{
  "query": "用户任务",
  "session_id": "optional-client-session-id",
  "start_agent": "qa",
  "context": {}
}
```

响应关键字段：

```json
{
  "run_id": "uuid",
  "session_id": "session-id",
  "status": "running|waiting_human|completed|failed|...",
  "current_agent": "agent-name",
  "pending": { "...": "..." },
  "state": { "...": "..." }
}
```

#### 提交决策

请求：

```json
{
  "session_id": "session-id",
  "pending_id": "pending-id",
  "decision": "approve|reject|authorization_completed|cancel",
  "feedback": "optional",
  "data": {}
}
```

语义：

| decision | 适用场景 | 服务端行为 |
|---|---|---|
| `approve` | 工具审批通过 | 重放原工具调用 |
| `reject` | 拒绝当前操作 | 记录拒绝并按 runtime 流转 |
| `authorization_completed` | 用户已在浏览器完成外部授权 | 校验 provider 凭证状态为 `connected` 后重放；未授权则拒绝 |
| `cancel` | 放弃当前等待 | 取消/拒绝当前 pending |

错误约定（当前实现）：

- `400`：状态不允许或请求无效
- `404`：run/session 不存在
- `409`：`session_id` 不匹配、`pending_id` 不匹配、冲突

幂等：同一 `pending_id` 重复提交相同决策不应重复执行工具。

### 2.2 Pending payload（当前字段）

当前可能出现字段：

| 字段 | 说明 |
|---|---|
| `pending_id` | HITL 待处理唯一标识，客户端决策必须携带 |
| `kind` / `action` | `tool_approval` 或 `mcp_auth_required` |
| `agent` | 产生 pending 的 agent |
| `tool` | 工具名 |
| `task` | 任务描述（当前可能偏描述性） |
| `arguments` | 工具参数（当前可能含描述性占位，客户端需防御性展示） |
| `safety` | 安全级别 |
| `provider` | 授权 provider，如 `github` |
| `scopes` | 请求权限 |
| `authorize_url` | 浏览器授权地址 |
| `resource_metadata` | MCP 资源元数据 |
| `redirect_uri` | OAuth 回调地址 |
| `state` | OAuth state，**不是** pending 管理主键 |

M1 待补字段：`expires_at`、`resume_strategy`、`status`、更严格的 `task/arguments` 语义、完整错误码/状态机。

### 2.3 Auth API 边界

- `/v1/*`：需要 ADMIN_TOKEN。
- `/auth/{provider}/callback`、`/auth/{provider}/device`、`/auth/{provider}/device/poll`：公开路径，供浏览器/CLI 完成流程。
- 其他 `/auth/*`：需要 ADMIN_TOKEN。

客户端可选使用：

```http
GET /auth/{provider}/status
Authorization: Bearer <ADMIN_TOKEN>
```

返回 `connected | expired | missing` 等元数据，不返回 access token。

## 3. 客户端必须完成的任务

### A. 基础接入（阻塞）

- [ ] **A1. 配置服务端地址与鉴权**
  - 在客户端配置 `Agent Provider Base URL`（本地默认 `http://127.0.0.1:8434`）。
  - 主进程/安全后端读取 ADMIN_TOKEN，注入 `Authorization: Bearer ...`。
  - Renderer/前端页面不得直接持有或记录 ADMIN_TOKEN。
  - 验收：未配置 token 时能给出明确 401 提示；token 不出现在日志/UI。

- [ ] **A2. 封装 Agent Host API Client**
  - 封装 `createRun`、`getRun`、`getSessionStatus`、`submitDecision`。
  - TypeScript 类型至少包含：`RunRequest`、`RunResponse`、`PendingAction`、`DecisionRequest`、`AgentError`。
  - 统一错误处理：401/403/404/409/400/网络超时。
  - 验收：任意 API 调用失败都有可诊断错误，不静默吞掉。

- [ ] **A3. 会话与 run 状态管理**
  - 客户端维护 `session_id`；每次 run 保存 `run_id`。
  - UI 状态机至少覆盖：`idle/running/waiting_human/completed/failed/cancelled`。
  - 应用重连或重启后，可通过 `getRun`/`getSessionStatus` 恢复当前状态。
  - 验收：网络中断后重新打开页面，能恢复到等待审批/等待授权状态。

### B. HITL 工具审批（M2）

- [ ] **B1. tool_approval UI**
  - 当 `pending.kind == "tool_approval"`，展示：工具名、任务、结构化参数（JSON 折叠）、安全级别、风险提示。
  - 提供“批准”“拒绝”按钮。
  - 批准提交：`decision=approve`；拒绝提交：`decision=reject`，可带 `feedback`。
  - 验收：批准后 run 继续执行；拒绝后 run 按服务端状态流转，UI 显示明确结果。

- [ ] **B2. 防重复提交与并发保护**
  - 同一 `pending_id` 在请求进行中禁用按钮，避免重复点击。
  - 收到 200 后刷新状态；收到 409 时刷新 run 状态而不是盲重试。
  - 验收：快速重复点击不会造成重复工具执行或 UI 状态错乱。

### C. MCP 授权 HITL（M3）

- [ ] **C1. mcp_auth_required UI**
  - 当 `pending.kind == "mcp_auth_required"`，展示 provider、scopes、资源信息、授权说明。
  - 展示 `authorize_url` 的目标域名摘要，不展示 secret/token/code_verifier。
  - 提供“打开授权链接”“我已完成授权，继续”“取消”操作。
  - 验收：用户能理解为什么被阻塞、需要授权什么、下一步做什么。

- [ ] **C2. 安全打开浏览器**
  - 仅主进程/受信层执行 URL 校验与 `shell.openExternal`。
  - 校验规则：
    - 协议必须是 `https:`
    - 禁止 `javascript:`、`file:`、`data:`、空协议
    - 禁止 URL 内嵌用户名/密码
    - 校验域名在允许列表或与 provider 授权元数据一致；未知域名需用户二次确认
  - 验收：非法 URL 不打开；renderer 无法直接打开任意外部链接。

- [ ] **C3. 授权完成恢复**
  - 用户点击“我已完成授权，继续”时，提交 `decision=authorization_completed`。
  - 建议先调用 `/auth/{provider}/status` 确认 `connected`，未连接则提示用户先完成授权。
  - 若服务端返回“未授权/凭证无效”，UI 保持可恢复状态，不误报成功。
  - 验收：授权完成后原 MCP 工具调用自动重放成功，无需用户重新输入任务。

- [ ] **C4. 取消与过期体验**
  - 用户取消授权时提交 `decision=cancel` 或按产品约定的取消流程。
  - 遇到授权过期/失效时提示重新发起；由于服务端 M1 尚未提供完整 `expires_at`，客户端需以状态查询和错误提示防御。
  - 验收：取消、过期、失败都能回到可理解状态。

### D. 安全与可观测性

- [ ] **D1. 日志与隐私**
  - 不记录 ADMIN_TOKEN、OAuth access/refresh token、client secret、code_verifier、完整授权码。
  - 日志只记录 `run_id/session_id/pending_id/provider/decision/status` 等必要元数据。
  - 验收：日志审查无敏感凭证。

- [ ] **D2. 鉴权边界文档**
  - 在 meta-note 文档中写清：`/v1/*` 受保护；`/auth/*/callback|device|device/poll` 公开；其他 `/auth/*` 受保护。
  - 写清本地单用户模式与远程部署模式差异。
  - 验收：开发者能按文档完成本地联调。

### E. 测试与联调

- [ ] **E1. 客户端自动化测试**
  - API client 单测：请求头、错误映射、409 幂等处理。
  - UI/状态机测试：tool_approval 批准/拒绝；mcp_auth_required 打开链接/完成授权/取消。
  - 安全测试：非法 authorize_url 被拦截。
  - 验收：核心 HITL 路径有回归测试。

- [ ] **E2. 端到端联调清单**
  - 本地 `local-llm-provider` + meta-note。
  - 场景 1：普通 agent run 完成。
  - 场景 2：tool_approval 批准/拒绝。
  - 场景 3：GitHub MCP 未授权 -> mcp_auth_required -> 浏览器授权 -> authorization_completed -> 工具重放。
  - 场景 4：重复点击批准/继续，不重复执行。
  - 验收：四个场景均可复现并通过。

## 4. 建议实施顺序（客户端）

1. **C0 配置与 API Client**：完成 A1-A3，先能创建 run、查询状态、处理 401/409。
2. **C1 工具审批闭环**：完成 B1-B2，不依赖浏览器 OAuth。
3. **C2 授权迁移到客户端**：完成 C1-C4，接管 authorize_url 打开与授权完成恢复。
4. **C3 加固**：完成 D1-D2、E1-E2，补齐安全和回归。

## 5. 客户端验收标准

- [ ] 客户端不调用旧 `/agents/*`，只调用 `/v1/agents/*`。
- [ ] `tool_approval` 可完成批准/拒绝，状态正确刷新。
- [ ] `mcp_auth_required` 可由客户端安全打开浏览器并在授权后恢复原工具调用。
- [ ] `pending_id` 被作为 HITL 决策主键；OAuth `state` 不被当作 pending 主键。
- [ ] 重复决策不会导致工具重复执行。
- [ ] `authorization_completed` 前后能正确处理“未授权”错误。
- [ ] 敏感凭证不进入日志、UI、崩溃报告。

## 6. 服务端已知缺口（客户端需防御）

- M1 未完全冻结：pending 缺 `expires_at/resume_strategy/status` 生命周期字段。
- `task/arguments` 可能仍含描述性占位，客户端应展示但不要假设它是完美 schema。
- 当前 run 为同步执行返回；长任务可能需要客户端超时/加载策略，后续服务端可能补事件流。
- 远程部署仍使用 ADMIN_TOKEN 模型；正式远程部署前需要可撤销、限权 client credential。
- OAuth 回调远程部署模型仍需按部署方式确认：本地 localhost 优先；远程需 HTTPS 可达 callback；客户端接收 code 模式暂不支持。