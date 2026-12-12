# TODO — 外部平台授权与按需认证

Figma OAuth Provider、REST client/agent、基础 HITL 和共享 Runtime 安全语义已实现；CI targeted regression 为 331 passed。已核查 Figma 官方 REST Scope 文档、REST OpenAPI、Plugin API 与 MCP 文档：`selections:read` 虽有 scope 定义，但官方没有公布可供 REST OAuth 客户端调用的最近选区 endpoint，因此该项保留为未实现项。

## 通用目标与约束

让用户能够主动授予外部平台账号权限，并支持任务执行过程中遇到未授权时暂停任务、要求用户完成授权，然后恢复原来的工具调用。GitHub OAuth 协议与凭证流程已完成；共享 Agent Runtime 的授权恢复安全语义和 Figma OAuth/REST 主链路已完成，并通过 CI targeted regression。Figma 的 `selections:read` scope 有官方说明，但 REST OpenAPI 未定义对应 endpoint；Plugin API 的 `PageNode.selection` 和 MCP 的 `get_design_context` 属于不同运行/接入方式，不能当作本项目 REST endpoint 使用。

通用约束：

- 本项目保持单用户客户端模型，不引入多用户身份体系。
- 外部 MCP server 是独立组件；本项目只作为 MCP client 通过 stdio、HTTP、SSE 连接。
- MCP 工具和非 MCP 原生工具可以共用 Agent 工具注册、权限检查及 HITL 生命周期，但不得把普通 REST API 伪装成 MCP server。
- OAuth provider 负责平台协议差异；OAuthFlows 负责通用授权生命周期、凭证保存、状态和审计。
- 凭证按 provider 保存在现有 credential store；环境变量 fallback 必须明确区分 OAuth client 配置与用户访问凭证。
- 授权动作与业务写操作审批是两个独立的安全决策。完成 OAuth 授权不等于批准评论、删除等业务写操作。
- GitHub OAuth 协议与凭证流程已完成；共享 Agent Runtime 的授权恢复安全语义已实现并通过 CI 验证。Figma 同样以用户 OAuth 为目标方案，不使用 PAT。

## 调研结论

| 方案 | 形态 | 认证能力 | 结论 |
| --- | --- | --- | --- |
| `github/github-mcp-server` Remote | GitHub 托管 HTTP，URL 为 `https://api.githubcopilot.com/mcp/` | 标准 OAuth 2.1 + PKCE；OAuth 由 MCP host/client 完成；不支持 Dynamic Client Registration | 标准方案，需补齐 host 侧 MCP OAuth 发现与授权流程 |
| `github/github-mcp-server` Local | 官方 Docker/二进制，stdio | github.com 官方构建内置 OAuth 登录、浏览器 PKCE、device-code fallback、PAT、GitHub App installation token | 首选本地方案；token 默认仅内存，PAT 设置时优先 |
| `@modelcontextprotocol/server-github` | npm，已归档/不维护 | PAT/token 配置，无现代 OAuth 登录能力 | 不建议新项目使用 |
| 第三方托管 MCP 网关 | 平台各异 | 可能有平台自己的 OAuth，也可能仅 API key/PAT/专有登录 | 逐个按文档验证，不能默认认为自带 OAuth |
| 其他 GitHub 相关 MCP | 代码索引、静态分析、本地 git 等 | 多为本地凭据/PAT，少见完整 OAuth | 与 GitHub 平台读写授权需求不同，不作为主线 |

参考资料：

- <https://github.com/github/github-mcp-server>
- <https://github.com/github/github-mcp-server/blob/main/docs/host-integration.md>
- <https://github.com/github/github-mcp-server/blob/main/docs/oauth-login.md>
- <https://github.com/github/github-mcp-server/blob/main/docs/remote-server.md>
- <https://docs.github.com/en/copilot/how-tos/provide-context/use-mcp/set-up-the-github-mcp-server>

## 当前状态

已具备：

- `/auth/{provider}/authorize|callback|device|device/poll|refresh|revoke|installation|status`
- GitHub OAuth App / Device Flow / GitHub App installation token 的后端流程
- 单用户按 provider 的 credential 存储与环境变量 fallback
- HTTP/SSE MCP 的 Bearer token 注入
- 401 后尝试 refresh 并重试一次
- MCP 与 REST callable 共用工具注册和权限执行基类；`authorization_completed` 只恢复身份，写操作转为独立 `operation_approval`，并通过统一 PermissionManager gate
- HTTP MCP 401 归一化为 `MCPAuthRequiredError`，agent 生成 authorize URL 并触发浏览器跳转
- auth-required 返回 `NEEDS_HUMAN`；Runtime 按 pending kind 校验 decision，读操作走普通执行入口恢复，写操作必须独立审批
- `.env.example` / `README.md` / `EXTERNAL_AUTH.md` 已说明标准 OAuth 配置与注册方式
- 相关测试已加入 CI 和 TODO test map
- `/auth/{provider}/status` 返回 `connected`、`expired`、`missing` 三类状态
- 统一人类介入 pending payload：`WAITING_HUMAN` + `pending_human_tool`，通过 `kind/action` 细分审批与授权
- 审计事件覆盖 auth required、authorization started/completed、replay succeeded/failed
- Remote MCP OAuth 发现：401 `WWW-Authenticate` resource_metadata -> protected resource metadata -> authorization server metadata -> PKCE web flow，带 discovered endpoints 的 token 交换/refresh

当前缺口：

- GitHub OAuth 协议、凭证和 Remote MCP OAuth 发现流程已具备；共享 AgentRuntime 已改为按 Pending Kind 校验 Decision，并将授权恢复、业务写审批和非幂等结果确认分离。CI targeted regression 已通过。
- Figma OAuth Provider、凭证刷新/撤销、REST client、共享 callable agent、基础 REST 工具和 HITL 已实现。最近选区已按官方资料核查：REST Scope 文档只定义 `selections:read` 的权限含义，没有给出可调用的 REST endpoint；官方 REST OpenAPI 也没有对应 path/operation。Plugin API 的 `PageNode.selection` 只能在插件运行上下文读取当前页面选区；官方 MCP 的 `get_design_context` 可处理选区，但桌面 MCP 使用当前选区，Remote MCP 需要用户提供文件/图层链接。两者都不是本项目 Figma REST Agent 可调用的 REST endpoint。该能力暂不实现，禁止猜测 URL 或将 Plugin/MCP API 伪装为 REST。

## 已完成任务

- [x] 确认支持的接入矩阵：官方 local stdio + OAuth、官方 remote HTTP + 标准 MCP OAuth、第三方支持标准 OAuth 的 MCP。
- [x] Agent 层主动授权：在需要授权时生成 authorize URL，直接触发系统浏览器跳转；同时返回授权状态/链接给调用方。
- [x] 在 MCP transport 层把 401、`WWW-Authenticate`、`unauthorized`、`no refresh token` 归一化为 auth-required 错误。
- [x] 在 MCP agent 层将 auth-required 错误转换成 `NEEDS_HUMAN`，并携带 provider、scopes、授权 URL 或 device code。
- [x] 增加 `handle_decision()` 的授权恢复与审批状态机；授权恢复通过普通执行入口，写操作独立审批并经过统一权限 gate。
- [x] 增加测试并复用已登记的 `scripts/todo_test_map.json` 与 `.github/workflows/ci.yml` 测试文件。
- [x] 更新 `README.md`、`EXTERNAL_AUTH.md` 和 `.env.example`，说明标准 OAuth 配置、注册方式与 callback。

## 剩余任务

- [x] 规范授权状态查询响应，支持 `connected`、`expired`、`missing` 三类状态。
- [x] 统一人类介入 pending payload：保持 `WAITING_HUMAN` + `pending_human_tool` 统一模型，用 `action/kind` 细分审批与授权，并确保字段完整（provider、scopes、tool、task、arguments、authorize_url 等）。
- [x] 补全审计事件：auth required、authorization started、authorization completed、replay succeeded/failed。
- [x] 对官方 Remote GitHub MCP 补齐标准 MCP OAuth host 流程，不使用 PAT、不使用 DCR。
- [x] 为 Remote MCP OAuth 发现、状态查询、审计事件补充新的测试文件，并登记到 CI 与 TODO test map。

## 标准 Remote GitHub MCP OAuth 流程（任务 5）

目标：对接官方 Remote GitHub MCP `https://api.githubcopilot.com/mcp/` 时，使用标准 MCP OAuth 2.1 + PKCE，不使用 PAT，不使用 Dynamic Client Registration。

步骤：

1. **预注册客户端**
   - 在 GitHub 创建 OAuth App 或 GitHub App，配置 callback URL（如 `http://localhost:8434/auth/github/callback`）。
   - 将 `client_id` / `client_secret` 配置到本项目环境变量；不依赖 Dynamic Client Registration。

2. **发起 MCP 请求并处理 401**
   - 客户端向 Remote MCP endpoint 发起 `initialize`/`tools/list` 等请求。
   - 若返回 401，读取 `WWW-Authenticate`，提取 `resource_metadata` 等参数。

3. **发现 OAuth 元数据**
   - 请求 protected resource metadata（MCP server 提供的 resource metadata URL）。
   - 从 metadata 获取 authorization server。
   - 请求 `/.well-known/oauth-authorization-server` 获取 `authorization_endpoint`、`token_endpoint`、支持的 PKCE/method 等。

4. **浏览器授权码 + PKCE**
   - 生成 `state`、`code_verifier`、`code_challenge(S256)`。
   - 生成 `authorize_url`，由客户端打开系统浏览器跳转。
   - 用户在 GitHub 网页完成授权。
   - GitHub 回调到本地 `redirect_uri`，后端用 `code + code_verifier` 换取 access token/refresh token。

5. **带 token 调用 MCP**
   - 将 access token 放入 `Authorization: Bearer <token>` 请求头。
   - 保存 token、scope、expires_at、refresh_token。

6. **刷新与恢复**
   - token 过期或 401 时先尝试 refresh token。
   - refresh 失败则返回 `NEEDS_HUMAN` 授权动作，用户重新浏览器授权后恢复原 MCP 调用。

## 推荐落地顺序

1. **先打通 agent 主动授权**：agent 层在检测到缺授权时调用现有 OAuth flow 生成 `authorize_url`，直接触发系统浏览器跳转；回调命中本地服务后保存 token，调用方可轮询 `/auth/github/status`。
2. **再打通按需授权闭环**：auth-required -> `NEEDS_HUMAN` 授权动作 -> 用户完成授权 -> resume -> 重放原 MCP 调用。
3. **最后增强 Remote OAuth**：按上面的标准 MCP 401 发现与 PKCE host 流程实现，并验证组织策略、scope 与 token refresh。

## 验收标准

- 用户未授权时，agent 可直接触发浏览器跳转完成 GitHub OAuth，授权完成后状态变为已连接。
- 用户未授权但任务需要 GitHub 工具时，任务进入等待人类状态，并返回清晰、可执行的授权动作。
- 用户完成授权后，不需要重新描述任务，原 MCP 工具调用自动重放。
- 授权流程使用标准 OAuth，不依赖 PAT。
- 所有认证、失败、恢复、重放事件都有审计记录。
- 不引入多用户数据模型。

## Figma 授权与用户账号 API

### 付费结论

授权本身不收费，代表用户调用核心 REST API 也不需要购买席位。免费 Starter 账号可以注册 OAuth app、在浏览器里完成授权，并用 access token 以该用户身份调用 `https://api.figma.com`。

付费改变的是额度和一部分高级端点，不改变“能不能授权”：

- 速率按席位、端点层级、以及**被访问资源所在的套餐**计算。View / Collab 对 Tier 1（`GET file`、`GET file nodes`、`GET images`）是按月的低额度：文档表格写最多 20 次/月，同页示例仍提到 Starter 文件内容大约 6 次/月，高峰时可能更低。Tier 2（评论、版本、文件夹、webhook 等）和 Tier 3（用户、文件元数据、组件样式等）在免费档也有每分钟上限。实现时以 `429` 的 `Retry-After`、`X-Figma-Plan-Tier`、`X-Figma-Rate-Limit-Type` 为准，不把次数写死。
- 变量读写、库分析、组织活动日志、AI 用量、开发者日志、Discovery，以及复制文件、创建文件夹、创建团队、邀请成员，需要 Professional、Enterprise 或 Governance+。这些不进入本轮默认 scope。
- 官方 Remote MCP `https://mcp.figma.com/mcp` 在 Starter 上也能连，但 View / Collab / Starter 只有最多 20 次工具调用/月；写到草稿以外需要 Full seat；桌面 MCP 需要付费计划上的 Dev 或 Full seat。自定义 MCP host 还不在 [Figma MCP Catalog](https://www.figma.com/mcp-catalog/) 里，官方要求新客户端加入 waitlist。因此官方 MCP 不能作为本轮主线。
- `generate_image`、`generate_vector_illustration`、`send_prompt` 会消耗 Figma AI credits。本轮不调用这些能力。

参考资料：

- <https://developers.figma.com/docs/rest-api/>
- <https://developers.figma.com/docs/rest-api/authentication/>
- <https://developers.figma.com/docs/rest-api/oauth-apps/>
- <https://developers.figma.com/docs/rest-api/scopes/>
- <https://developers.figma.com/docs/rest-api/rate-limits/>
- <https://github.com/figma/rest-api-spec/blob/main/openapi/openapi.yaml>
- <https://developers.figma.com/docs/plugins/api/properties/PageNode-selection/>
- <https://developers.figma.com/docs/figma-mcp-server/tools-and-prompts/>
- <https://developers.figma.com/docs/figma-mcp-server/remote-server-installation/>
- <https://developers.figma.com/docs/figma-mcp-server/>
- <https://developers.figma.com/docs/figma-mcp-server/rate-limits-access/>
- <https://www.figma.com/pricing/>

### 目标

沿用现有 GitHub OAuth Provider 与凭证模型：用户主动授予自己的 Figma 账号权限；任务执行中发现未授权时暂停，要求用户完成浏览器授权。授权完成只恢复身份认证：读操作通过普通工具执行入口恢复原调用；写操作必须转为独立的 `operation_approval` pending，用户再次批准且通过权限 gate 后才能执行。授权完成后，可以用该用户的 token 调用其账号有权访问的 Figma REST API。

本轮要打通的是 **OAuth 2 授权码 + PKCE，然后以用户身份调用 REST API**。不把官方 Figma MCP 当作依赖。

### 约束

- 保持单用户客户端，不引入多用户身份体系。凭证仍按 provider 存在现有 JSON store，环境变量只作 fallback。
- 使用标准 OAuth，不用 personal access token，也不用 Organization / Enterprise 才有的 plan access token。
- 只走浏览器授权码流程。Figma 不支持 device code，也不支持把授权页嵌进 WebView。
- OAuth app 注册成用户自己团队上的 **private app**。Private app 发布不需要 Figma 审核，免费团队即可。Public app 的社区审核不在本轮。
- 授权后的调用范围等于该用户在 Figma 里本来就有的文件、文件夹和团队权限。scope 不能越过资源权限。
- 默认 scope 只包含免费档可用的读写。套餐门槛 scope 不放进默认授权，遇到 403 时返回明确的套餐限制，不重试授权。
- 复用 `/auth/{provider}/*`、credential store、状态查询、审计、`NEEDS_HUMAN` 和授权后重放。不为 Figma 新开一套路由。

### 接入结论

| 方案 | 形态 | 认证能力 | 结论 |
| --- | --- | --- | --- |
| Figma REST API + OAuth app | `https://api.figma.com`，授权页 `https://www.figma.com/oauth` | 授权码 + 可选 PKCE S256；Basic 交换 token；refresh token；Bearer 调用 | 本轮主线。免费账号可授权并调用核心 API |
| Personal access token | 用户在设置里手工生成 | 等同该用户，无浏览器授权 | 不作为目标方案，与 GitHub 不用 PAT 一致 |
| Plan access token | 组织级、管理员发放 | 不绑定单个用户 | 仅 Organization / Enterprise，不采用 |
| 官方 Remote MCP | `https://mcp.figma.com/mcp` | 服务端自己的 OAuth，不接收我们保存的 Bearer | 客户端有目录白名单；免费额度极低。不作为主线 |
| 官方 Desktop MCP | Figma 桌面应用本地服务 | 依赖已登录的桌面会话 | 需要付费计划的 Dev 或 Full seat，不采用 |

### 免费档默认 API

默认请求这些 scope，并在授权后能实际调用对应端点：

| Scope | 代表用户能做的事 |
| --- | --- |
| `current_user:read` | 读取授权用户的名字、邮箱、头像 |
| `file_metadata:read` | 读取用户可访问文件的元数据 |
| `file_content:read` | 读取文件节点和编辑器类型。免费档额度很低，调用方必须缓存 |
| `file_comments:read` | 读取评论 |
| `file_comments:write` | 发表、删除评论和评论反应 |
| `file_versions:read` | 读取版本历史 |
| `folders:read` | 列出文件夹和其中的文件 |
| `folder_metadata:read` | 读取文件夹元数据 |
| `library_content:read` | 读取已发布的组件和样式 |
| `library_assets:read` | 读取单个已发布组件或样式 |
| `selections:read` | 读取用户在可访问文件中的最近选区 |

明确不放进默认 scope，文档里标明原因：

- `file_variables:read` / `file_variables:write`、`library_analytics:read`、`org:*`：Enterprise，部分还要 Governance+ 和管理员。
- `file_duplicate:write`、`folders:write`、`teams:write`、`team_members:write`：仅 Enterprise 上的 private app。
- `teams:read`：仅 Professional、Organization、Enterprise 上的 private app。
- `files:read`：已废弃的过宽 scope，不使用。
- `file_dev_resources:*` 和 `webhooks:*`：是否对免费 Starter 开放不稳定。本轮不放进默认授权；若后续确认免费可用，再单独加 scope，不改授权主流程。

### 实现边界与待确认项

- Figma 官方 [Scopes 文档](https://developers.figma.com/docs/rest-api/scopes/) 将 `selections:read` 描述为“Read most recent selection in files you can access”，但 scope 说明本身没有定义请求方法、路径、参数或响应结构。已核查官方 [REST OpenAPI specification](https://github.com/figma/rest-api-spec/blob/main/openapi/openapi.yaml)，当前版本没有任何 selection path/operation，也没有 operation 声明使用 `selections:read`；官方 [REST API 总览](https://developers.figma.com/docs/rest-api/) 指向该 OpenAPI 作为 REST 接口规范。因此目前只能确认 scope 被公开列出，不能据此构造 API 请求。
- 容易混淆的官方接口不属于 REST 最近选区 API：① [Plugin API `PageNode.selection`](https://developers.figma.com/docs/plugins/api/properties/PageNode-selection/) 是插件运行时对象属性，读取插件当前页面的选中节点，不是 OAuth REST endpoint；② 官方 [MCP `get_design_context`](https://developers.figma.com/docs/figma-mcp-server/tools-and-prompts/) 是 MCP 工具，官方文档说明桌面 MCP 可使用 Figma 桌面端当前选区，Remote MCP 则要求在 prompt 中提供文件或图层链接（[Remote MCP 说明](https://developers.figma.com/docs/figma-mcp-server/remote-server-installation/)）。它们均不能作为当前 `FigmaRestClient` 的固定 REST path。
- 处理结论：保留 `selections:read` scope 的官方含义记录，但不注册工具、不猜测 URL、不通过 Plugin API 或 MCP API 伪装实现。后续只有在 Figma 官方 REST 文档或 OpenAPI 明确公布 endpoint、参数和响应契约后，才补充 REST 工具及测试。
- Figma OAuth app 必须完成新版发布流程；现有 app 需要按 Figma 2025-11-17 生效的要求重新发布。Private app 仅限关联组织，不需要 Figma 审核。
- 本任务要求使用 `POST /v1/oauth/refresh`。Figma 2025-05-16 changelog 已建议改用 `POST /v1/oauth/token` 执行 refresh，并说明旧 refresh endpoint 暂时继续支持。当前实现遵循本任务约定，升级前需确认旧 endpoint 的最终退役时间。
- 本轮 Figma REST 工具已覆盖当前用户、文件元数据/内容/节点、评论读写、版本、文件夹、发布组件和样式；评论 reactions 未单独注册工具。

### 与现有 OAuth Provider 抽象的差异及改造要求

现有 `AuthProvider` 的通用实现不能直接满足 Figma 协议。实现 Figma 前需要先补齐 Provider 与 Token 的通用扩展点，不能只在 `FigmaProvider` 内部做临时兼容。

- `infrastructure/external_auth/providers/base.py`：将 token exchange 与 refresh 的认证方式、endpoint、请求参数作为可覆盖能力。Figma 的 token 和 refresh 请求均使用 `Authorization: Basic base64(client_id:client_secret)`，`Content-Type: application/x-www-form-urlencoded`，不得把 client secret 放入 body。
- Figma token endpoint：`POST https://api.figma.com/v1/oauth/token`。
- Figma refresh endpoint：`POST https://api.figma.com/v1/oauth/refresh`，body 使用 `refresh_token`，不得复用 token endpoint。
- 授权 URL：`https://www.figma.com/oauth`，使用 authorization code + PKCE S256。scope 必须是 OAuth app 已配置 scope 的子集。
- 扩展通用 `Token` 数据结构，增加可选的 `user_id_string`，并确保 `from_dict()`、`as_dict()`、credential store、status 响应和 refresh 流程完整保留该字段。当前 `Token.from_dict()` 未承载此字段，必须同时修复缺失字段被转为空值的问题。
- 修复 `OAuthFlows.refresh()` / `_store_token()` 的覆盖策略：以旧 credential record 为基底合并 refresh 响应。响应明确返回的新 `access_token`、`refresh_token`、`user_id_string`、`scope` 才替换旧值；响应缺少字段或返回空值时保留旧值。刷新不能把原 `scopes` 覆盖为空列表；初次授权时优先保存服务端实际返回的 scope，未返回时才保存请求 scope。
- 修复 `OAuthFlows._provider()` 的实例化逻辑：存在 metadata 时也必须保留已注册 Provider 子类的行为，不能退化成通用 `AuthProvider` 并绕过子类覆盖。
- Provider 声明自身支持的能力，例如 device flow、installation、remote revoke。`OAuthFlows` 提供统一能力查询，路由根据 Provider 能力返回稳定错误，不通过捕获 `AttributeError` 或 `KeyError` 判断是否支持。
- Figma access token 默认约 90 天过期；同一 app、同一用户刷新后旧 access token 可能立即失效，客户端应使用刷新后的 Token。
- 保存 `user_id_string`，不使用响应里已废弃的数字 `user_id`。
- Figma 没有远端 token revoke endpoint。`OAuthFlows.revoke()` 必须根据 Provider 的 `supports_remote_revoke` 能力决定是否调用远端 endpoint；无论是否支持远端 revoke，成功撤销都必须删除本地凭证并写入审计。Figma 不支持远端 revoke 时应跳过远端请求后继续本地删除，不得将“不支持远端 revoke”视为失败，也不得误走 GitHub revoke URL 或访问空 endpoint。同时提示用户如需撤销 Figma 侧授权，应在 Figma 的已授权应用设置中断开。
- Figma 不支持 device flow 和 installation token；对应通用路由根据 Provider 能力返回稳定的 400 错误，不尝试调用不存在的 endpoint。

### 标准授权与调用流程

1. **注册 private OAuth app**
   - 在 <https://www.figma.com/developers/apps> 创建 app，关联用户自己的免费团队。
   - 在 Figma OAuth app 中登记 callback URL。默认值由 `FIGMA_REDIRECT_URI` 配置；未配置时使用项目明确配置的本地默认值 `http://localhost:8434/auth/figma/callback`。调用方可显式传入 redirect_uri，但必须与该 OAuth app 已登记的 URI 完全匹配。
   - 勾选上一节的默认 scope，发布为 private。
   - `FIGMA_CLIENT_ID` / `FIGMA_CLIENT_SECRET` 写入环境变量。secret 只在创建时显示一次。

2. **发起授权**
   - `GET /auth/figma/authorize` 生成 `state`、`code_verifier`、S256 `code_challenge` 和 `authorize_url`。
   - 沿用现有策略：默认不自动打开浏览器；`LLP_AUTH_OPEN_BROWSER=true` 时才在本机打开。远程部署把 URL 交给调用方。
   - 授权请求 scope 必须经过 app 配置范围校验，不允许通过请求参数扩大到 app 未配置的 scope。

3. **回调换 token**
   - Figma callback 收到 `code` 与 `state` 后，先校验并消费 state，再在同一个同步 callback 流程中立即调用 token endpoint。
   - Figma authorization code 约 30 秒过期。不得将 code 放入后台队列、延迟任务，或在二次跳转后才执行 token exchange。此限制针对 authorization code，不改变现有 OAuth state 的 TTL。
   - Token Endpoint 明确返回 code expired / invalid grant 时，转换成稳定的授权失败响应，不保存半份凭证。
   - 保存 access token、refresh token、`expires_at`、实际 scope、`user_id_string`。响应不回传 access token、refresh token 或 client secret。

4. **Figma REST Tool 接入 Agent**
   - 实现独立 `FigmaRestClient` 负责 HTTP、Bearer Token、refresh 和 Figma 错误归一化；实现 `FigmaToolAdapter` 将受支持的 Figma REST 操作注册到从现有 MCP 工具机制抽取的共享 callable 工具注册表。
   - Figma REST API 不实现成 MCP server，不新增独立 Agent Runtime，也不绕过现有 Agent 工具权限与 HITL 生命周期。
   - 每个工具固定绑定允许的 HTTP method 和 endpoint。LLM 只能提供工具定义允许的 arguments，不得自行提供任意 URL、host、HTTP method 或任意 path。
   - 对需要授权的调用，工具执行时由 FigmaRestClient 获取当前用户 Token；不得把 Token 放入 pending payload、审计内容或 Agent 可见参数。
   - 请求失败时根据错误类别返回明确结果：401 进入 auth-required；403 和 429 不进入 OAuth 授权重放。

5. **授权与原调用重放**
   - 401 且 refresh 失败时，沿用现有 auth-required → `NEEDS_HUMAN` → 授权完成 → 恢复原工具调用闭环。
   - pending 必须保存原始 tool name、完整 arguments，以及用于审计和一致性校验的 operation 描述：`method`、固定 endpoint/path、query、body、resource_id。不得保存凭证或允许重放任意 URL。
   - 当前 pending 序列化与恢复逻辑必须明确保留 operation 字段；恢复时验证 tool 仍然注册、operation 与工具定义一致，再由原 callable 重新构造请求。不能只保存 HTTP 请求后绕过工具注册表直接发送。
   - 授权动作与业务写操作审批是两个独立步骤。授权成功只解决身份认证，不代表用户批准了原来的写操作。若原调用是写操作，恢复后必须重新经过写操作权限检查；未批准时不得发出 POST / PUT / PATCH / DELETE。
   - 不得使用会跳过权限检查的 approved-execution 快捷路径来代替业务写操作审批。需要在现有 HITL 模型中区分 auth-required 与 operation-approval，并保留各自的 decision 状态。
   - 评论 POST 等非幂等操作在执行结果不确定时不得自动重放；必须先确认服务端是否已创建，或要求用户明确决定是否再次提交。

6. **状态、刷新、撤销**
   - `/auth/figma/status` 继续返回 `connected`、`expired`、`missing`。只允许返回 provider、status、token_type、`scope`、expires_at、`user_id_string` 等明确列入白名单的非敏感字段；禁止原样返回 credential record。
   - `/auth/figma/refresh` 走 Figma 独立 refresh endpoint，并按新旧 Token 合并规则保存。
   - `/auth/figma/revoke` 只删除本地凭证，不请求远端 revoke endpoint。
   - 审计继续覆盖 auth required、authorization started、authorization completed、operation approval required/decided、replay succeeded、replay failed；不得记录 token、secret 或完整敏感请求体。

### 任务

#### OAuth Provider 与凭证模型

- [x] 扩展 `infrastructure/external_auth/providers/base.py` 的 Provider 能力契约，明确 device flow、installation、remote revoke 等能力；由 `OAuthFlows` 暴露能力查询，通用路由统一返回稳定错误。
- [x] 扩展通用 `Token`：增加可选 `user_id_string`，更新 `Token.from_dict()` / `as_dict()` 和 credential store；缺失字段不得覆盖已有 `user_id_string`。
- [x] 新增 `infrastructure/external_auth/providers/figma.py` 的 `FigmaProvider`：授权 URL、PKCE、Basic token exchange、独立 refresh endpoint、响应解析。不实现 device flow 和 installation token。
- [x] 修复 `OAuthFlows.refresh()` / `_store_token()`：以旧 credential record 为基底合并 refresh 响应；只有响应明确返回非空的新值时才替换 `access_token`、`refresh_token`、`user_id_string`、`scope`。缺失字段或空值保留旧值；refresh 不得把原 `scopes` 覆盖为空列表。初次授权优先保存服务端实际返回的 scope，未返回时才保存请求 scope。
- [x] 修复 `OAuthFlows._provider()`：metadata 不能使已注册 Provider 子类退化成通用 `AuthProvider`。
- [x] 在 `infrastructure/external_auth/providers/__init__.py` 的 `PROVIDERS` / `build_provider()` 注册 `figma` 并导出 `FigmaProvider`。缺少 client id/secret 或 allowed scopes 配置时返回明确配置错误。
- [x] 增加 `FIGMA_ALLOWED_SCOPES` 配置，作为 Figma OAuth app 控制台已启用 scope 的显式镜像；`FigmaProvider` 将其声明为 `allowed_scopes`。`OAuthFlows.start_web()` 必须在保存 state 或生成 authorize URL 前校验请求 scope 是该集合的子集。默认 scope 从代码常量读取，且必须是 `allowed_scopes` 的子集。
- [x] 明确 `FIGMA_CLIENT_ID`、`FIGMA_CLIENT_SECRET`、`FIGMA_REDIRECT_URI` 是 OAuth app 配置，不是用户访问 Token。
- [x] 不将 `FIGMA_TOKEN` 或 PAT 作为 fallback。若未来增加仅用于本地调试的 PAT 模式，必须独立命名、显式开启，并且不得与 OAuth connected 状态混淆。
- [x] `OAuthFlows.revoke()` 根据 Provider 的 `supports_remote_revoke` 能力决定是否调用远端 endpoint；无论是否支持远端 revoke，成功撤销都必须删除本地凭证并写入审计。Figma 不支持远端 revoke 时应跳过远端请求后继续本地删除，不得将“不支持远端 revoke”视为失败，也不得调用空 endpoint 或误走 GitHub revoke URL。

#### 授权路由契约

- [x] `/auth/{provider}/device` 与 `/auth/{provider}/installation` 根据 Provider 能力统一处理；Figma 对两者返回 HTTP 400，错误体固定为 `{"error":{"code":"unsupported_auth_flow","provider":"figma","flow":"device|installation"}}`。不得增加仅针对 Figma 的分散路由分支。
- [x] authorize 的 `redirect_uri` 使用 `FIGMA_REDIRECT_URI` 配置默认值；路由在请求未提供该参数时，依次使用环境变量和代码中声明的本地默认值 `http://localhost:8434/auth/figma/callback`，保留现有显式传入 `redirect_uri` 的调用兼容性。调用方显式传入时仍必须与 OAuth app 已登记 URI 完全匹配；环境变量和代码默认值均不可用时返回稳定配置错误，不得猜测地址。
- [x] callback 在同步请求中校验 state 后立即 exchange code；不排队、不延迟、不二次跳转后换码。Token Endpoint 返回 code expired / invalid grant 时映射为稳定错误码，不保存凭证。
- [x] `AuthHeaders.token_info()` 与 `/auth/{provider}/status` 使用同一字段白名单，只返回 provider、status、token_type、`scope`、expires_at、`user_id_string` 等非敏感字段；`scope` 是唯一规范字段名，`user_id_string` 必须从 Token/credential record 正确保留。禁止返回 `scopes` 别名、access_token、refresh_token、client_secret、oauth_metadata 和原始 credential record。
- [x] 将 Token Endpoint / Refresh Endpoint 的 HTTP 错误归一化为稳定的 OAuth 错误，避免未捕获的 HTTPStatusError 变成 500。

#### Figma REST Tool Adapter 与 Agent/HITL

- [x] 新增独立 `FigmaRestClient`，负责固定 API host、Bearer Token、refresh、HTTP 错误分类和有限重试。
- [x] 从 `MCPTaskAgent` 抽取共享 callable 工具注册/执行层，供 MCP 与 Figma REST 工具共用；`MCPTaskAgent` 保留 MCP transport/auth 语义，Figma REST 不得伪装成 MCP 工具或 MCP server。Figma 工具注册到共享注册表并由现有 Agent Runtime 编排，不创建 Figma 专用 Agent Runtime。
- [x] 每个 Figma 工具固定声明 HTTP method 和 endpoint/path。LLM 只能提供 schema 定义的参数，不能提供任意 URL、host、method 或 path。
- [x] 为可重放操作定义结构化 operation：method、固定 endpoint/path、query、body、resource_id。pending 同时保存原始 tool name 与完整 arguments；operation 只用于审计和一致性校验，不作为任意 HTTP 请求执行入口。
- [x] 修改 pending payload 序列化和恢复逻辑，确保 operation 不丢失；恢复时验证工具仍已注册且 operation 与工具定义一致，再调用原 callable 重建请求。
- [x] 401 且 refresh 失败时进入 auth-required → `NEEDS_HUMAN`。授权完成后读操作通过普通执行入口恢复；写操作创建新的 `operation_approval` pending，不执行原 callable，等待独立批准。整个过程不要求用户重新描述任务。
- [x] 将 OAuth 授权与业务写操作审批分开处理。授权恢复后，写操作创建新的审批 pending；只有该 pending 的独立 approve decision 才可继续，并且必须重新经过权限 gate；未批准不得执行 POST / PUT / PATCH / DELETE。
- [x] 将工具权限检查提升为共享执行层的统一 gate。读操作按既有策略执行；写操作在缺少 PermissionManager、无法解析权限名或无法确认审批凭证时一律 fail closed。移除 `execute_approved()` 这种跳过 `_check_permissions()` 的执行入口，或将其改为仍必须经过统一权限 gate 的受控入口。工具的读写分类只能读取注册元数据 `effect`；缺失或未知 effect 的工具不得执行。
- [x] 评论 POST 等非幂等操作在请求结果不确定时不得自动重放，避免重复创建评论；需要明确的重复提交确认或可靠的幂等保障。启用 Agent Run 持久化时，执行前必须先持久化 `write_outcome_confirmation` 恢复 pending 和已消费的一次性审批凭证；checkpoint 写入失败时 fail closed，不发送请求。重启后只能由用户选择 `mark_completed`、`confirm_retry` 或 `cancel`。
- [x] Figma REST 覆盖当前用户、文件元数据、文件内容/节点、评论读写、版本、文件夹、已发布组件/样式。
- [ ] 最近选区：scope `selections:read` 已列入允许范围，但当前官方 REST OpenAPI 未提供对应 endpoint；待 Figma 文档明确后再实现，不得猜测 URL。

#### Agent Runtime / HITL 状态机与 pending 契约

原实现曾将 `approve` 与 `authorization_completed` 合并到无条件 replay 路径，导致写操作可能绕过 `_check_permissions()`。本轮已将共享执行逻辑抽取到 `CallableToolAgent`，Runtime 恢复时统一调用普通 `execute()`，并在执行前校验 pending/tool/schema/operation；一次性审批凭证在统一权限 gate 中绑定并消费。

**Decision API 契约**

**Pending Kind 与 Decision 合法映射**

Runtime 必须同时校验当前 Pending Kind 与提交的 Decision。Decision 即使属于 `AgentRuntime.ALLOWED_DECISIONS`，也不代表它可以用于所有 Pending。以下映射是 Runtime、HTTP API、AgentRunManager 和测试共同遵循的唯一合法组合：

| Pending Kind | Allowed Decisions |
| --- | --- |
| `mcp_auth_required` | `authorization_completed`、`reject`、`cancel` |
| `operation_approval` | `approve`、`reject`、`cancel` |
| `tool_approval` | `approve`、`reject`、`cancel` |
| `write_outcome_confirmation` | `mark_completed`、`confirm_retry`、`cancel` |

不在对应映射中的 Decision 必须拒绝，不得执行状态转换、工具调用或清理当前 Pending。特别是，`write_outcome_confirmation` 不接受 `approve` 或 `reject`：用户确认操作已完成时使用 `mark_completed`；确认目标操作尚未发生并要求再次提交时使用 `confirm_retry`；不再继续时使用 `cancel`。该 Pending 不使用普通 `reject`，避免与“拒绝执行写操作审批”的语义混淆。

- `AgentRuntime.ALLOWED_DECISIONS` 必须扩展为包含 `approve`、`reject`、`authorization_completed`、`cancel`、`mark_completed`、`confirm_retry`。`operation_approval` 是 pending kind，不是 decision 字符串；它通过当前 pending 的 `approve` 决策完成审批。
- `DecisionRequest.decision` 的 HTTP 请求校验必须与 Runtime 决策集合保持一致；非法值在路由请求校验阶段返回 422，不得等到 Runtime 恢复后才发现。`AgentRunManager.decide()` 只将 `approve` 和 `authorization_completed` 映射为现有 approved 布尔兼容字段；`mark_completed` / `confirm_retry` 必须按原始 decision 传入 Runtime，不能折叠成 approve。
- 更新 Agent API 文档、OpenAPI 描述、decision 请求示例、错误码说明，以及 `AgentRuntime.handle_decision()`、HTTP route 和 AgentRunManager 的单元/集成测试。测试必须覆盖每个 decision 在正确 pending kind 下可用、错误 pending kind 被拒绝、未知 decision 在 HTTP 层被拒绝、重复提交幂等、重启 rehydrate 后决策仍有效。
**状态与决策定义**

- `mcp_auth_required`：仅表示缺少有效身份凭证；`authorization_completed` 只能完成认证，不得设置业务操作已批准，不得直接调用写工具。
- `operation_approval`：独立的业务写操作审批 pending，必须生成新的 `pending_id`，并保留原始工具调用和 operation。只有针对这个 pending 的 `approve` 才能产生一次性、绑定本次调用的审批凭证。该凭证是 Runtime 内部上下文中的审批记录，不接受客户端通过 `data` 自行声明；至少绑定 `run_id`、`session_id`、`pending_id`、注册工具名、规范化 arguments fingerprint 和过期时间。
- `tool_approval`：保留给非 OAuth 场景下原有的工具权限审批；不得与 OAuth 授权完成混用。
- `write_outcome_confirmation`：非幂等写请求结果不确定时的独立 pending；它不是普通重试，也不等同于 operation approval。该 pending 的决策为 `mark_completed` 或 `confirm_retry`，不得使用普通 `approve` 表达重试确认。
- `reject` / `cancel` 只终止当前 pending，不得执行原工具。

状态转换必须按以下规则实现：

1. **认证完成且原调用是读操作**：读写类别必须来自注册工具元数据中的 `effect`（`read`、`idempotent_write`、`non_idempotent_write`），不得根据 HTTP method、自然语言描述或模型推测临时判断。验证 provider 已 connected，消费原 auth pending，恢复原 tool/arguments/operation；通过普通工具执行入口重新解析注册项并执行。不得调用绕过权限检查的快捷路径。
2. **认证完成且原调用是写操作**：注册工具元数据 `effect` 为 `idempotent_write` 或 `non_idempotent_write` 即视为写操作；缺少 `effect` 或值未知时 fail closed，不得按读操作执行。验证 provider 已 connected，但不执行原 callable；创建新的 `operation_approval` pending，状态保持 `WAITING_HUMAN`，返回原操作摘要、目标资源和风险信息，等待用户独立批准。
3. **用户批准 operation**：校验新的 pending id、原 tool 仍注册、arguments 与 operation 指纹一致、审批凭证绑定当前 run/tool/arguments 且未使用；随后仍进入统一权限 gate。审批记录存放在 Runtime context 的内部映射（例如 `operation_approvals[pending_id]`），字段包含 `run_id`、`session_id`、`pending_id`、`tool`、`arguments_fingerprint`、`issued_at`、`expires_at`、`consumed_at`。它只能由匹配当前 pending 的 `approve` decision 创建，不能由请求 `data` 注入或覆盖。权限策略拒绝时必须拒绝；审批凭证只用于满足该操作的 HITL 要求，不得绕过策略检查。执行前原子标记为 consumed；无论 callable 成功、失败或执行结果不确定，都不得复用，重试必须重新审批。
4. **授权完成后发现 token 仍未连接、工具已注销、参数/operation 不一致或审批凭证过期**：保留可恢复错误或终止当前 pending，不得退化为直接执行。
5. **同一 pending 的重复 decision**：保持幂等；不同 pending id、不同 arguments 或不同 operation 的 decision 不得复用旧审批。

**统一工具执行边界**

- 从 `MCPTaskAgent` 抽取可复用的 callable 工具注册与执行机制，至少包含 tool name、callable、permission name、safety level、transport/kind、读写类别和 operation builder。MCPTaskAgent 继续负责 MCP 特有的 auth-required 错误归一化、provider 上下文和 MCP 审计；Figma REST adapter 负责 REST 请求和 Figma 错误归一化。
- Figma 工具通过共享注册表注册 callable，但标记为 `transport=rest` / `provider=figma`；不得添加 `mcp:` skill 标记、触发 `MCPAuthRequiredError` 或写入 `mcp_tool_approved` 审计事件。分别使用通用 tool execution / operation approval 审计事件及 Figma provider 字段。
- 所有 callable，包括 MCP 与 REST，都必须经过同一个权限 gate。禁止任何 replay handler 直接调用 callable 或 `_invoke_tool()`。若保留 replay API，它只能重新进入普通执行入口，并携带经过校验的一次性审批凭证。
- PermissionManager 的检查结果必须区分 policy denied、approval required、approved-for-this-operation。没有 PermissionManager 时，写操作默认拒绝；不能把“缺少权限管理器”解释为允许执行。

**Pending 数据结构**

继续使用现有 `WAITING_HUMAN + pending_human_tool` 外层结构，不另建一套 Runtime 状态；为恢复和校验明确以下字段：

- 顶层：`pending_id`、`kind`、`action`、`agent`、`tool`、`task`、完整 `arguments`、`original_query`、`provider`、`scope`、`created_at`、`expires_at`。OAuth status 和 pending 的授权 scope 统一使用 `scope` 字段，不同时暴露 `scope` / `scopes` 两种别名。
- `operation` 子对象：`method`、稳定的 `endpoint_id`、固定的 `path_template`、`query`、`body`、`resource_id`、`effect`（read/idempotent_write/non_idempotent_write）、`arguments_fingerprint`。`effect` 必须来自注册工具元数据，是 Runtime 判断认证恢复后走读操作恢复还是写操作审批的唯一分类依据；缺失或未知值一律拒绝恢复。不得存储任意 host/base URL，也不得把 LLM 提供的 URL、method 或 path 当作可信数据。
- `arguments_fingerprint` 使用 UTF-8 编码的 canonical JSON 计算 SHA-256：对象键按 Unicode code point 升序递归排序；数组保持原顺序；字符串保留原 Unicode 字符并按 JSON 规则转义；数字拒绝 NaN/Infinity，整数与浮点按 JSON 数值语义规范化；仅允许 JSON 原生类型（null、boolean、number、string、array、object），不支持的类型必须在创建 pending 前拒绝，不得使用 `default=str` 或 `repr()` 作为 fallback。工具定义版本或 schema 发生变化时也必须纳入 operation 一致性校验。
- `operation` 是注册工具定义生成的快照，只用于审计和一致性校验，不是 HTTP 执行指令。恢复时必须重新查注册表，由注册 callable 根据原始 arguments 重建请求；将新生成的 operation 与 pending 快照逐项比较，不一致则拒绝。
- MCP 既有 pending 可以没有 `operation`；Figma REST pending 必须有完整 operation。序列化、持久化、Runtime rehydrate 和 decision replay 均不得丢失这些字段。
- Token、client secret、Authorization header、PKCE verifier 不得进入 pending、arguments、operation 或审计事件。

**非幂等写请求结果不确定**

- 将写请求结果分成 `confirmed_success`、`confirmed_rejected`、`not_sent`、`unknown`。只有拿到明确成功响应才能认定成功；只有能证明请求未被服务端接收或服务端明确拒绝时才可认定未执行。请求已发送后发生 timeout、连接重置，或无法证明未产生副作用的 5xx，均按 `unknown` 处理。
- `unknown` 不得自动重试、自动 replay 或自动转成普通授权 pending。Runtime 创建 `write_outcome_confirmation` pending，保存 operation 和 request correlation id，并向用户说明结果无法确认。
- 该 pending 提供两个明确决策：`mark_completed`（用户已在 Figma 确认操作完成，Runtime 记录结果并继续，不再调用 API）和 `confirm_retry`（用户确认目标操作不存在并明确要求再次提交，才重新进入权限 gate 并执行一次）。用户拒绝重试则终止该操作。
- 若 API 后续提供可验证的幂等键或可查询的唯一操作标识，才可在实现并测试去重机制后替代人工确认；不得假设 Figma 评论 POST 支持幂等键。

#### Figma API 错误处理

- [x] 401：先尝试 refresh；refresh 失败才进入 auth-required。不要把普通 403 当成 Token 失效。
- [x] 403：依据 Figma 错误响应类型/message、scope 和可用的套餐响应头分类。只有有证据时才标记为套餐限制；无法确定时返回通用 Forbidden。不得自动重新授权。
- [x] 429：解析 `Retry-After`，并将 `X-Figma-Upgrade-Link`、`X-Figma-Plan-Tier`、`X-Figma-Rate-Limit-Type` 作为诊断信息。
- [x] GET 可按 Retry-After 进行有限次数退避；POST / PUT / PATCH / DELETE 默认不自动重试。非幂等写请求结果不确定时不得盲目重放。
- [x] 5xx 只允许对明确幂等的读取请求进行有限重试；写请求不得因通用重试策略重复执行。

#### 测试、CI 与文档

- [x] 新增 Provider 测试：PKCE authorize URL、Basic token exchange、独立 refresh endpoint、Token 字段解析、refresh 缺失字段合并、metadata 保留子类、无远端 revoke。
- [x] 新增路由测试：redirect_uri 默认值和白名单校验、callback code 过期、state 错误、status 字段白名单、device/installation 稳定 400、revoke 本地删除。
- [x] 新增 REST 测试：Bearer 请求、401 refresh、403 分类、429 Retry-After、GET 退避、写请求不自动重试、敏感信息不进入日志。
- [x] 新增 Agent 集成测试：共享工具注册与 MCP/Figma 语义隔离、基于注册元数据 effect 的读写分流、缺失/未知 effect fail closed、pending operation 保存与恢复、授权后读操作恢复、授权后写操作转为独立审批、审批记录绑定 run/session/pending/tool/arguments fingerprint、审批记录一次性消费/过期/重启恢复、审批后重新经过权限 gate、operation 一致性校验、无 PermissionManager 时写操作 fail closed、评论未批准不执行、结果不确定时不重复 POST。
- [x] 新增测试文件后，同时登记到 `scripts/todo_test_map.json` 和 `.github/workflows/ci.yml` 的 targeted-tests pytest 文件列表。CI 已实际收集并执行这些测试；todo map 登记不能替代 CI pytest 列表。
- [x] 更新 `README.md`、`EXTERNAL_AUTH.md`、`.env.example`：private app 注册、callback 配置、默认 scope、凭证变量、免费额度、套餐门槛 scope、官方 MCP 不在本轮。

### 推荐落地顺序

1. **先修复通用 OAuth 抽象并打通 Provider。** 扩展 Token、refresh 合并、Provider 子类实例化和能力声明，再实现 FigmaProvider 与 authorize/callback/refresh/status/revoke。
2. **再实现 Figma REST Tool Adapter。** 固定工具 schema 和 endpoint，使用已保存的用户 Bearer Token 调用默认 scope 对应的 API，处理 401、403、429。
3. **最后接入 Agent/HITL。** 明确 pending operation、恢复校验、授权与业务写审批分离、非幂等写操作防重复，再补审计、测试、文档和 CI 登记。

### 验收标准

- 免费 Starter 账号可以完成浏览器 OAuth，`/auth/figma/status` 变为 `connected`，响应仅含白名单字段，不含 access token、refresh token 或 client secret。
- Token Exchange 使用 Basic Auth；Refresh 使用独立 endpoint。Refresh 响应缺少 refresh_token 或 user_id_string 时，原值仍被保留。
- 授权后可以用该用户身份读取当前用户、可读文件的元数据、评论、版本、文件夹和已发布库内容。
- Figma REST 操作通过共享 callable 工具注册表执行；MCP 与 REST 使用各自的 transport/auth 错误处理和审计语义，不创建 Figma MCP server 或独立 Agent Runtime。
- 未授权时任务进入等待人类状态，并返回可打开的 `authorize_url`。授权完成后不需要重新描述任务：读操作经普通执行入口恢复；写操作转为新的 `operation_approval` pending，只有用户独立批准并通过权限 gate 后才执行。
- pending 保存的 operation 与注册工具定义一致；恢复时不允许执行任意 URL 或绕过原工具 callable。
- 授权完成不等于业务写操作获批。评论写入必须生成独立审批 pending；批准后仍需通过统一权限 gate；缺少 PermissionManager 时写操作 fail closed；未批准时不发出写请求。
- 结果不确定的非幂等写请求不会被自动重试或重复提交。
- 403 不触发重新授权；套餐限制只有在响应证据充分时才被分类。GET 429 可以按 Retry-After 有限退避，写请求默认不自动重试。
- Figma authorization code 在 callback 同步流程中立即交换；不排队、不延迟。code 过期返回稳定错误，不保存凭证。
- 不使用 PAT、plan access token、device flow，也不依赖 `https://mcp.figma.com/mcp`。
- 变量、组织日志、团队管理等付费端点不在默认授权里；若被显式请求，返回明确的权限或套餐限制，而不是再次拉起 OAuth。
- 认证、失败、恢复、写操作审批、重放都有审计记录，且不记录 Token 或 client secret。
- 新增测试同时进入 `scripts/todo_test_map.json` 与 CI targeted-tests pytest 列表，并由 CI 实际执行。
- 不引入多用户数据模型。
