# TODO — 外部平台授权与按需认证

GitHub 授权闭环已完成，见下文前半部分。Figma 用户账号 OAuth 与 REST API 调用尚未开始，见文末「Figma 授权与用户账号 API」。

## 通用目标与约束

让用户能够主动授予外部平台账号权限，并支持任务执行过程中遇到未授权时暂停任务、要求用户完成授权，然后恢复原来的工具调用。GitHub MCP 授权闭环已完成；Figma OAuth 与 REST API 接入尚未开始。

通用约束：

- 本项目保持单用户客户端模型，不引入多用户身份体系。
- 外部 MCP server 是独立组件；本项目只作为 MCP client 通过 stdio、HTTP、SSE 连接。
- MCP 工具和非 MCP 原生工具可以共用 Agent 工具注册、权限检查及 HITL 生命周期，但不得把普通 REST API 伪装成 MCP server。
- OAuth provider 负责平台协议差异；OAuthFlows 负责通用授权生命周期、凭证保存、状态和审计。
- 凭证按 provider 保存在现有 credential store；环境变量 fallback 必须明确区分 OAuth client 配置与用户访问凭证。
- 授权动作与业务写操作审批是两个独立的安全决策。完成 OAuth 授权不等于批准评论、删除等业务写操作。
- GitHub 授权使用标准 OAuth，不把 PAT 作为目标方案；Figma 同样以用户 OAuth 为目标方案。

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
- 写工具走 `NEEDS_HUMAN`，批准后重放原 MCP 工具调用
- HTTP MCP 401 归一化为 `MCPAuthRequiredError`，agent 生成 authorize URL 并触发浏览器跳转
- auth-required 返回 `NEEDS_HUMAN`，`handle_decision(approved=True)` 可重放原 MCP 工具调用
- `.env.example` / `README.md` / `EXTERNAL_AUTH.md` 已说明标准 OAuth 配置与注册方式
- 相关测试已加入 CI 和 TODO test map
- `/auth/{provider}/status` 返回 `connected`、`expired`、`missing` 三类状态
- 统一人类介入 pending payload：`WAITING_HUMAN` + `pending_human_tool`，通过 `kind/action` 细分审批与授权
- 审计事件覆盖 auth required、authorization started/completed、replay succeeded/failed
- Remote MCP OAuth 发现：401 `WWW-Authenticate` resource_metadata -> protected resource metadata -> authorization server metadata -> PKCE web flow，带 discovered endpoints 的 token 交换/refresh

当前缺口：

- GitHub 授权闭环无缺口。后续如需支持更多 MCP provider 的 OAuth 发现差异、自动 resume（callback 后自动重放，无需手动 decision）或更细粒度 scope 协商，可另开 TODO。
- Figma 尚未实现。免费档可以授权并代表用户调用核心 REST API，任务见文末。

## 已完成任务

- [x] 确认支持的接入矩阵：官方 local stdio + OAuth、官方 remote HTTP + 标准 MCP OAuth、第三方支持标准 OAuth 的 MCP。
- [x] Agent 层主动授权：在需要授权时生成 authorize URL，直接触发系统浏览器跳转；同时返回授权状态/链接给调用方。
- [x] 在 MCP transport 层把 401、`WWW-Authenticate`、`unauthorized`、`no refresh token` 归一化为 auth-required 错误。
- [x] 在 MCP agent 层将 auth-required 错误转换成 `NEEDS_HUMAN`，并携带 provider、scopes、授权 URL 或 device code。
- [x] 扩展 `handle_decision()`：支持“完成授权后恢复”，授权成功后重放原 MCP 工具调用。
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
- <https://developers.figma.com/docs/figma-mcp-server/>
- <https://developers.figma.com/docs/figma-mcp-server/rate-limits-access/>
- <https://www.figma.com/pricing/>

### 目标

沿用已完成的 GitHub 授权模型：用户主动授予自己的 Figma 账号权限；任务执行中发现未授权时暂停，要求用户完成浏览器授权，授权成功后重放原来的调用。授权完成后，可以用该用户的 token 调用其账号有权访问的 Figma REST API。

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

### 与现有 OAuth Provider 抽象的差异及改造要求

现有 `AuthProvider` 的通用实现不能直接满足 Figma 协议。实现 Figma 前需要先补齐 Provider 与 Token 的通用扩展点，不能只在 `FigmaProvider` 内部做临时兼容。

- `infrastructure/external_auth/providers/base.py`：将 token exchange 与 refresh 的认证方式、endpoint、请求参数作为可覆盖能力。Figma 的 token 和 refresh 请求均使用 `Authorization: Basic base64(client_id:client_secret)`，`Content-Type: application/x-www-form-urlencoded`，不得把 client secret 放入 body。
- Figma token endpoint：`POST https://api.figma.com/v1/oauth/token`。
- Figma refresh endpoint：`POST https://api.figma.com/v1/oauth/refresh`，body 使用 `refresh_token`，不得复用 token endpoint。
- 授权 URL：`https://www.figma.com/oauth`，使用 authorization code + PKCE S256。scope 必须是 OAuth app 已配置 scope 的子集。
- 扩展通用 `Token` 数据结构，增加可选的 `user_id_string`，并确保 `from_dict()`、`as_dict()`、credential store、status 响应和 refresh 流程完整保留该字段。
- 修复 `OAuthFlows.refresh()` 的 Token 覆盖策略：将 refresh 响应与原 Token 合并。响应缺少 `refresh_token`、`user_id_string` 或 scope 时保留原值；响应明确返回新值时才替换。不得因 Figma refresh 响应未返回 refresh token 而清空已保存凭证。
- 修复 `OAuthFlows._provider()` 的实例化逻辑：存在 metadata 时也必须保留已注册 Provider 子类的行为，不能退化成通用 `AuthProvider` 并绕过子类覆盖。
- Provider 声明自身支持的能力，例如 device flow、installation、remote revoke。路由根据 Provider 能力返回稳定错误，不通过捕获 `AttributeError` 或 `KeyError` 判断是否支持。
- Figma access token 默认约 90 天过期；同一 app、同一用户刷新后旧 access token 可能立即失效，客户端应使用刷新后的 Token。
- 保存 `user_id_string`，不使用响应里已废弃的数字 `user_id`。
- Figma 没有远端 token revoke endpoint。`/auth/figma/revoke` 只删除本地凭证并写审计事件，同时提示用户如需撤销授权，应在 Figma 的已授权应用设置中断开。
- Figma 不支持 device flow 和 installation token；对应路由返回稳定的 400 错误，不尝试调用不存在的 endpoint。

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
   - 实现独立 `FigmaRestClient` 负责 HTTP、Bearer Token、refresh 和 Figma 错误归一化；实现 `FigmaToolAdapter` 将受支持的 Figma REST 操作注册为现有 `MCPTaskAgent` 工具注册表中的普通 callable。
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
   - `/auth/figma/status` 继续返回 `connected`、`expired`、`missing`。只允许返回 provider、status、token_type、scope/scopes、expires_at、`user_id_string` 等明确列入白名单的非敏感字段；禁止原样返回 credential record。
   - `/auth/figma/refresh` 走 Figma 独立 refresh endpoint，并按新旧 Token 合并规则保存。
   - `/auth/figma/revoke` 只删除本地凭证，不请求远端 revoke endpoint。
   - 审计继续覆盖 auth required、authorization started、authorization completed、operation approval required/decided、replay succeeded、replay failed；不得记录 token、secret 或完整敏感请求体。

### 任务

#### OAuth Provider 与凭证模型

- [ ] 扩展 `infrastructure/external_auth/providers/base.py` 的 Provider 能力契约，明确 device flow、installation、remote revoke 等能力；不支持的能力由路由稳定处理。
- [ ] 扩展通用 `Token`：增加可选 `user_id_string`，更新序列化、反序列化和 credential store。
- [ ] 新增 `infrastructure/external_auth/providers/figma.py` 的 `FigmaProvider`：授权 URL、PKCE、Basic token exchange、独立 refresh endpoint、响应解析。不实现 device flow 和 installation token。
- [ ] 修复 `OAuthFlows.refresh()`：合并新旧 Token，缺失字段保留旧值，避免 refresh token、user_id_string、scope 被清空。
- [ ] 修复 `OAuthFlows._provider()`：metadata 不能使已注册 Provider 子类退化成通用 `AuthProvider`。
- [ ] 在 `infrastructure/external_auth/providers/__init__.py` 注册 `figma`。缺少 client id/secret 时返回明确配置错误。
- [ ] 明确 `FIGMA_CLIENT_ID`、`FIGMA_CLIENT_SECRET`、`FIGMA_REDIRECT_URI` 是 OAuth app 配置，不是用户访问 Token。
- [ ] 不将 `FIGMA_TOKEN` 或 PAT 作为 fallback。若未来增加仅用于本地调试的 PAT 模式，必须独立命名、显式开启，并且不得与 OAuth connected 状态混淆。
- [ ] Figma revoke 只删除本地凭证并记录审计，不调用远端 revoke endpoint。

#### 授权路由契约

- [ ] `/auth/figma/device` 与 `/auth/figma/installation` 返回 HTTP 400，错误体固定为 `{"error":{"code":"unsupported_auth_flow","provider":"figma","flow":"device|installation"}}`。
- [ ] authorize 的 redirect_uri 使用 `FIGMA_REDIRECT_URI` 配置默认值；允许调用方显式传入，但必须与 OAuth app 已登记 URI 完全匹配。
- [ ] callback 在同步请求中校验 state 后立即 exchange code；不排队、不延迟、不二次跳转后换码。Token Endpoint 返回 code expired / invalid grant 时映射为稳定错误码，不保存凭证。
- [ ] status 使用字段白名单，只返回 provider、status、token_type、scope/scopes、expires_at、user_id_string 等非敏感字段；禁止返回 access_token、refresh_token、client_secret 和原始 credential record。
- [ ] 将 Token Endpoint / Refresh Endpoint 的 HTTP 错误归一化为稳定的 OAuth 错误，避免未捕获的 HTTPStatusError 变成 500。

#### Figma REST Tool Adapter 与 Agent/HITL

- [ ] 新增独立 `FigmaRestClient`，负责固定 API host、Bearer Token、refresh、HTTP 错误分类和有限重试。
- [ ] 新增 `FigmaToolAdapter`，将 Figma REST 操作注册为现有 `MCPTaskAgent` 工具注册表中的 callable；不创建 Figma MCP server，不创建第二套 Agent Runtime。
- [ ] 每个 Figma 工具固定声明 HTTP method 和 endpoint/path。LLM 只能提供 schema 定义的参数，不能提供任意 URL、host、method 或 path。
- [ ] 为可重放操作定义结构化 operation：method、固定 endpoint/path、query、body、resource_id。pending 同时保存原始 tool name 与完整 arguments；operation 只用于审计和一致性校验，不作为任意 HTTP 请求执行入口。
- [ ] 修改 pending payload 序列化和恢复逻辑，确保 operation 不丢失；恢复时验证工具仍已注册且 operation 与工具定义一致，再调用原 callable 重建请求。
- [ ] 401 且 refresh 失败时进入 auth-required → `NEEDS_HUMAN`。授权完成后恢复原工具调用，不要求用户重新描述任务。
- [ ] 将 OAuth 授权与业务写操作审批分开处理。授权恢复后，写操作必须重新经过权限检查；未批准不得执行 POST / PUT / PATCH / DELETE。
- [ ] 修复或扩展现有权限执行路径，确保缺少 PermissionManager 时写操作 fail closed；approved replay 不得绕过独立的业务写操作审批。
- [ ] 评论 POST 等非幂等操作在请求结果不确定时不得自动重放，避免重复创建评论；需要明确的重复提交确认或可靠的幂等保障。
- [ ] Figma REST 至少覆盖当前用户、文件元数据、文件内容、评论读写、版本、文件夹、已发布组件/样式、最近选区。

#### Figma API 错误处理

- [ ] 401：先尝试 refresh；refresh 失败才进入 auth-required。不要把普通 403 当成 Token 失效。
- [ ] 403：依据 Figma 错误响应类型/message、scope 和可用的套餐响应头分类。只有有证据时才标记为套餐限制；无法确定时返回通用 Forbidden。不得自动重新授权。
- [ ] 429：解析 `Retry-After`，并将 `X-Figma-Upgrade-Link`、`X-Figma-Plan-Tier`、`X-Figma-Rate-Limit-Type` 作为诊断信息。
- [ ] GET 可按 Retry-After 进行有限次数退避；POST / PUT / PATCH / DELETE 默认不自动重试。非幂等写请求结果不确定时不得盲目重放。
- [ ] 5xx 只允许对明确幂等的读取请求进行有限重试；写请求不得因通用重试策略重复执行。

#### 测试、CI 与文档

- [ ] 新增 Provider 测试：PKCE authorize URL、Basic token exchange、独立 refresh endpoint、Token 字段解析、refresh 缺失字段合并、metadata 保留子类、无远端 revoke。
- [ ] 新增路由测试：redirect_uri 默认值和白名单校验、callback code 过期、state 错误、status 字段白名单、device/installation 稳定 400、revoke 本地删除。
- [ ] 新增 REST 测试：Bearer 请求、401 refresh、403 分类、429 Retry-After、GET 退避、写请求不自动重试、敏感信息不进入日志。
- [ ] 新增 Agent 集成测试：Figma Tool 注册、pending operation 保存与恢复、授权后原工具重放、operation 一致性校验、授权和写操作审批分离、无 PermissionManager 时写操作 fail closed、评论未批准不执行、结果不确定时不重复 POST。
- [ ] 新增测试文件后，同时登记到 `scripts/todo_test_map.json` 和 `.github/workflows/ci.yml` 的 targeted-tests pytest 文件列表。CI 必须实际收集并执行这些测试；todo map 登记不能替代 CI pytest 列表。
- [ ] 更新 `README.md`、`EXTERNAL_AUTH.md`、`.env.example`：private app 注册、callback 配置、默认 scope、凭证变量、免费额度、套餐门槛 scope、官方 MCP 不在本轮。

### 推荐落地顺序

1. **先修复通用 OAuth 抽象并打通 Provider。** 扩展 Token、refresh 合并、Provider 子类实例化和能力声明，再实现 FigmaProvider 与 authorize/callback/refresh/status/revoke。
2. **再实现 Figma REST Tool Adapter。** 固定工具 schema 和 endpoint，使用已保存的用户 Bearer Token 调用默认 scope 对应的 API，处理 401、403、429。
3. **最后接入 Agent/HITL。** 明确 pending operation、恢复校验、授权与业务写审批分离、非幂等写操作防重复，再补审计、测试、文档和 CI 登记。

### 验收标准

- 免费 Starter 账号可以完成浏览器 OAuth，`/auth/figma/status` 变为 `connected`，响应仅含白名单字段，不含 access token、refresh token 或 client secret。
- Token Exchange 使用 Basic Auth；Refresh 使用独立 endpoint。Refresh 响应缺少 refresh_token 或 user_id_string 时，原值仍被保留。
- 授权后可以用该用户身份读取当前用户、可读文件的元数据、评论、版本、文件夹和已发布库内容。
- Figma REST 操作通过注册在现有 `MCPTaskAgent` 工具注册表中的 callable 执行，不创建独立 MCP server 或 Agent Runtime。
- 未授权时任务进入等待人类状态，并返回可打开的 `authorize_url`。授权完成后不需要重新描述任务，原工具调用及 arguments 被恢复并重放。
- pending 保存的 operation 与注册工具定义一致；恢复时不允许执行任意 URL 或绕过原工具 callable。
- 授权完成不等于业务写操作获批。评论写入必须经过独立审批；缺少 PermissionManager 时写操作 fail closed；未批准时不发出写请求。
- 结果不确定的非幂等写请求不会被自动重试或重复提交。
- 403 不触发重新授权；套餐限制只有在响应证据充分时才被分类。GET 429 可以按 Retry-After 有限退避，写请求默认不自动重试。
- Figma authorization code 在 callback 同步流程中立即交换；不排队、不延迟。code 过期返回稳定错误，不保存凭证。
- 不使用 PAT、plan access token、device flow，也不依赖 `https://mcp.figma.com/mcp`。
- 变量、组织日志、团队管理等付费端点不在默认授权里；若被显式请求，返回明确的权限或套餐限制，而不是再次拉起 OAuth。
- 认证、失败、恢复、写操作审批、重放都有审计记录，且不记录 Token 或 client secret。
- 新增测试同时进入 `scripts/todo_test_map.json` 与 CI targeted-tests pytest 列表，并由 CI 实际执行。
- 不引入多用户数据模型。
