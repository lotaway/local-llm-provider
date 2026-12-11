# TODO — 外部平台授权与按需认证

GitHub 授权闭环已完成，见下文前半部分。Figma 用户账号 OAuth 与 REST API 调用尚未开始，见文末「Figma 授权与用户账号 API」。

## 目标

让用户可以在使用 GitHub MCP 前主动授予权限，并支持任务执行过程中遇到未授权时暂停任务、要求用户完成授权、然后自动恢复原工具调用。

约束：

- 本项目保持单用户客户端模型，不引入多用户身份体系。
- MCP server 是外部独立组件；本项目只作为 client 通过 stdio、HTTP、SSE 连接。
- 优先支持 `github/github-mcp-server`，其他平台的授权 provider 沿用相同模式。
- GitHub 授权使用标准 OAuth，不使用 PAT 作为目标方案。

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

### 与 GitHub provider 的差异

现有 `AuthProvider` 把 `client_secret` 放在 token 请求体里，refresh 和 token 共用一个 URL，并支持 device flow。Figma 不能直接套这个基类，需要 `FigmaProvider` 覆盖交换和刷新：

- 授权 URL：`GET https://www.figma.com/oauth?client_id&redirect_uri&scope&state&response_type=code&code_challenge&code_challenge_method=S256`。`scope` 用逗号或空格分隔，且必须是 app 配置 scope 的子集。
- 授权码 **30 秒**内失效。callback 必须立刻向 `POST https://api.figma.com/v1/oauth/token` 换 token。
- token 与 refresh 都使用 `Authorization: Basic base64(client_id:client_secret)`，`Content-Type: application/x-www-form-urlencoded`。secret 不放进 body。
- refresh 是另一个端点：`POST https://api.figma.com/v1/oauth/refresh`，body 只有 `refresh_token`。响应通常只返回新的 `access_token` 和 `expires_in`，必须保留原来的 refresh token。
- access token 默认约 90 天过期。同一 app、同一用户只保留一个 access token，刷新后旧 token 立即失效。
- 保存 `user_id_string`。不要使用响应里已废弃的数字 `user_id`。
- 官方文档没有 token revoke 端点。`/auth/figma/revoke` 删除本地凭证，并说明用户还要在 Figma 的已授权应用里断开。
- `/auth/figma/device` 与 `/auth/figma/installation` 返回明确的 400，不假装支持。

### 标准授权与调用流程

1. **注册 private OAuth app**
   - 在 <https://www.figma.com/developers/apps> 创建 app，关联用户自己的免费团队。
   - 重定向 URL 配置为 `http://localhost:8434/auth/figma/callback`。
   - 勾选上一节的默认 scope，发布为 private。
   - `FIGMA_CLIENT_ID` / `FIGMA_CLIENT_SECRET` 写入环境变量。secret 只在创建时显示一次。

2. **发起授权**
   - `GET /auth/figma/authorize` 生成 `state`、`code_verifier`、S256 `code_challenge` 和 `authorize_url`。
   - 沿用现有策略：默认不自动打开浏览器；`LLP_AUTH_OPEN_BROWSER=true` 时才在本机打开。远程部署把 URL 交给调用方。

3. **回调换 token**
   - Figma 回调 `code` 与 `state`。校验 state 后立即换 token。
   - 保存 access token、refresh token、`expires_at`、实际 scope、`user_id_string`。响应不回传 secret。

4. **代表用户调用 API**
   - 请求 `https://api.figma.com` 时加 `Authorization: Bearer <token>`。
   - 调用前若 token 过期，先 refresh 再发请求。
   - 401 且 refresh 失败：归一化为 auth-required，进入 `NEEDS_HUMAN`，带上 provider=`figma`、scopes、`authorize_url`。
   - 用户批准并完成授权后，重放原来的 API 调用。
   - 403：区分权限不足和套餐限制，不把它当成未授权去重新 OAuth。
   - 429：读取 `Retry-After` 做有限次退避；把 `X-Figma-Upgrade-Link` 放进错误信息。不把升级付费计划写成自动动作。

5. **状态、刷新、撤销**
   - `/auth/figma/status` 继续返回 `connected`、`expired`、`missing`，并带上非敏感的 `user_id_string` 与 scope。
   - `/auth/figma/refresh` 走 Figma 的 refresh 端点。
   - 审计继续覆盖 auth required、authorization started、authorization completed、replay succeeded、replay failed。

### 任务

- [ ] 新增 `infrastructure/external_auth/providers/figma.py` 的 `FigmaProvider`：授权 URL、Basic 换 token、独立 refresh、保留旧 refresh token、解析 `user_id_string`。不实现 device flow 和 installation token。
- [ ] 在 `infrastructure/external_auth/providers/__init__.py` 注册 `figma`。缺 client id/secret 时给出和 GitHub 同级的明确错误。
- [ ] 在 `infrastructure/external_auth/credentials.py` 增加 Figma 的环境变量 fallback。只接受 OAuth 得到的 token，不把 PAT 当作目标凭据。
- [ ] `/auth/figma/device` 与 `/auth/figma/installation` 返回 400 和稳定错误码。authorize、callback、refresh、revoke、status 走现有路由。
- [ ] callback 在授权码 30 秒窗口内完成换 token；过期、state 不匹配、scope 超出 app 配置时返回 400，不写入半份凭证。
- [ ] refresh 成功后只替换 access token 和 `expires_at`，保留原 refresh token 与 `user_id_string`。
- [ ] 增加 Figma REST 调用层：用已保存的用户 token 调用默认 scope 对应的端点，至少覆盖当前用户、文件元数据、文件内容、评论读写、版本、文件夹、已发布组件/样式、最近选区。
- [ ] 401 / refresh 失败走现有 auth-required → `NEEDS_HUMAN` → 授权完成 → 重放原调用。403 与 429 不进入授权重放。
- [ ] 写操作继续走现有人类批准。评论写入在批准后重放，不在未批准时直接 POST。
- [ ] 补测试并登记到 `scripts/todo_test_map.json` 与 CI：授权 URL 含 PKCE、Basic 换 token、30 秒过期、refresh 不丢 refresh token、status 三类、device/installation 400、401 重放、403 不重授权、429 读取 `Retry-After`。
- [ ] 更新 `README.md`、`EXTERNAL_AUTH.md`、`.env.example`：private app 注册、callback、默认 scope、免费额度、套餐门槛 scope、官方 MCP 不在本轮。

### 推荐落地顺序

1. **先打通 provider 和回调。** `FigmaProvider`、注册、环境变量、authorize/callback/refresh/status/revoke，用假 HTTP 测完 token 生命周期。
2. **再打通代表用户的 REST 调用。** 用保存的 Bearer 覆盖默认 scope 的端点，处理 401、403、429。
3. **最后接上现有 HITL 闭环。** 未授权暂停、浏览器授权、完成后重放原调用，并补审计、文档和 CI 登记。

### 验收标准

- 免费 Starter 账号可以完成浏览器 OAuth，`/auth/figma/status` 变为 `connected`，响应不含 token 或 client secret。
- 授权后可以用该用户身份读取当前用户、可读文件的元数据、评论、版本、文件夹和已发布库内容；可以在人类批准后写入评论。
- 未授权时任务进入等待人类状态，并返回可打开的 `authorize_url`。授权完成后不需要重新描述任务，原调用被重放。
- 不使用 PAT、plan access token、device flow，也不依赖 `https://mcp.figma.com/mcp`。
- 变量、组织日志、团队管理等付费端点不在默认授权里；若被显式请求，返回套餐限制而不是再次拉起 OAuth。
- 认证、失败、恢复、重放都有审计记录。
- 不引入多用户数据模型。
