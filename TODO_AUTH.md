# TODO — GitHub MCP 授权与按需认证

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

- 无。后续如需支持更多 MCP provider 的 OAuth 发现差异、自动 resume（callback 后自动重放，无需手动 decision）或更细粒度 scope 协商，可另开 TODO。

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
