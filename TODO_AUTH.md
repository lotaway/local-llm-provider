# TODO — GitHub MCP 授权与按需认证

## 目标

让用户可以在使用 GitHub MCP 前主动授予权限，并支持任务执行过程中遇到未授权时暂停任务、要求用户完成授权、然后自动恢复原工具调用。

约束：

- 本项目保持单用户客户端模型，不引入多用户身份体系。
- MCP server 是外部独立组件；本项目只作为 client 通过 stdio、HTTP、SSE 连接。
- 优先支持 `github/github-mcp-server`，其他平台的授权 provider 沿用相同模式。

## 调研结论

| 方案 | 形态 | 认证能力 | 结论 |
| --- | --- | --- | --- |
| `github/github-mcp-server` Remote | GitHub 托管 HTTP，URL 为 `https://api.githubcopilot.com/mcp/` | OAuth 2.1 + PKCE 或 PAT；OAuth 由 MCP host/client 完成；不支持 Dynamic Client Registration | 首选托管方案，但需要补齐 host 侧 OAuth 流程；PAT 可先落地 |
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

缺口：

- 没有前端“连接 GitHub”按钮或等价授权入口。
- 401 / unauthorized / no refresh token 当前被普通工具失败吞掉，没有转成可执行的授权动作。
- `handle_decision()` 只能重放待批准的写工具，不能等待 OAuth 完成后恢复认证失败的工具调用。
- 对官方 Remote GitHub MCP 的标准 MCP OAuth 发现流程支持不完整；现在更接近“本项目拿 GitHub token 再注入 MCP server”。

## 待办任务

- [ ] 确认支持的接入矩阵：官方 local stdio + OAuth/PAT、官方 remote HTTP + PAT/OAuth、第三方 PAT MCP。
- [ ] 为主动授权提供 UI/API 契约：连接按钮、授权状态、scope 展示、断开/撤销。
- [ ] 规范授权状态查询响应，前端可显示 `connected`、`expired`、`missing` 三类状态。
- [ ] 在 MCP transport 层把 401、`WWW-Authenticate`、`unauthorized`、`no refresh token` 归一化为 auth-required 错误。
- [ ] 在 MCP agent 层将 auth-required 错误转换成 `NEEDS_HUMAN`，并携带 provider、scopes、授权 URL 或 device code。
- [ ] 在 runtime 增加 `pending_auth` 状态，记录失败的工具名、原始参数、会话上下文与 provider。
- [ ] 扩展 `handle_decision()`：支持“完成授权后恢复”，授权成功后重放原 MCP 工具调用。
- [ ] 增加审计事件：auth required、authorization started、authorization completed、replay succeeded/failed。
- [ ] 对官方 Remote GitHub MCP 补齐 401 发现流程：读取 `WWW-Authenticate`、resource metadata、authorization server metadata，并按 MCP OAuth 规范执行 PKCE。
- [ ] 保持 Dynamic Client Registration 不可用的约束：Remote GitHub MCP 使用预注册 OAuth App/GitHub App 或 PAT。
- [ ] 增加测试并登记到 `scripts/todo_test_map.json` 和 `.github/workflows/ci.yml`。
- [ ] 更新 `EXTERNAL_AUTH.md`，补充主动授权入口、按需授权状态机、官方 local/remote 配置示例。

## 推荐落地顺序

1. **先打通主动授权 UI/API 契约**：前端按钮调用现有 `/auth/github/authorize` 或 `/auth/github/device`，轮询 `/auth/github/status`。
2. **再打通按需授权闭环**：auth-required -> `NEEDS_HUMAN` 授权动作 -> 用户完成授权 -> resume -> 重放原 MCP 调用。
3. **最后增强 Remote OAuth**：补齐标准 MCP 401 发现与 PKCE host 流程，并验证组织策略、scope 与 token refresh。

## 验收标准

- 用户未授权时，可在界面主动完成 GitHub OAuth/Device Flow，并看到连接状态变为已连接。
- 用户未授权但任务需要 GitHub 工具时，任务进入等待人类状态，并返回清晰、可执行的授权动作。
- 用户完成授权后，不需要重新描述任务，原 MCP 工具调用自动重放。
- PAT 模式继续可用，不破坏现有 stdio/HTTP/SSE 连接。
- 所有认证、失败、恢复、重放事件都有审计记录。
- 不引入多用户数据模型。
